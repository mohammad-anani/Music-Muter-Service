import os
import time
import logging
import ctypes
from ctypes import wintypes

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly  # pip install scipy
from tensorflow.keras.models import load_model

from Classify_Audio import classify_audio_file, SR as MODEL_SR, CLIP_SAMPLES

# ---------------- CONFIG ----------------
MODEL_PATH = "assets/music_classifier.h5"
MUSIC_THRESHOLD = 0.7

# Capture device: Voicemeeter Out B1 (WASAPI)
DEVICE_INDEX = 60

# VoiceMeeter Remote DLL (64-bit)
VOICEMEETER_DLL = r"C:\Program Files (x86)\VB\Voicemeeter\VoicemeeterRemote64.dll"

# Which output bus is your real audible speakers?
# In basic VoiceMeeter, A1 typically maps to Bus[0].
AUDIBLE_BUS_INDEX = 0

# ---------------- LOGGING ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MusicMuter")

# ---------------- MODEL ------------------
model = load_model(MODEL_PATH)
logger.info("Model Loaded")

# ---------------- VOICEMEETER REMOTE (ctypes) ----------------
class VoiceMeeterRemote:
    def __init__(self, dll_path: str):
        if not os.path.exists(dll_path):
            raise FileNotFoundError(
                f"VoiceMeeter remote DLL not found at:\n{dll_path}\n"
                f"Search for 'VoicemeeterRemote64.dll' and update VOICEMEETER_DLL."
            )

        self.dll = ctypes.WinDLL(dll_path)

        self.dll.VBVMR_Login.restype = ctypes.c_int
        self.dll.VBVMR_Logout.restype = ctypes.c_int

        # Prefer wide-char SetParametersW if available
        self._set_params_w = getattr(self.dll, "VBVMR_SetParametersW", None)
        if self._set_params_w is not None:
            self._set_params_w.argtypes = [wintypes.LPCWSTR]
            self._set_params_w.restype = ctypes.c_int

        # ANSI fallback
        self._set_params_a = getattr(self.dll, "VBVMR_SetParameters", None)
        if self._set_params_a is not None:
            self._set_params_a.argtypes = [ctypes.c_char_p]
            self._set_params_a.restype = ctypes.c_int

        self.dll.VBVMR_GetVoicemeeterType.argtypes = [ctypes.POINTER(ctypes.c_long)]
        self.dll.VBVMR_GetVoicemeeterType.restype = ctypes.c_int

    def login(self):
        rc = int(self.dll.VBVMR_Login())
        if rc != 0:
            raise RuntimeError(f"VBVMR_Login failed with code {rc}. Is VoiceMeeter running?")

    def logout(self):
        self.dll.VBVMR_Logout()

    def get_type(self) -> int:
        t = ctypes.c_long()
        rc = int(self.dll.VBVMR_GetVoicemeeterType(ctypes.byref(t)))
        if rc != 0:
            raise RuntimeError(f"VBVMR_GetVoicemeeterType failed with code {rc}")
        return int(t.value)

    def set_parameters(self, script: str):
        script = script.strip()
        if not script.endswith(";"):
            script += ";"

        if self._set_params_w is not None:
            rc = int(self._set_params_w(script))
        elif self._set_params_a is not None:
            rc = int(self._set_params_a(script.encode("ascii", errors="ignore")))
        else:
            raise RuntimeError("Neither VBVMR_SetParametersW nor VBVMR_SetParameters is available in this DLL.")

        if rc != 0:
            raise RuntimeError(f"VBVMR_SetParameters failed with code {rc} for script: {script}")

def set_speakers_muted(vm: VoiceMeeterRemote, muted: bool):
    """
    Mute/unmute the audible output bus (A1).
    This directly silences what the user hears, without affecting B1 capture.
    """
    try:
        vm.set_parameters(f"Bus[{AUDIBLE_BUS_INDEX}].Mute={1 if muted else 0}")
    except Exception as e:
        logger.error(f"VoiceMeeter mute control failed: {e}")

# ---------------- STATE ----------------
speakers_muted = False
DEVICE_SR = None
DEVICE_CLIP_SAMPLES = None

# ---------------- CALLBACK ----------------
def audio_callback(indata, frames, time_info, status):
    global speakers_muted

    if status:
        logger.warning(status)

    # Expect exactly 1-second blocks (because we set blocksize)
    if DEVICE_CLIP_SAMPLES is None or len(indata) != DEVICE_CLIP_SAMPLES:
        return

    samples = indata[:, 0].astype(np.float32, copy=False)

    # Resample device SR (e.g. 48000) -> model SR (e.g. 16000)
    chunk_model = resample_poly(samples, up=MODEL_SR, down=DEVICE_SR).astype(np.float32)

    # Ensure exact length expected by classifier/model
    if len(chunk_model) < CLIP_SAMPLES:
        chunk_model = np.pad(chunk_model, (0, CLIP_SAMPLES - len(chunk_model)))
    else:
        chunk_model = chunk_model[:CLIP_SAMPLES]

    label, score = classify_audio_file(None, model, y_clip=chunk_model)
    is_music = (label == "Music") and (score >= MUSIC_THRESHOLD)

    if is_music and not speakers_muted:
        logger.info(f"Music detected (score={score:.3f}) → MUTING SPEAKERS (Bus[{AUDIBLE_BUS_INDEX}].Mute=1)")
        set_speakers_muted(audio_callback.vm, True)
        speakers_muted = True

    elif (not is_music) and speakers_muted:
        logger.info(f"Not music (score={score:.3f}) → UNMUTING SPEAKERS (Bus[{AUDIBLE_BUS_INDEX}].Mute=0)")
        set_speakers_muted(audio_callback.vm, False)
        speakers_muted = False

audio_callback.vm = None

# ---------------- MAIN ----------------
if __name__ == "__main__":
    logger.info("Starting capture from VoiceMeeter B1")

    vm = VoiceMeeterRemote(VOICEMEETER_DLL)
    vm.login()
    vm_type = vm.get_type()
    logger.info(f"VoiceMeeter connected (type={vm_type})")
    audio_callback.vm = vm

    # Ensure we start unmuted
    set_speakers_muted(vm, False)

    # Open stream at DEVICE native samplerate and resample to model SR
    dev = sd.query_devices(DEVICE_INDEX, "input")
    DEVICE_SR = int(dev["default_samplerate"])  # usually 48000
    DEVICE_CLIP_SAMPLES = DEVICE_SR * 1

    logger.info(f"Model SR={MODEL_SR}, Device SR={DEVICE_SR}, blocksize={DEVICE_CLIP_SAMPLES}")

    try:
        with sd.InputStream(
            device=DEVICE_INDEX,
            samplerate=DEVICE_SR,
            channels=1,
            dtype="float32",
            callback=audio_callback,
            blocksize=DEVICE_CLIP_SAMPLES,
            latency="low",
            extra_settings=sd.WasapiSettings(exclusive=False),
        ):
            logger.info("Service Running...")
            while True:
                time.sleep(1)
    finally:
        # Always restore speakers on exit
        try:
            set_speakers_muted(vm, False)
        except Exception:
            pass
        try:
            vm.logout()
        except Exception:
            pass