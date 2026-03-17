import os
import numpy as np
import librosa
from tensorflow.keras.models import load_model
from Data_Preprocessing import audio_to_features
import warnings
from Model_Building import MODEL_SAVE_PATH
from Data_Preprocessing import SR,CLIP_DURATION,CLIP_SAMPLES

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

#Audio to numbers params 
N_MFCC = 13
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400

AUDIO_FOLDER = "audio"
MUSIC_THRESHOLD = 0.7
MAYBE_MUSIC_THRESHOLD = 0.5

def classify_audio_file(file_path, model, y_clip=None):
  if y_clip is None:
    y, _ = librosa.load(file_path, sr=SR, mono=True)
    if len(y) < CLIP_SAMPLES:
      y = np.pad(y, (0, CLIP_SAMPLES - len(y)))
    y_clip = y[:CLIP_SAMPLES]

  features = audio_to_features(y_clip)
  features = features.reshape(1, -1)
  pred = model.predict(features, verbose=0)[0][0]

  # print("Predicted "+ str(pred))

  if pred < MAYBE_MUSIC_THRESHOLD:
    label = "Not Music"
  elif pred >= MUSIC_THRESHOLD:
    label = "Music"
  else:
    label = "Maybe Music"

  return label, pred

def classify_n_seconds(file_path, model, n_seconds=1):
  if not os.path.exists(file_path):
    print(f"Error: Audio file '{file_path}' not found.")
    return "Error", 0.0

  clip_samples = int(SR * n_seconds)
  y, _ = librosa.load(file_path, sr=SR, mono=True)
  total_samples = len(y)
  num_clips = int(np.ceil(total_samples / clip_samples))

  print(f"Processing {os.path.basename(file_path)}: {num_clips} clip(s) of {n_seconds} second(s)")

  prev_label = None

  for i in range(num_clips):
    start = i * clip_samples
    end = start + clip_samples
    y_clip = y[start:end]

    if len(y_clip) < clip_samples:
      y_clip = np.pad(y_clip, (0, clip_samples - len(y_clip)))

    label, score = classify_audio_file(file_path, model, y_clip)

    if label == "Maybe Music":
      label = "Music" if prev_label == "Music" else "Not Music"

    print(f"Clip {i+1:02d}/{num_clips:02d} → {label:<10} (score={score:.3f})")
    prev_label = label

  return label, score

def classify_audio_folder(clip_length):
  if not os.path.exists(MODEL_SAVE_PATH):
    print(f"Error: Model file '{MODEL_SAVE_PATH}' not found.")
    return "Error", 0.0

  model = load_model(MODEL_SAVE_PATH)

  audio_extensions = [".wav", ".mp3", ".flac", ".ogg", ".m4a"]
  audio_files = [
    os.path.join(AUDIO_FOLDER, f)
    for f in os.listdir(AUDIO_FOLDER)
    if os.path.splitext(f)[1].lower() in audio_extensions
  ]

  if not audio_files:
    print(f"No audio files found in '{AUDIO_FOLDER}'.")
    return

  for file in audio_files:
    try:
      label, score = classify_n_seconds(file, model, clip_length)
      print(f"{os.path.basename(file)} → {label} (score={score:.3f})")
    except Exception as e:
      print(f"Error processing {file}: {e}")

if __name__ == "__main__":
  classify_audio_folder(1)