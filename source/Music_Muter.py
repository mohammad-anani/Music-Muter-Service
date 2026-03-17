import os
import numpy as np
import librosa
import soundfile as sf
from Model_Building import MODEL_SAVE_PATH
from Classify_Audio import classify_audio_file, SR, CLIP_SAMPLES, MUSIC_THRESHOLD, MAYBE_MUSIC_THRESHOLD
from tensorflow.keras.models import load_model



OUTPUT_FOLDER = "muted_output"

#Gets a file and makes a new file with muted music
def mute_next_after_music(file_path):
  if not os.path.exists(file_path):
    print(f"Error: Audio file '{file_path}' not found.")
    return

  if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

  model = load_model(MODEL_SAVE_PATH)
  y, _ = librosa.load(file_path, sr=SR, mono=True)
  total_samples = len(y)
  num_clips = int(np.ceil(total_samples / CLIP_SAMPLES))
  y_out = y.copy()
  prev_label = None

  for i in range(num_clips):
    start = i * CLIP_SAMPLES
    end = start + CLIP_SAMPLES
    y_clip = y[start:end]

    if len(y_clip) < CLIP_SAMPLES:
      y_clip = np.pad(y_clip, (0, CLIP_SAMPLES - len(y_clip)))

    label, score = classify_audio_file(file_path, model, y_clip)
    if label == "Maybe Music":
      label = "Music" if prev_label == "Music" else "Not Music"

    if prev_label == "Music" and i < num_clips:
      next_start = (i + 1) * CLIP_SAMPLES
      next_end = next_start + CLIP_SAMPLES
      if next_start < total_samples:
        next_end = min(next_end, total_samples)
        y_out[next_start:next_end] = 0.0

    prev_label = label

  output_file = os.path.join(OUTPUT_FOLDER, os.path.basename(file_path))
  sf.write(output_file, y_out, SR)
  print(f"Processed and saved: {output_file}")

if __name__ == "__main__":
  audio_folder = "audio"
  audio_files = [
    os.path.join(audio_folder, f)
    for f in os.listdir(audio_folder)
    if os.path.splitext(f)[1].lower() in [".wav", ".mp3", ".flac", ".ogg", ".m4a"]
  ]
  for file in audio_files:
    mute_next_after_music(file)