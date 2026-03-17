import os
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

MUSIC_PATH = r"D:/AI Dataset/Music"
NOT_MUSIC_PATH = r"D:/AI Dataset/Not Music"

FEATURES_FILE = "assets/X_features.npy"
LABELS_FILE = "assets/y_labels.npy"

#Sample rate(how many divisions 1 second has)
SR = 16000
CLIP_DURATION = 1.0

#samples per clip
CLIP_SAMPLES = int(SR * CLIP_DURATION)

#instead of dividing audio to consecutive seconds, we also add overlapping audio between each second
HOP_OVERLAP = 0.5
CLIP_HOP = int(CLIP_SAMPLES * (1 - HOP_OVERLAP))

#Audio to numbers params 
N_MFCC = 13
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400

#transforms a clip from an audio file to array of numbers
def audio_to_features(y_1sec):
  mfcc = librosa.feature.mfcc(
    y=y_1sec,
    sr=SR,
    n_mfcc=N_MFCC,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    win_length=WIN_LENGTH
  )

  delta = librosa.feature.delta(mfcc)
  delta2 = librosa.feature.delta(mfcc, order=2)
  stacked = np.vstack([mfcc, delta, delta2])
  features = np.concatenate([np.mean(stacked, axis=1), np.std(stacked, axis=1)])

  return features

#extract features from one audio file
def process_file(filepath, label):
  try:
    y, sr = librosa.load(filepath, sr=SR, mono=True)
    if len(y) < CLIP_SAMPLES:
      return []
    features_list = []
    for start in range(0, len(y) - CLIP_SAMPLES, CLIP_HOP):
      clip = y[start:start + CLIP_SAMPLES]

      if len(clip) == CLIP_SAMPLES:
        features = audio_to_features(clip)
        features_list.append(features)

    return [(f, label) for f in features_list]

  except Exception as e:
    print(f"Error processing {filepath}: {e}")
    return []

#Get the audio files from a folder
def collect_files(folder):
  audio_extensions = [".wav", ".mp3", ".flac", ".ogg", ".m4a"]
  files = []
  for root, _, filenames in os.walk(folder):
    for file in filenames:
      if Path(file).suffix.lower() in audio_extensions:
        files.append(os.path.join(root, file))
  return files

#Construct the final features and labels arrays ready for training
def build_dataset():
  X = []
  y = []

  music_files = collect_files(MUSIC_PATH)
  not_music_files = collect_files(NOT_MUSIC_PATH)

  print(f"Found {len(music_files)} music files")
  print(f"Found {len(not_music_files)} non-music files")

  print("\nProcessing MUSIC files...")
  for file in tqdm(music_files):
    data = process_file(file, 1)
    for features, label in data:
      X.append(features)
      y.append(label)

  print("\nProcessing NOT MUSIC files...")
  for file in tqdm(not_music_files):
    data = process_file(file, 0)
    for features, label in data:
      X.append(features)
      y.append(label)

  X = np.array(X, dtype=np.float32)
  y = np.array(y, dtype=np.int32)

  return X, y


if __name__ == "__main__":

  X, y = build_dataset()

  print("\nDataset Summary:")
  print("X shape:", X.shape)
  print("y shape:", y.shape)

  indices = np.random.permutation(len(X))
  X = X[indices]
  y = y[indices]

  np.save(FEATURES_FILE, X)
  np.save(LABELS_FILE, y)

  print("\nSaved:")
  print(FEATURES_FILE)
  print(LABELS_FILE)