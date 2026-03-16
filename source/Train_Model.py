import numpy as np
import tensorflow as tf
from Model_Building import build_music_classifier
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

FEATURES_FILE = "assets/X_features.npy"
LABELS_FILE = "assets/y_labels.npy"

MODEL_SAVE_PATH = "assets/music_classifier.h5"
EPOCHS = 50
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.2
PATIENCE = 5

def train_model():
  X = np.load(FEATURES_FILE)
  y = np.load(LABELS_FILE)

  indices = np.random.permutation(len(X))
  X = X[indices]
  y = y[indices]

  print(f"Dataset loaded: X={X.shape}, y={y.shape}")

  model = build_music_classifier(input_dim=X.shape[1])
  model.summary()

  callbacks = [
    EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True),
    ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_loss', save_best_only=True)
  ]


  history = model.fit(
    X, y,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=VALIDATION_SPLIT,
    callbacks=callbacks,
    verbose=1
  )
  print(f"\nTraining finished. Model saved to {MODEL_SAVE_PATH}")


if __name__ == "__main__":
  train_model()  