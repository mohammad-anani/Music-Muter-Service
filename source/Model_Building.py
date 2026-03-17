import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input

MODEL_SAVE_PATH = "assets/music_classifier.h5"

# Neural network architecture
def build_music_classifier(input_dim=78):
  model = Sequential([
    Input(shape=(input_dim,)),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
  ])

  model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
  )

  return model


if __name__ == "__main__":
  model = build_music_classifier()
  model.summary()
  model.save(MODEL_SAVE_PATH)