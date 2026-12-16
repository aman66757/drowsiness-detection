import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix

IMG = (24, 24)
BATCH = 128

def load(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        f"data/split/{split}", image_size=IMG, color_mode="grayscale",
        label_mode="categorical", batch_size=BATCH, shuffle=shuffle)

train, val, test = load("train", True), load("val", False), load("test", False)
print("Classes:", train.class_names)   # ['Closed', 'Open'] -> index 0 = Closed, 1 = Open

model = models.Sequential([
    layers.Input((IMG[0], IMG[1], 1)),
    layers.RandomBrightness(0.2),     # needs 0-255 pixels, so it comes first
    layers.RandomRotation(0.05),
    layers.Rescaling(1 / 255),
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(2, activation="softmax"),
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

stop = tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
model.fit(train, validation_data=val, epochs=15, callbacks=[stop])

y_true = np.concatenate([y.numpy().argmax(1) for _, y in test])
y_pred = model.predict(test).argmax(1)
print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred, target_names=train.class_names))

model.save("models/drowsiness_model.keras")
print("Saved models/drowsiness_model.keras")