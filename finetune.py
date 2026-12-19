from collections import defaultdict
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

IMG, BATCH = (24, 24), 128
CLASSES = ["Closed", "Open"]            # index 0 = Closed, 1 = Open

# 1. own images, grouped by recording session (file names start with the session time)
sessions = defaultdict(list)
for label, c in enumerate(CLASSES):
    for p in Path(f"data/own/{c}").glob("*.png"):
        sessions[p.name.split("_")[0]].append((str(p), label))

total = sum(len(v) for v in sessions.values())
train_items, val_items = [], []
for tag in sorted(sessions, reverse=True):       # newest sessions go to validation until about 20%
    (val_items if len(val_items) < 0.2 * total else train_items).extend(sessions[tag])
print("Own images: train", len(train_items), "| validation (unseen sessions)", len(val_items))


def own_ds(items, shuffle):
    paths = tf.constant([p for p, _ in items])
    labels = tf.constant([l for _, l in items])
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(items))

    def load(path, label):
        img = tf.io.decode_png(tf.io.read_file(path), channels=1)
        img = tf.image.resize(img, IMG)          # raw 0-255 pixels; the model rescales itself
        return img, tf.one_hot(label, 2)

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)


# 2. MRL images, so the model does not forget what it learned before
mrl_train = (tf.keras.utils.image_dataset_from_directory(
    "data/split_subject/train", image_size=IMG, color_mode="grayscale",
    label_mode="categorical", batch_size=BATCH, shuffle=True).take(40).unbatch())
mrl_val = tf.keras.utils.image_dataset_from_directory(
    "data/split_subject/val", image_size=IMG, color_mode="grayscale",
    label_mode="categorical", batch_size=BATCH, shuffle=False)

# 3. mix both sources properly (the shuffle buffer is bigger than the data)
train = (own_ds(train_items, True).concatenate(mrl_train)
         .shuffle(20000).batch(BATCH).prefetch(tf.data.AUTOTUNE))
val = own_ds(val_items, False).batch(BATCH)

# 4. fine-tune
model = tf.keras.models.load_model("models/drowsiness_model_subject.keras")
model.compile(optimizer=tf.keras.optimizers.Adam(3e-4),
              loss="categorical_crossentropy", metrics=["accuracy"])
stop = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4,
                                        restore_best_weights=True)
model.fit(train, validation_data=val, epochs=25, callbacks=[stop])

# 5. results
y_true = np.concatenate([y.numpy().argmax(1) for _, y in val])
y_pred = model.predict(val).argmax(1)
print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred, target_names=CLASSES))
print("MRL val accuracy:", round(model.evaluate(mrl_val, verbose=0)[1], 4))
model.save("models/drowsiness_model_own.keras")
print("Saved models/drowsiness_model_own.keras")