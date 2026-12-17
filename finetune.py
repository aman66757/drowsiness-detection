import tensorflow as tf

IMG, BATCH = (24, 24), 128

def load(path, **kw):
    return tf.keras.utils.image_dataset_from_directory(
        path, image_size=IMG, color_mode="grayscale",
        label_mode="categorical", batch_size=BATCH, **kw)

own_train = load("data/own", validation_split=0.2, subset="training", seed=1)
own_val = load("data/own", validation_split=0.2, subset="validation", seed=1)
mrl = load("data/split_subject/train", shuffle=True).take(60)     # about 7,700 MRL images
mrl_val = load("data/split_subject/val", shuffle=False)
print("Classes:", own_train.class_names)                          # ['Closed', 'Open']

mixed = (mrl.concatenate(own_train.repeat(4)).unbatch()
         .shuffle(5000).batch(BATCH).prefetch(tf.data.AUTOTUNE))

model = tf.keras.models.load_model("models/drowsiness_model_subject.keras")
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(mixed, validation_data=own_val, epochs=8)

print("MRL val accuracy:", model.evaluate(mrl_val, verbose=0)[1])
print("Own-webcam val accuracy:", model.evaluate(own_val, verbose=0)[1])
model.save("models/drowsiness_model_own.keras")
print("Saved models/drowsiness_model_own.keras")