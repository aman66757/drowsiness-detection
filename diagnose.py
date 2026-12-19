from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

CLASSES = ["Closed", "Open"]
model = tf.keras.models.load_model("models/drowsiness_model_own.keras")


def predict(paths):
    imgs = np.stack([cv2.resize(cv2.imread(str(p), 0), (24, 24)) for p in paths]).astype("float32")
    return model(imgs.reshape(-1, 24, 24, 1), training=False).numpy()    # column 0 = P(Closed)


sessions = defaultdict(list)          # recording session -> [(path, true label index)]
for i, c in enumerate(CLASSES):
    for p in Path(f"data/own/{c}").glob("*.png"):
        sessions[p.name.split("_")[0]].append((p, i))

wrong = []
print(f"{'session':<12}{'images':>7}{'closed':>8}{'open':>6}{'acc':>7}")
for tag in sorted(sessions):
    items = sessions[tag]
    paths = [p for p, _ in items]
    true = np.array([l for _, l in items])
    prob = predict(paths)
    pred = prob.argmax(1)
    print(f"{tag:<12}{len(items):>7}{(true == 0).sum():>8}{(true == 1).sum():>6}{(pred == true).mean():>7.2f}")
    for k in np.where(pred != true)[0]:
        wrong.append((float(abs(prob[k, 0] - 0.5)), str(paths[k]), int(true[k])))

wrong.sort(reverse=True)              # most confident mistakes first
if not wrong:
    raise SystemExit("No mistakes found.")
tiles = []
for _, p, t in wrong[:32]:
    img = cv2.cvtColor(cv2.resize(cv2.imread(p, 0), (96, 96)), cv2.COLOR_GRAY2BGR)
    cv2.putText(img, "was " + CLASSES[t], (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    tiles.append(img)
while len(tiles) % 8:
    tiles.append(np.zeros((96, 96, 3), np.uint8))
cv2.imwrite("wrong_check.png", np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
print("Saved wrong_check.png: the 32 most confident mistakes. 'was ...' is the label you captured it with.")