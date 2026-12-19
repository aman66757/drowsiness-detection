import random
from pathlib import Path
import cv2
import numpy as np

random.seed(0)
rows = []
for label in ("Open", "Closed"):
    files = random.sample(list(Path(f"data/own/{label}").glob("*.png")), 16)
    imgs = [cv2.resize(cv2.imread(str(f), 0), (96, 96)) for f in files]
    rows.append(np.hstack(imgs[:8]))
    rows.append(np.hstack(imgs[8:]))
cv2.imwrite("own_check.png", np.vstack(rows))
print("Saved own_check.png: top two rows = Open, bottom two rows = Closed")