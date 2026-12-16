from pathlib import Path
from PIL import Image

for label in ("Open", "Closed"):
    for p in list((Path("data/split/train") / label).glob("*"))[:3]:
        im = Image.open(p)
        print(label, p.name, im.size, im.mode)