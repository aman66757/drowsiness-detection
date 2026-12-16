import shutil
from pathlib import Path

SRC = Path("data/raw/archive/data")
OUT = Path("data/split")
LABELS = {"awake": "Open", "sleepy": "Closed"}
counts = {}

for split in ("train", "val", "test"):
    for p in (SRC / split).rglob("*"):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        label = LABELS.get(p.parent.name.lower())
        if label is None:
            continue
        dest = OUT / split / label
        dest.mkdir(parents=True, exist_ok=True)              
        shutil.copy(p, dest / p.name)
        counts[(split, label)] = counts.get((split, label), 0) + 1

for key in sorted(counts):
    print(key, counts[key])
if not counts:
    print("No images matched. Check the folder names inside data/raw/archive/data/train")