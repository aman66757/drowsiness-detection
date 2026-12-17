import random, shutil
from pathlib import Path

SRC = Path("data/split")
OUT = Path("data/split_subject")
random.seed(42)

files = []   # (path, subject, label)
for split in ("train", "val", "test"):
    for label in ("Open", "Closed"):
        for p in (SRC / split / label).glob("*.png"):
            files.append((p, p.name.split("_")[0], label))

subjects = sorted({s for _, s, _ in files})
random.shuffle(subjects)
assign = {s: ("train" if i < 25 else "val" if i < 31 else "test")
          for i, s in enumerate(subjects)}

counts = {}
for p, s, label in files:
    split = assign[s]
    dest = OUT / split / label
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(p, dest / p.name)
    counts[(split, label)] = counts.get((split, label), 0) + 1

for key in sorted(counts):
    print(key, counts[key])