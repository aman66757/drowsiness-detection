import shutil, random
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/split")
random.seed(42)

files = {"Closed": [], "Open": []}
for p in RAW.rglob("*"):
    if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        continue
    parts = p.stem.split("_")
    folder = p.parent.name.lower()
    if len(parts) >= 5 and parts[4] in ("0", "1"):
        label = "Open" if parts[4] == "1" else "Closed"   # MRL file-name format
    elif "closed" in folder or folder.startswith("close"):
        label = "Closed"
    elif "open" in folder:
        label = "Open"
    else:
        continue
    files[label].append(p)

if not files["Open"] or not files["Closed"]:
    raise SystemExit("No images found. Check that the dataset is extracted inside data/raw.")

for label, items in files.items():
    random.shuffle(items)
    n = len(items)
    splits = {
        "train": items[: int(0.7 * n)],
        "val": items[int(0.7 * n): int(0.85 * n)],
        "test": items[int(0.85 * n):],
    }
    for split, paths in splits.items():
        dest = OUT / split / label
        dest.mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy(p, dest / p.name)
    print(label, n, "images")