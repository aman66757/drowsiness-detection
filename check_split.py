from pathlib import Path

ids = {}
for split in ("train", "val", "test"):
    ids[split] = {p.name.split("_")[0] for p in Path(f"data/split/{split}").rglob("*.png")}
    print(split, len(ids[split]), "subjects")

print("train and test share:", len(ids["train"] & ids["test"]), "subjects")
print("train and val share:", len(ids["train"] & ids["val"]), "subjects")