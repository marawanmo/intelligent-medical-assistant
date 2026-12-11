import csv
from collections import Counter

from medmnist import PneumoniaMNIST, INFO

import config

IMAGE_SIZE = 64
SAMPLES_DIR = config.DATA_DIR / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

info = INFO["pneumoniamnist"]
labels_map = {int(k): v for k, v in info["label"].items()}
print("Task:", info["task"])
print("Labels:", labels_map)

splits = {}
for split in ["train", "val", "test"]:
    ds = PneumoniaMNIST(split=split, download=True, size=IMAGE_SIZE, root=str(config.DATA_DIR))
    splits[split] = ds
    counts = Counter(int(ds[i][1][0]) for i in range(len(ds)))
    print(f"{split}: {len(ds)} images | " + ", ".join(f"{labels_map[k]}={v}" for k, v in sorted(counts.items())))

# Save 10 sample test images (5 per class) for the demo/UI
test_ds = splits["test"]
saved = {0: 0, 1: 0}
rows = []
for i in range(len(test_ds)):
    img, label = test_ds[i]
    label = int(label[0])
    if saved[label] >= 5:
        continue
    filename = f"test_{i}_{labels_map[label]}.png"
    img.save(SAMPLES_DIR / filename)
    rows.append({"filename": filename, "index": i, "label": label, "label_name": labels_map[label]})
    saved[label] += 1
    if all(v >= 5 for v in saved.values()):
        break

with open(SAMPLES_DIR / "labels.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["filename", "index", "label", "label_name"])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved {len(rows)} sample images to {SAMPLES_DIR}")
for r in rows:
    print(" ", r["filename"])