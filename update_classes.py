import os

DATA_DIR = "keras_dataset"
class_names = sorted(
    [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
)

with open("classes.txt", "w", encoding="utf-8") as f:
  f.write("\n".join(class_names))

print("已更新 classes.txt（共", len(class_names), "類）：", class_names)