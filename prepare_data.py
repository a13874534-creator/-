# 如果你想「每次都挑完全沒加過的新圖」，會幫你分類到keras_dataset
#把這四種類別這次新挑出來的圖片放進 subset_images/ 裡面。

import csv
import os
import random
import shutil

TARGET_TYPES = {"Briefs", "Belts", "Backpacks","Socks","Formal Shoes","Jeans","Perfume and Body Mist"}
MAX_PER_CLASS = 50  # 每次想多挑幾張「沒加過的」就改這個數字

IMAGES_DIR = "images"
OUT_IMAGES_DIR = "subset_images"
KERAS_DATASET_DIR = "keras_dataset"
OUT_CSV = "subset_labels.csv"

os.makedirs(OUT_IMAGES_DIR, exist_ok=True)
for t in TARGET_TYPES:
  os.makedirs(os.path.join(KERAS_DATASET_DIR, t), exist_ok=True)

grouped = {t: [] for t in TARGET_TYPES}

with open("styles.csv", mode="r", encoding="utf-8", errors="ignore") as f:
  reader = csv.DictReader(f)
  for row in reader:
    item_id = (row.get("id") or "").strip()
    article_type = (row.get("articleType") or "").strip()
    if article_type in TARGET_TYPES and item_id:
      src_path = os.path.join(IMAGES_DIR, f"{item_id}.jpg")
      if os.path.exists(src_path):
        grouped[article_type].append((f"{item_id}.jpg", src_path))

random.seed(42)
rows_to_save = []

# === 替換的就是這段迴圈 ===
for article_type, items in grouped.items():
  dst_cls_dir = os.path.join(KERAS_DATASET_DIR, article_type)
  existing = set(os.listdir(dst_cls_dir))

  fresh_items = [(fname, src) for fname, src in items if fname not in existing]
  random.shuffle(fresh_items)
  selected = fresh_items[:MAX_PER_CLASS]

  print(
      f"{article_type}: 原本已有 {len(existing)} 張，這次新增 {len(selected)} 張"
  )
  for filename, src_path in selected:
    shutil.copy2(src_path, os.path.join(OUT_IMAGES_DIR, filename))
    shutil.copy2(src_path, os.path.join(dst_cls_dir, filename))
    rows_to_save.append({"filename": filename, "articleType": article_type})
# =============================

with open(OUT_CSV, mode="w", newline="", encoding="utf-8") as f:
  writer = csv.DictWriter(f, fieldnames=["filename", "articleType"])
  writer.writeheader()
  writer.writerows(rows_to_save)

print(
    f"完成！這次共新增 {len(rows_to_save)} 張圖片，已同步至 {OUT_IMAGES_DIR}/ 與"
    f" {KERAS_DATASET_DIR}/"
)