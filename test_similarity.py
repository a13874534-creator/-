#會跑出五張相似的圖
import io
import os
import urllib.request
from matplotlib import pyplot as plt
import numpy as np
from tensorflow import keras  # type: ignore

MODEL_PATH = "fashion_classifier_ft20.keras"
CLASSES_PATH = "classes.txt"
DATA_DIR = "keras_dataset"
MY_IMAGE_PATH = r"C:\Users\lin yun zhen\Desktop\fashion_classifier\1133eea7240242ac110004-Photoroom.png"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# === 權重設定（兩者相加建議為 1.0）===
W_VGG = 0.9  # 形狀、紋理、款式權重
W_COLOR = 0.1  # 商品主體顏色權重


def load_image_any(path_or_url, target_size=IMG_SIZE):
  path_or_url = str(path_or_url).strip()
  if path_or_url.startswith(("http://", "https://")):
    req = urllib.request.Request(
        path_or_url, headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
      img = keras.utils.load_img(
          io.BytesIO(resp.read()), target_size=target_size
      )
  else:
    img = keras.utils.load_img(path_or_url, target_size=target_size)
  return img


def get_color_embedding_from_img(img):
  """計算商品主體的 HSV 顏色直方圖（排除白底與淺灰底干擾）"""
  hsv = np.array(img.convert("HSV"), dtype=np.float32)  # H, S, V 範圍皆為 0~255
  h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

  # 濾掉白底與灰漸層背景（飽和度低且亮度偏高的區域），保留有色物體與深黑色物體
  fg_mask = ~((s < 30) & (v > 160))

  # 若整張圖幾乎都是白/灰商品（例如純白T），退回使用整張圖計算
  if np.sum(fg_mask) < 50:
    fg_mask = np.ones_like(s, dtype=bool)

  fg_pixels = np.stack([h[fg_mask], s[fg_mask], v[fg_mask]], axis=-1)

  # 切分 H(12格), S(4格), V(4格) -> 192 維顏色向量
  hist, _ = np.histogramdd(
      fg_pixels,
      bins=(12, 4, 4),
      range=((0, 256), (0, 256), (0, 256)),
  )
  vec = hist.flatten().astype(np.float32)
  norm = np.linalg.norm(vec)
  return vec / norm if norm > 0 else vec


def l2_normalize_rows(mat):
  norms = np.linalg.norm(mat, axis=1, keepdims=True)
  return np.where(norms > 0, mat / norms, mat)


with open(CLASSES_PATH, "r", encoding="utf-8") as f:
  class_names = [line.strip() for line in f if line.strip()]

full_model = keras.models.load_model(MODEL_PATH)

base_layer = next(
    layer for layer in full_model.layers if isinstance(layer, keras.Model)
)
gap_layer = next(
    layer
    for layer in full_model.layers
    if isinstance(layer, keras.layers.GlobalAveragePooling2D)
)

emb_inputs = keras.Input(shape=(224, 224, 3))
emb_x = keras.applications.vgg16.preprocess_input(emb_inputs)
emb_x = base_layer(emb_x, training=False)
emb_outputs = gap_layer(emb_x)
embed_model = keras.Model(emb_inputs, emb_outputs)


def get_norm_embedding_from_img(img):
  arr = np.expand_dims(keras.utils.img_to_array(img), axis=0)
  vec = embed_model.predict(arr, verbose=0)[0]
  norm = np.linalg.norm(vec)
  return vec / norm if norm > 0 else vec


def predict_probs_from_img(img):
  arr = np.expand_dims(keras.utils.img_to_array(img), axis=0)
  logits = full_model.predict(arr, verbose=0)[0]
  exp_logits = np.exp(logits - np.max(logits))
  return exp_logits / np.sum(exp_logits)


# === 批次建立資料庫特徵（先收集陣列，再一次批次推論 VGG16）===
by_cls = {c: [] for c in class_names}
records = []  # (cls_name, fname, col_emb, img_arr)

for c in class_names:
  cls_dir = os.path.join(DATA_DIR, c)
  if not os.path.isdir(cls_dir):
    continue
  for fname in sorted(os.listdir(cls_dir)):
    fpath = os.path.join(cls_dir, fname)
    if os.path.isfile(fpath):
      img = load_image_any(fpath, target_size=IMG_SIZE)
      col_emb = get_color_embedding_from_img(img)
      img_arr = keras.utils.img_to_array(img)
      records.append((c, fname, col_emb, img_arr))

if records:
  all_arr = np.stack([r[3] for r in records], axis=0)
  raw_vgg_embs = embed_model.predict(all_arr, batch_size=BATCH_SIZE, verbose=0)
  norm_vgg_embs = l2_normalize_rows(raw_vgg_embs)

  for (c, fname, col_emb, _), vgg_emb in zip(records, norm_vgg_embs):
    by_cls[c].append((vgg_emb, col_emb, fname))

my_img = load_image_any(MY_IMAGE_PATH, target_size=IMG_SIZE)
my_vgg = get_norm_embedding_from_img(my_img)
my_col = get_color_embedding_from_img(my_img)
my_probs = predict_probs_from_img(my_img)

# === 印出全部類別機率排序 ===
sorted_indices = np.argsort(my_probs)[::-1]

print("\n【my_probs 完整類別排序】")
for rank, idx in enumerate(sorted_indices, start=1):
  cls_name = class_names[idx] if idx < len(class_names) else f"idx_{idx}"
  print(f"  #{rank:2d} {cls_name}: {my_probs[idx]:.4%}")

print("類別總數 len(class_names):", len(class_names))
print("my_probs 長度:", len(my_probs), "機率總和:", float(np.sum(my_probs)))
# ====================================

pred_cls, pred_prob = max(zip(class_names, my_probs), key=lambda x: x[1])

all_matches = []
for vgg_emb, col_emb, fname in by_cls[pred_cls]:
  fpath = os.path.join(DATA_DIR, pred_cls, fname)
  sim_vgg = float(np.dot(my_vgg, vgg_emb))
  sim_col = float(np.dot(my_col, col_emb))
  total_sim = W_VGG * sim_vgg + W_COLOR * sim_col
  all_matches.append((total_sim, sim_vgg, sim_col, pred_cls, fname, fpath))

all_matches.sort(key=lambda x: x[0], reverse=True)
top_k_list = all_matches[:5]

print(
    f"\n【預測類別：{pred_cls}（{pred_prob:.2%}）｜加權後最像的前"
    f" {len(top_k_list)} 張圖片】"
)
for rank, (total_sim, s_vgg, s_col, c, fname, fpath) in enumerate(
    top_k_list, start=1
):
  print(
      f"  #{rank} 總分: {total_sim:.4f} (VGG:{s_vgg:.4f}, 顏色:{s_col:.4f}) |"
      f" 檔名: {fname}"
  )

fig, axes = plt.subplots(1, len(top_k_list) + 1, figsize=(18, 4))
axes[0].imshow(my_img)
axes[0].set_title(f"Query\n({pred_cls} {pred_prob:.1%})", fontsize=10)
axes[0].axis("off")

for idx, (total_sim, s_vgg, s_col, c, fname, fpath) in enumerate(
    top_k_list, start=1
):
  match_img = load_image_any(fpath, target_size=IMG_SIZE)
  axes[idx].imshow(match_img)
  axes[idx].set_title(
      f"#{idx} {fname}\nTot:{total_sim:.3f} (Col:{s_col:.2f})", fontsize=10
  )
  axes[idx].axis("off")

plt.tight_layout()
plt.show()
