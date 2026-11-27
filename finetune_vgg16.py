import os
import keras
from keras import layers
from keras.applications.vgg16 import preprocess_input
import tensorflow as tf

DATA_DIR = "keras_dataset"
BASE_MODEL_PATH = "fashion_classifier.keras"
OUT_MODEL_PATH = "fashion_classifier_ft20.keras"
CLASSES_OUT_PATH = "classes.txt"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
STAGE1_EPOCHS = 4
STAGE2_EPOCHS = 6  # CPU 跑先設 6 輪試水溫，覺得還可往上再加
SEED = 42

raw_train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

raw_val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

class_names = raw_train_ds.class_names
num_classes = len(class_names)
print("目前總類別數：", num_classes, class_names)

with open(CLASSES_OUT_PATH, "w", encoding="utf-8") as f:
  for name in class_names:
    f.write(name + "\n")

# 資料增強放在 preprocess_input 之前
aug_inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = layers.RandomFlip("horizontal")(aug_inputs)
x = layers.RandomZoom(0.08)(x)
aug_model = keras.Model(aug_inputs, x, name="data_augmentation")

train_ds = raw_train_ds.map(
    lambda x, y: (preprocess_input(aug_model(x, training=True)), y),
    num_parallel_calls=tf.data.AUTOTUNE,
).prefetch(tf.data.AUTOTUNE)

val_ds = raw_val_ds.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=tf.data.AUTOTUNE,
).prefetch(tf.data.AUTOTUNE)

base_model = keras.models.load_model(BASE_MODEL_PATH)

# 替換最後一層輸出維度以對齊目前總類別數
new_outputs = layers.Dense(num_classes, name="classifier_head")(
    base_model.layers[-2].output
)
model = keras.Model(inputs=base_model.input, outputs=new_outputs)

# 找出內層的 VGG16 模型
vgg_base = None
for layer in model.layers:
  if isinstance(layer, keras.Model) and "vgg16" in layer.name.lower():
    vgg_base = layer
    break

# === 階段一：凍結骨幹，先訓練新的分類頭 ===
if vgg_base is not None:
  vgg_base.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=5e-4),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

print("\n--- 階段一：訓練分類頭 ---")
model.fit(train_ds, validation_data=val_ds, epochs=STAGE1_EPOCHS)

# === 階段二：解凍 block5_conv1 之後的卷積層進行微調 ===
if vgg_base is not None:
  vgg_base.trainable = True
  unfreeze_from = "block5_conv1"
  set_trainable = False
  for sub_layer in vgg_base.layers:
    if sub_layer.name == unfreeze_from:
      set_trainable = True
    sub_layer.trainable = set_trainable

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath=OUT_MODEL_PATH,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    ),
]

print("\n--- 階段二：微調高階卷積層 ---")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE2_EPOCHS,
    callbacks=callbacks,
)

if not os.path.exists(OUT_MODEL_PATH):
  model.save(OUT_MODEL_PATH)

print(f"已完成微調並儲存至 {OUT_MODEL_PATH}")