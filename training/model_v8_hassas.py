# ============================================================
# DUYGU TANIMA MODELI v8 - HASSAS DENGE
# v7'den farklar:
#   1. Class weights daha hassas ayarlandi (sad da hafifce guclendirildi)
#   2. Label smoothing eklendi (0.1) - modelin asiri kesin tahminler
#      yapmasini onler, genelleme yetenegini artirir
#   3. Ek guvenli augmentation: RandomTranslation araligi biraz genisletildi
#   4. Ayni buyutulmus mimari (v7) korunuyor
# ============================================================

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
import json
import time
import cv2
import shutil
import os

print("="*60)
print("ADIM 1/6: Veri kontrol ediliyor...")
print("="*60)

if not os.path.exists('fer2013_4cat'):
    raise FileNotFoundError("fer2013_4cat klasoru yok!")
print("fer2013_4cat klasoru mevcut, devam ediliyor.")

IMG_SIZE = 48
BATCH_SIZE = 64

train_dir = 'fer2013_4cat/train'
test_dir = 'fer2013_4cat/test'

train_dataset_raw = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    color_mode='grayscale', label_mode='categorical', shuffle=True, seed=42
)
test_dataset_raw = tf.keras.preprocessing.image_dataset_from_directory(
    test_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    color_mode='grayscale', label_mode='categorical', shuffle=False
)

class_names = train_dataset_raw.class_names
num_classes = len(class_names)
print(f"\nKategoriler: {class_names}")

# ============================================================
# ADIM 2: CLASS WEIGHTS - hassas denge
# ============================================================
print("\n" + "="*60)
print("ADIM 2/6: Class weights hesaplaniyor (hassas denge)...")
print("="*60)

import collections
label_counts = collections.Counter()
for _, labels in train_dataset_raw.unbatch():
    label_counts[int(np.argmax(labels.numpy()))] += 1

total = sum(label_counts.values())
class_weights = {i: total / (num_classes * label_counts[i]) for i in range(num_classes)}

neutral_idx = class_names.index('neutral')
class_weights[neutral_idx] = class_weights[neutral_idx] * 0.72

angry_idx = class_names.index('angry')
class_weights[angry_idx] = class_weights[angry_idx] * 1.15

# YENI: sad'i de hafifce guclendiriyoruz (v7'de recall'u dustu)
sad_idx = class_names.index('sad')
class_weights[sad_idx] = class_weights[sad_idx] * 1.10

print("Kategori basina agirlik:")
for i, name in enumerate(class_names):
    not_str = ""
    if name == 'neutral': not_str = " <- dusuruldu (x0.72)"
    if name == 'angry': not_str = " <- guclendirildi (x1.15)"
    if name == 'sad': not_str = " <- guclendirildi (x1.10)"
    print(f"  {name:10s}: {label_counts[i]:5d} ornek -> agirlik: {class_weights[i]:.3f}{not_str}")

# ============================================================
# ADIM 3: VERI HAZIRLAMA - biraz genisletilmis augmentation
# ============================================================
print("\n" + "="*60)
print("ADIM 3/6: Veri hazirlaniyor (genisletilmis augmentation)...")
print("="*60)

normalization_layer = layers.Rescaling(1./255)

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),       # 0.06 -> 0.08
    layers.RandomZoom(0.12),           # 0.1 -> 0.12
    layers.RandomTranslation(0.10, 0.10), # 0.08 -> 0.10
])

def augment_train(x, y):
    x = normalization_layer(x)
    x = data_augmentation(x, training=True)
    x = tf.clip_by_value(x, 0.0, 1.0)
    return x, y

def normalize_only(x, y):
    return normalization_layer(x), y

train_dataset = train_dataset_raw.map(augment_train).prefetch(tf.data.AUTOTUNE)
test_dataset = test_dataset_raw.map(normalize_only).prefetch(tf.data.AUTOTUNE)

# ============================================================
# ADIM 4: MODEL MIMARISI (v7 ile ayni, kanitlanmis)
# ============================================================
print("\n" + "="*60)
print("ADIM 4/6: CNN modeli olusturuluyor...")
print("="*60)

model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),

    layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.35),

    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation='softmax')
])

# YENI: label_smoothing eklendi - modelin asiri kesin tahminler
# yapmasini onler (orn: %99.9 yerine %85 gibi daha "dengeli" guven
# skorlari), bu da gercek dunya genellemesini iyilestirir
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)
model.summary()

# ============================================================
# ADIM 5: EGITIM
# ============================================================
print("\n" + "="*60)
print("ADIM 5/6: Model egitiliyor (label smoothing + hassas weights)...")
print("="*60)

class CanliTakip(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = time.time()
        print(f"\n--- Epoch {epoch+1} basladi ---")
    def on_epoch_end(self, epoch, logs=None):
        sure = time.time() - self.epoch_start
        print(f"Epoch {epoch+1} bitti ({sure:.1f}s) | "
              f"egitim dogrulugu: %{logs['accuracy']*100:.2f} | "
              f"test dogrulugu: %{logs['val_accuracy']*100:.2f} | "
              f"egitim kaybi: {logs['loss']:.4f} | test kaybi: {logs['val_loss']:.4f}")
        if epoch == 2 and logs['val_accuracy'] < 0.30:
            print("\n!!! UYARI: 3. epoch sonunda dogruluk cok dusuk !!!\n")

early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6)

history = model.fit(
    train_dataset,
    validation_data=test_dataset,
    epochs=60,
    class_weight=class_weights,
    callbacks=[early_stop, reduce_lr, CanliTakip()],
    verbose=1
)

# ============================================================
# ADIM 6: SONUCLAR VE KAYDETME
# ============================================================
print("\n" + "="*60)
print("ADIM 6/6: Sonuclar degerlendiriliyor...")
print("="*60)

test_loss, test_acc = model.evaluate(test_dataset, verbose=0)
print(f"\n>>> FINAL TEST DOGRULUGU: %{test_acc*100:.2f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(history.history['accuracy'], label='Egitim Dogrulugu', marker='o')
ax1.plot(history.history['val_accuracy'], label='Test Dogrulugu', marker='o')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Dogruluk'); ax1.legend(); ax1.set_title('Model Dogrulugu (v8)')
ax1.grid(alpha=0.3)
ax2.plot(history.history['loss'], label='Egitim Kaybi', marker='o')
ax2.plot(history.history['val_loss'], label='Test Kaybi', marker='o')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Kayip'); ax2.legend(); ax2.set_title('Model Kaybi (v8)')
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.show()

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

y_true, y_pred = [], []
for images, labels in test_dataset:
    preds = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

print("\n--- KATEGORI BAZLI PERFORMANS (v8) ---")
print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Tahmin Edilen'); plt.ylabel('Gercek'); plt.title('Karmasiklik Matrisi (v8)')
plt.show()

model.save('duygu_modeli_v8.h5')
with open('class_names_4cat.json', 'w', encoding='utf-8') as f:
    json.dump(class_names, f, ensure_ascii=False)

cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
shutil.copy(cascade_path, 'haarcascade_frontalface_default.xml')

print("\nModel kaydedildi: duygu_modeli_v8.h5")
print("TAMAMLANDI!")
