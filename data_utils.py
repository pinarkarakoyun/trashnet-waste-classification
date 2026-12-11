"""
data_utils.py — TrashNet ortak veri hattı (K1)
================================================

Herkes veriyi BU dosyadan alır; kendi split'ini veya kendi ön işlemesini yapmaz.

Colab'da kullanım (tek satır veri):

    import sys; sys.path.append(PROJECT_DIR)
    import data_utils as du

    data_root = du.prepare_data(PROJECT_DIR)          # zip'i Drive'dan /content'e açar
    train_ds, val_ds, test_ds = du.get_datasets(
        PROJECT_DIR, data_root, mode="custom", augment=False)   # veya mode="mobilenet"
    class_weights = du.get_class_weights(PROJECT_DIR)          # model.fit(class_weight=...)

Ortak kurallar: SEED=42, 224x224x3, stratified 70/15/15, augmentation sadece train'e.
"""

import hashlib
import os
import shutil
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import tensorflow as tf

# --------------------------------------------------------------------------
# Ortak sabitler — DEĞİŞTİRMEYİN (değişirse herkesin sonucu karşılaştırılamaz)
# --------------------------------------------------------------------------
SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]  # alfabetik
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

# Orijinal TrashNet (Gary Thung) — 512x384'e küçültülmüş sürüm
DATA_URLS = [
    "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip",
    "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip",
]
ZIP_NAME = "dataset-resized.zip"
IMG_EXTS = (".jpg", ".jpeg", ".png")


# --------------------------------------------------------------------------
# 1) İndirme + açma
# --------------------------------------------------------------------------
def download_trashnet(project_dir):
    """Zip'i <project_dir>/data/ altına indirir (zaten varsa atlar). Zip yolunu döner."""
    data_dir = os.path.join(project_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, ZIP_NAME)
    if os.path.exists(zip_path) and zipfile.is_zipfile(zip_path):
        print(f"Zip zaten var: {zip_path}")
        return zip_path

    for url in DATA_URLS:
        try:
            print(f"İndiriliyor: {url}")
            urllib.request.urlretrieve(url, zip_path)
            if zipfile.is_zipfile(zip_path):
                print(f"Tamam ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
                return zip_path
            print("  Gelen dosya zip değil, sonraki kaynak deneniyor.")
        except Exception as e:  # ağ hatası vb.
            print(f"  Başarısız: {e}")
    raise RuntimeError("TrashNet indirilemedi. Zip'i elle data/ klasörüne koyun.")


def prepare_data(project_dir, local_dir="/content/trashnet"):
    """
    Zip'i (gerekirse indirip) hızlı yerel diske açar ve sınıf klasörlerini içeren
    kök dizini döner. Drive'dan doğrudan görüntü okumak çok yavaş olduğu için
    her Colab oturumunda bir kez çalıştırın (~10 sn).
    """
    zip_path = download_trashnet(project_dir)
    root = _find_class_root(local_dir) if os.path.isdir(local_dir) else None
    if root is None:
        print(f"Açılıyor → {local_dir}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(local_dir)
        shutil.rmtree(os.path.join(local_dir, "__MACOSX"), ignore_errors=True)
        root = _find_class_root(local_dir)
    if root is None:
        raise RuntimeError(f"{local_dir} içinde sınıf klasörleri bulunamadı.")
    print(f"Veri kökü: {root}")
    return root


def _find_class_root(base):
    """İçinde 6 sınıf klasörünün hepsi bulunan ilk dizini bulur."""
    for dirpath, dirnames, _ in os.walk(base):
        if "__MACOSX" in dirpath:
            continue
        if set(CLASS_NAMES).issubset(set(dirnames)):
            return dirpath
    return None


# --------------------------------------------------------------------------
# 2) İndeks + kalite kontrolü (EDA için)
# --------------------------------------------------------------------------
def build_index(data_root, check_files=True):
    """
    Her görüntü için bir satır: filepath (data_root'a göre GÖRELİ), label, label_idx.
    check_files=True ise bozuk dosyaları atar ve birebir aynı (md5) kopyaları işaretler.
    """
    rows = []
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(data_root, cls)
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith(IMG_EXTS) and not fname.startswith("."):
                rows.append({"filepath": f"{cls}/{fname}", "label": cls,
                             "label_idx": CLASS_TO_IDX[cls]})
    df = pd.DataFrame(rows)

    if check_files:
        from PIL import Image
        bad, hashes = [], []
        for rel in df["filepath"]:
            full = os.path.join(data_root, rel)
            try:
                with Image.open(full) as im:
                    im.verify()
                with open(full, "rb") as f:
                    hashes.append(hashlib.md5(f.read()).hexdigest())
            except Exception:
                bad.append(rel)
                hashes.append(None)
        df["md5"] = hashes
        if bad:
            print(f"Bozuk dosya ({len(bad)}), çıkarıldı: {bad[:5]}...")
        df = df[~df["filepath"].isin(bad)].reset_index(drop=True)
        df["is_duplicate"] = df.duplicated("md5", keep="first")
        print(f"Toplam: {len(df)} görüntü | birebir kopya: {int(df['is_duplicate'].sum())}")
    return df


# --------------------------------------------------------------------------
# 3) Stratified 70/15/15 split → CSV
# --------------------------------------------------------------------------
def make_splits(df, project_dir, drop_duplicates=True):
    """
    train/val/test.csv dosyalarını <project_dir>/splits/ altına yazar.
    Bu fonksiyon projede BİR KEZ çalıştırılır (K1). Diğerleri sadece load_split kullanır.
    """
    from sklearn.model_selection import train_test_split

    if drop_duplicates and "is_duplicate" in df.columns:
        # Kopya hem train'e hem test'e düşerse test sonucu şişer → kopyaları at
        df = df[~df["is_duplicate"]]
    df = df[["filepath", "label", "label_idx"]].reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label_idx"], random_state=SEED)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label_idx"], random_state=SEED)

    out = os.path.join(project_dir, "splits")
    os.makedirs(out, exist_ok=True)
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        part.sort_values("filepath").to_csv(os.path.join(out, f"{name}.csv"), index=False)

    summary = pd.DataFrame({
        n: p["label"].value_counts().reindex(CLASS_NAMES)
        for n, p in [("train", train_df), ("val", val_df), ("test", test_df)]
    })
    summary.loc["TOTAL"] = summary.sum()
    print(summary)
    return train_df, val_df, test_df


def load_split(project_dir, name):
    """name ∈ {'train','val','test'} → DataFrame."""
    return pd.read_csv(os.path.join(project_dir, "splits", f"{name}.csv"))


# --------------------------------------------------------------------------
# 4) Ön işleme + augmentation
# --------------------------------------------------------------------------
def preprocess_custom(img):
    """Custom CNN: [0,255] → [0,1]"""
    return img / 255.0


def preprocess_mobilenet(img):
    """MobileNetV2: [0,255] → [-1,1]. /255 KULLANMAYIN."""
    return tf.keras.applications.mobilenet_v2.preprocess_input(img)


def preprocess_efficientnet(img):
    """
    EfficientNetB0: Keras modeli Rescaling + Normalization'ı KENDİ İÇİNDE yapar,
    bu yüzden girdi [0,255] kalır. preprocess_input burada bilerek "hiçbir şey yapmaz";
    /255 uygulanırsa model değerleri ikinci kez küçültür ve başarı çöker.
    """
    return tf.keras.applications.efficientnet.preprocess_input(img)


def preprocess_resnet(img):
    """ResNet50 ('caffe'): RGB→BGR + ImageNet kanal ortalaması çıkarılır, ölçekleme YOK."""
    return tf.keras.applications.resnet50.preprocess_input(img)


PREPROCESS = {"custom": preprocess_custom, "mobilenet": preprocess_mobilenet,
              "efficientnet": preprocess_efficientnet, "resnet": preprocess_resnet}

# Geometrik augmentation katmanları (bir kez oluşturulur, seed sabit).
# fill_mode="nearest": "reflect" kenardaki nesnelerin ayna kopyasını köşelere çiziyordu;
# nearest boşluğu kenar (≈ beyaz arka plan) rengiyle doldurur.
_geo_aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED),
    tf.keras.layers.RandomRotation(0.15, fill_mode="nearest", seed=SEED),  # 0.15 × 360° → ±54°
    tf.keras.layers.RandomZoom(0.15, fill_mode="nearest", seed=SEED),
], name="geo_aug")


def color_jitter(img):
    """
    Renk augmentation'ı. img: float32, [0,255], şekil (224,224,3).

    Amaç: farklı ışık koşullarına dayanıklılık, ama materyali ayırt eden renk
    ipuçlarını BOZMADAN:
      - Parlaklık ±%15 ve kontrast 0.85–1.15: farklı oda ışığı / pozlama
      - Doygunluk 0.85–1.15 (hafif): kamera beyaz dengesi farkları
      - Hue (renk tonu) KULLANILMIYOR: kahverengi karton → yeşil, mavi plastik → kırmızı
        olursa model karton/kağıt ve cam/plastik ayrımında kullandığı rengi kaybeder.
    Şiddetler bilerek düşük: TrashNet'te ışık zaten sabit, aşırı jitter gerçekçi değil.
    """
    img = tf.image.random_brightness(img, max_delta=0.15 * 255)
    img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
    img = tf.clip_by_value(img, 0.0, 255.0)          # saturation [0,255] dışını sevmez
    img = tf.image.random_saturation(img, lower=0.85, upper=1.15)
    return img


def augment(img):
    """Sadece train'e uygulanır. img: float32 [0,255]."""
    img = _geo_aug(img, training=True)
    img = color_jitter(img)
    return tf.clip_by_value(img, 0.0, 255.0)


def load_image(path, img_size=IMG_SIZE):
    """Dosyayı oku → RGB → 224x224 float32 [0,255] (henüz normalize değil)."""
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, img_size)
    return tf.cast(img, tf.float32)


def make_dataset(df, data_root, mode="custom", augment_data=False, shuffle=False,
                 batch_size=BATCH_SIZE):
    """DataFrame → tf.data.Dataset of (image, label_idx). Label'lar sparse (int)."""
    if mode not in PREPROCESS:
        raise ValueError(f"mode {sorted(PREPROCESS)} içinden olmalı, gelen: {mode}")
    preprocess = PREPROCESS[mode]
    paths = [os.path.join(data_root, p) for p in df["filepath"]]
    labels = df["label_idx"].astype("int32").values

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    # Decode + resize bir kez yapılır, uint8 olarak RAM'de tutulur (~150 KB/görüntü,
    # train için ~260 MB). Sonraki epoch'larda JPEG tekrar okunmaz → eğitim çok hızlanır.
    def _load(path, label):
        img = tf.cast(tf.clip_by_value(tf.round(load_image(path)), 0, 255), tf.uint8)
        return img, label

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)

    # Augmentation cache'ten SONRA → her epoch farklı rastgele dönüşüm
    def _finish(img, label):
        img = tf.cast(img, tf.float32)
        if augment_data:
            img = augment(img)
        return preprocess(img), label

    ds = ds.map(_finish, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def get_datasets(project_dir, data_root, mode="custom", augment=False,
                 batch_size=BATCH_SIZE):
    """
    Herkesin kullanacağı tek giriş noktası.
    Döner: train_ds (karışık, augment opsiyonel), val_ds, test_ds (sıralı, augment YOK).
    test_ds sırası load_split(project_dir, 'test') ile birebir aynıdır → hata galerisi için.
    """
    tr, va, te = (load_split(project_dir, n) for n in ("train", "val", "test"))
    train_ds = make_dataset(tr, data_root, mode, augment_data=augment, shuffle=True,
                            batch_size=batch_size)
    val_ds = make_dataset(va, data_root, mode, batch_size=batch_size)
    test_ds = make_dataset(te, data_root, mode, batch_size=batch_size)
    return train_ds, val_ds, test_ds


def preprocess_single_image(path, mode="custom"):
    """Demo (K5) için: tek dosya → (1,224,224,3) model girdisi."""
    return PREPROCESS[mode](load_image(path))[tf.newaxis, ...]


# --------------------------------------------------------------------------
# 5) Class weight
# --------------------------------------------------------------------------
def get_class_weights(project_dir):
    """sklearn 'balanced' ağırlıkları, train split'ten. {class_idx: weight}"""
    from sklearn.utils.class_weight import compute_class_weight

    y = load_split(project_dir, "train")["label_idx"].values
    w = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y)
    return {i: float(v) for i, v in enumerate(w)}


def set_seed(seed=SEED):
    """Her notebook'un başında çağırın."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
