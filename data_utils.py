"""
data_utils.py — shared TrashNet data pipeline (K1)
================================================

Everyone loads the data through THIS file; nobody makes their own split or preprocessing.

Usage in Colab (data in one line):

    import sys; sys.path.append(PROJECT_DIR)
    import data_utils as du

    data_root = du.prepare_data(PROJECT_DIR)          # extracts the zip from Drive to /content
    train_ds, val_ds, test_ds = du.get_datasets(
        PROJECT_DIR, data_root, mode="custom", augment=False)   # or mode="mobilenet"
    class_weights = du.get_class_weights(PROJECT_DIR)          # model.fit(class_weight=...)

Shared rules: SEED=42, 224x224x3, stratified 70/15/15, augmentation on train only.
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
# Shared constants — DO NOT CHANGE (otherwise results are no longer comparable)
# --------------------------------------------------------------------------
SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]  # alphabetical
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

# Original TrashNet (Gary Thung) — version resized to 512x384
DATA_URLS = [
    "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip",
    "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip",
]
ZIP_NAME = "dataset-resized.zip"
IMG_EXTS = (".jpg", ".jpeg", ".png")


# --------------------------------------------------------------------------
# 1) Download + extract
# --------------------------------------------------------------------------
def download_trashnet(project_dir):
    """Downloads the zip to <project_dir>/data/ (skips if it exists). Returns the zip path."""
    data_dir = os.path.join(project_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, ZIP_NAME)
    if os.path.exists(zip_path) and zipfile.is_zipfile(zip_path):
        print(f"Zip already exists: {zip_path}")
        return zip_path

    for url in DATA_URLS:
        try:
            print(f"Downloading: {url}")
            urllib.request.urlretrieve(url, zip_path)
            if zipfile.is_zipfile(zip_path):
                print(f"Done ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
                return zip_path
            print("  The downloaded file is not a zip, trying the next source.")
        except Exception as e:  # network errors etc.
            print(f"  Failed: {e}")
    raise RuntimeError("Could not download TrashNet. Put the zip in data/ manually.")


def prepare_data(project_dir, local_dir="/content/trashnet"):
    """
    Extracts the zip (downloading it if needed) to the fast local disk and returns the
    root folder that holds the class folders. Reading images directly from Drive is very
    slow, so run this once per Colab session (~10 s).
    """
    zip_path = download_trashnet(project_dir)
    root = _find_class_root(local_dir) if os.path.isdir(local_dir) else None
    if root is None:
        print(f"Extracting → {local_dir}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(local_dir)
        shutil.rmtree(os.path.join(local_dir, "__MACOSX"), ignore_errors=True)
        root = _find_class_root(local_dir)
    if root is None:
        raise RuntimeError(f"No class folders found in {local_dir}.")
    print(f"Data root: {root}")
    return root


def _find_class_root(base):
    """Finds the first folder that contains all 6 class folders."""
    for dirpath, dirnames, _ in os.walk(base):
        if "__MACOSX" in dirpath:
            continue
        if set(CLASS_NAMES).issubset(set(dirnames)):
            return dirpath
    return None


# --------------------------------------------------------------------------
# 2) Index + quality check (for EDA)
# --------------------------------------------------------------------------
def build_index(data_root, check_files=True):
    """
    One row per image: filepath (RELATIVE to data_root), label, label_idx.
    With check_files=True, drops corrupted files and flags byte-identical (md5) copies.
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
            print(f"Corrupted files ({len(bad)}), removed: {bad[:5]}...")
        df = df[~df["filepath"].isin(bad)].reset_index(drop=True)
        df["is_duplicate"] = df.duplicated("md5", keep="first")
        print(f"Total: {len(df)} images | exact duplicates: {int(df['is_duplicate'].sum())}")
    return df


# --------------------------------------------------------------------------
# 3) Stratified 70/15/15 split → CSV
# --------------------------------------------------------------------------
def make_splits(df, project_dir, drop_duplicates=True):
    """
    Writes train/val/test.csv to <project_dir>/splits/.
    This function is run ONCE in the project (K1). Everyone else only uses load_split.
    """
    from sklearn.model_selection import train_test_split

    if drop_duplicates and "is_duplicate" in df.columns:
        # A copy landing in both train and test would inflate the test score → drop duplicates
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
# 4) Preprocessing + augmentation
# --------------------------------------------------------------------------
def preprocess_custom(img):
    """Custom CNN: [0,255] → [0,1]"""
    return img / 255.0


def preprocess_mobilenet(img):
    """MobileNetV2: [0,255] → [-1,1]. Do NOT use /255."""
    return tf.keras.applications.mobilenet_v2.preprocess_input(img)


def preprocess_efficientnet(img):
    """
    EfficientNetB0: the Keras model does Rescaling + Normalization INSIDE the model,
    so the input stays in [0,255]. preprocess_input deliberately does nothing here;
    applying /255 would shrink the values a second time and ruin performance.
    """
    return tf.keras.applications.efficientnet.preprocess_input(img)


def preprocess_resnet(img):
    """ResNet50 ('caffe'): RGB→BGR + ImageNet channel means subtracted, NO scaling."""
    return tf.keras.applications.resnet50.preprocess_input(img)


PREPROCESS = {"custom": preprocess_custom, "mobilenet": preprocess_mobilenet,
              "efficientnet": preprocess_efficientnet, "resnet": preprocess_resnet}

# Geometric augmentation layers (created once, fixed seed).
# fill_mode="nearest": "reflect" drew mirrored copies of objects into the corners;
# nearest fills the gap with the edge color (≈ white background).
_geo_aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED),
    tf.keras.layers.RandomRotation(0.15, fill_mode="nearest", seed=SEED),  # 0.15 × 360° → ±54°
    tf.keras.layers.RandomZoom(0.15, fill_mode="nearest", seed=SEED),
], name="geo_aug")


def color_jitter(img):
    """
    Color augmentation. img: float32, [0,255], shape (224,224,3).

    Goal: robustness to different lighting, WITHOUT destroying the color cues
    that tell materials apart:
      - Brightness ±15% and contrast 0.85–1.15: different room light / exposure
      - Saturation 0.85–1.15 (mild): camera white-balance differences
      - Hue is NOT used: if brown cardboard → green or blue plastic → red,
        the model loses the color it uses to separate cardboard/paper and glass/plastic.
    Strengths are deliberately low: TrashNet lighting is already uniform, strong jitter is unrealistic.
    """
    img = tf.image.random_brightness(img, max_delta=0.15 * 255)
    img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
    img = tf.clip_by_value(img, 0.0, 255.0)          # saturation needs values in [0,255]
    img = tf.image.random_saturation(img, lower=0.85, upper=1.15)
    return img


def augment(img):
    """Applied to train only. img: float32 [0,255]."""
    img = _geo_aug(img, training=True)
    img = color_jitter(img)
    return tf.clip_by_value(img, 0.0, 255.0)


def load_image(path, img_size=IMG_SIZE):
    """Read file → RGB → 224x224 float32 [0,255] (not normalized yet)."""
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, img_size)
    return tf.cast(img, tf.float32)


def make_dataset(df, data_root, mode="custom", augment_data=False, shuffle=False,
                 batch_size=BATCH_SIZE):
    """DataFrame → tf.data.Dataset of (image, label_idx). Label'lar sparse (int)."""
    if mode not in PREPROCESS:
        raise ValueError(f"mode must be one of {sorted(PREPROCESS)}, got: {mode}")
    preprocess = PREPROCESS[mode]
    paths = [os.path.join(data_root, p) for p in df["filepath"]]
    labels = df["label_idx"].astype("int32").values

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    # Decode + resize is done once and kept in RAM as uint8 (~150 KB/image,
    # ~260 MB for train). Later epochs do not re-read the JPEGs → much faster training.
    def _load(path, label):
        img = tf.cast(tf.clip_by_value(tf.round(load_image(path)), 0, 255), tf.uint8)
        return img, label

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)

    # Augmentation AFTER the cache → a different random transform every epoch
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
    Single entry point for everyone.
    Returns: train_ds (shuffled, optional augmentation), val_ds, test_ds (in order, NO augmentation).
    test_ds has exactly the same order as load_split(project_dir, 'test') → for the error gallery.
    """
    tr, va, te = (load_split(project_dir, n) for n in ("train", "val", "test"))
    train_ds = make_dataset(tr, data_root, mode, augment_data=augment, shuffle=True,
                            batch_size=batch_size)
    val_ds = make_dataset(va, data_root, mode, batch_size=batch_size)
    test_ds = make_dataset(te, data_root, mode, batch_size=batch_size)
    return train_ds, val_ds, test_ds


def preprocess_single_image(path, mode="custom"):
    """For the demo (K5): single file → (1,224,224,3) model input."""
    return PREPROCESS[mode](load_image(path))[tf.newaxis, ...]


# --------------------------------------------------------------------------
# 5) Class weight
# --------------------------------------------------------------------------
def get_class_weights(project_dir):
    """sklearn 'balanced' weights, from the train split. {class_idx: weight}"""
    from sklearn.utils.class_weight import compute_class_weight

    y = load_split(project_dir, "train")["label_idx"].values
    w = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y)
    return {i: float(v) for i, v in enumerate(w)}


def set_seed(seed=SEED):
    """Call this at the top of every notebook."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
