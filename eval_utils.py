"""
eval_utils.py — Ortak değerlendirme fonksiyonları (K4 sahibi; iskelet K1 tarafından)
=====================================================================================

    import eval_utils as eu
    res = eu.evaluate_model(model, test_ds, name="customcnn_aug1_cw0")
    eu.log_result(PROJECT_DIR, model, res, model_path, aug=1, cw=0)

Tüm deneyler results/results.csv'ye tek satır olarak eklenir.
Kolonlar: model, aug, cw, accuracy, macro_f1, params, size_mb, ms_per_img
(+ ek bilgi: trash_precision, trash_recall, device, timestamp)
"""

import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from data_utils import CLASS_NAMES, IMG_SIZE

RESULTS_COLUMNS = ["model", "aug", "cw", "accuracy", "macro_f1", "params", "size_mb",
                   "ms_per_img", "trash_precision", "trash_recall", "device", "timestamp"]


def predict_dataset(model, ds):
    """(y_true, y_prob) döner. ds sıralı olmalı (get_datasets'in val/test'i öyle)."""
    y_true = np.concatenate([y.numpy() for _, y in ds])
    y_prob = model.predict(ds, verbose=0)
    return y_true, y_prob


def evaluate_model(model, test_ds, name="model", verbose=True):
    """
    Döner (dict): accuracy, macro_f1, per_class (DataFrame: precision/recall/f1/support),
    confusion_matrix, y_true, y_pred, y_prob.
    """
    y_true, y_prob = predict_dataset(model, test_ds)
    y_pred = y_prob.argmax(axis=1)
    labels = list(range(len(CLASS_NAMES)))

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 zero_division=0)
    per_class = pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s},
                             index=CLASS_NAMES)
    res = {
        "name": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels,
                             zero_division=0),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
        "y_true": y_true, "y_pred": y_pred, "y_prob": y_prob,
    }
    if verbose:
        print(f"=== {name} ===  accuracy={res['accuracy']:.4f}  macro-F1={res['macro_f1']:.4f}")
        print(classification_report(y_true, y_pred, labels=labels,
                                    target_names=CLASS_NAMES, digits=3, zero_division=0))
    return res


def model_size(model, model_path=None):
    """
    (parametre sayısı, MB). Boyut, modelin optimizer'SIZ temiz bir .keras kopyasından
    ölçülür: eğitimden kalan .keras dosyaları Adam durumunu da içerir (~3x şişkin),
    bu da modeller arası karşılaştırmayı bozar. model_path geriye uyumluluk için duruyor.
    """
    import tempfile
    params = int(model.count_params())
    # Not: Keras 3'te clone_model ve save_weights optimizer'ı da taşıyor;
    # config'ten sıfırdan kurmak optimizer'sız tek güvenilir yol.
    clean = model.__class__.from_config(model.get_config())
    clean.set_weights(model.get_weights())
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "m.keras")
        clean.save(p)
        size_mb = os.path.getsize(p) / 1e6
    return params, size_mb


def inference_time(model, n_images=100, warmup=10):
    """
    Ortak kural: batch=1, warm-up sonrası n_images görüntünün ortalaması (ms/görüntü).
    Rastgele girdi kullanılır — süre içerikten bağımsızdır, sadece donanım/mimariye bağlıdır.
    Döner: (ms_per_img, device_str)
    """
    x = tf.random.uniform((1, *IMG_SIZE, 3))
    infer = tf.function(lambda t: model(t, training=False))
    for _ in range(warmup):
        infer(x).numpy()
    times = []
    for _ in range(n_images):
        t0 = time.perf_counter()
        infer(x).numpy()  # .numpy() → GPU işinin bitmesini bekler
        times.append(time.perf_counter() - t0)
    device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    return 1000 * float(np.mean(times)), device


def log_result(project_dir, model, res, model_path=None, aug=0, cw=0, name=None):
    """Bir deneyi results/results.csv'ye ekler ve satırı döner."""
    params, size_mb = model_size(model, model_path)
    ms, device = inference_time(model)
    pc = res["per_class"]
    row = {
        "model": name or res["name"], "aug": int(aug), "cw": int(cw),
        "accuracy": round(res["accuracy"], 4), "macro_f1": round(res["macro_f1"], 4),
        "params": params, "size_mb": round(size_mb, 2) if size_mb else None,
        "ms_per_img": round(ms, 2),
        "trash_precision": round(pc.loc["trash", "precision"], 4),
        "trash_recall": round(pc.loc["trash", "recall"], 4),
        "device": device, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    out = os.path.join(project_dir, "results", "results.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    new = pd.DataFrame([row], columns=RESULTS_COLUMNS)
    if os.path.exists(out):
        # Aynı model adı tekrar loglanırsa (notebook yeniden çalıştı) eski satırın yerine geçer
        old = pd.read_csv(out)
        replaced = (old["model"] == row["model"]).any()
        new = pd.concat([old[old["model"] != row["model"]], new], ignore_index=True)
        if replaced:
            print(f"(Uyarı: '{row['model']}' zaten vardı, eski satır güncellendi)")
    new.to_csv(out, index=False)
    print(f"results.csv'ye eklendi: {row['model']} | macro-F1={row['macro_f1']} | "
          f"{params:,} param | {row['ms_per_img']} ms ({device})")
    return row


def top_confusions(cm, k=5):
    """Confusion matrix'te en çok karışan (gerçek → tahmin) çiftleri."""
    pairs = [(CLASS_NAMES[i], CLASS_NAMES[j], int(cm[i, j]))
             for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    return pd.DataFrame(sorted(pairs, key=lambda t: -t[2])[:k],
                        columns=["true", "predicted", "count"])
