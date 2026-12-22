"""Fungsi bantu: memuat data, metrik evaluasi, dan pencatatan hasil."""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from .config import DATA_PROCESSED, RESULTS


def load_split(name):
    """name: 'source' | 'target_finetune' | 'target_test' -> (X, y, attack, features)."""
    df = pd.read_parquet(DATA_PROCESSED / f"{name}.parquet")
    features = json.load(open(DATA_PROCESSED / "meta.json"))["features"]
    return df[features].to_numpy(np.float32), df["y"].to_numpy(np.int64), df["attack"].to_numpy(), features


def class_weights(y):
    """w_c = N / (C * N_c)  (Persamaan 3.1 proposal), dihitung dari data latih yang diberikan."""
    classes, counts = np.unique(y, return_counts=True)
    return {int(c): len(y) / (len(classes) * n) for c, n in zip(classes, counts)}


def sample_weights(y):
    w = class_weights(y)
    return np.array([w[int(v)] for v in y], dtype=np.float32)


def clf_metrics(y_true, y_pred):
    """Positif = DDoS (1), negatif = Benign (0)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


def time_inference(predict_fn, X, repeats=3):
    """Rata-rata waktu inferensi per sampel (ms) atas beberapa ulangan."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) / len(X) * 1000)


def save_results(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / name, index=False)
    return df
