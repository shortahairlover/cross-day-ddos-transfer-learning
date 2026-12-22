"""Protokol eksperimen deep learning: grid search 5-fold CV dan pelatihan dua tahap (sumber -> fine-tune target)."""
import itertools
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from .dl import evaluate, inference_ms, n_params, size_mb, train_model


def cv_grid(make_model, grid, M, y, strat, epochs, n_splits=5, seed=42, log=print):
    """Grid search terbatas dengan stratified K-fold pada domain sumber.
    make_model(params) -> model baru; grid berisi 'lr' dan 'mode' + parameter arsitektur."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(M, strat))  # stratifikasi per jenis serangan
    rows = []
    for combo in itertools.product(*grid.values()):
        p = dict(zip(grid, combo))
        t0, scores = time.time(), []
        for tr, va in folds:
            model, _ = train_model(make_model(p), M[tr], y[tr], epochs=epochs, lr=p["lr"], mode=p["mode"], seed=seed)
            scores.append(evaluate(model, M[va], y[va]))
            del model
            torch.cuda.empty_cache()
        s = pd.DataFrame(scores)
        rows.append({"params": str(p), "f1_mean": s.f1.mean(), "f1_std": s.f1.std(), "f1_macro_mean": s.f1_macro.mean(),
                     "fpr_mean": s.fpr.mean(), "waktu_s": time.time() - t0})
        log(f"  {p}: F1={s.f1.mean():.5f}±{s.f1.std():.5f} FPR={s.fpr.mean():.4f} ({time.time() - t0:.0f}s)")
    cv = pd.DataFrame(rows)
    best = eval(cv.sort_values(["f1_mean", "fpr_mean"], ascending=[False, True]).iloc[0].params)
    return cv, best


def two_stage(make_model, p, Ms, ys, Mf, yf, Mt, yt, epochs, ft_epochs, ft_lr_factor=0.1, seed=42, log=print):
    """Tahap 1: latih ulang di seluruh data sumber. Tahap 2: fine-tune (semua lapisan) di data fine-tune target.
    Kedua tahap dievaluasi pada data uji akhir target. Bobot kelas dihitung dari data tiap tahap."""
    t0 = time.time()
    model, h1 = train_model(make_model(p), Ms, ys, epochs=epochs, lr=p["lr"], mode=p["mode"], seed=seed)
    t_src = time.time() - t0
    r_src = evaluate(model, Mt, yt)
    log(f"  tahap 1 (sumber saja): F1={r_src['f1']:.5f} FPR={r_src['fpr']:.4f} ({t_src:.0f}s)")
    source_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    t0 = time.time()
    model, h2 = train_model(model, Mf, yf, epochs=ft_epochs, lr=p["lr"] * ft_lr_factor, mode="full", seed=seed)
    t_ft = time.time() - t0
    r_ft = evaluate(model, Mt, yt)
    log(f"  tahap 2 (fine-tune):   F1={r_ft['f1']:.5f} FPR={r_ft['fpr']:.4f} ({t_ft:.0f}s)")

    eff = {"n_parameter": n_params(model), "ukuran_MB": size_mb(model),
           "inferensi_ms_gpu": inference_ms(model, Mt[:20000], "cuda"),
           "inferensi_ms_cpu": inference_ms(model, Mt[:2000], "cpu")}
    rows = [{"skenario": "sumber saja", **r_src, "waktu_latih_s": t_src, **eff},
            {"skenario": "sumber + fine-tune", **r_ft, "waktu_latih_s": t_src + t_ft, **eff}]
    hist = pd.concat([pd.DataFrame(h1).assign(tahap="sumber"), pd.DataFrame(h2).assign(tahap="fine-tune")])
    return model, source_state, rows, hist


def per_attack(model_or_pred, Mt, yt, att):
    """Akurasi per jenis serangan (Benign = 1-FPR, serangan = recall)."""
    from .dl import predict_proba
    pred = model_or_pred if isinstance(model_or_pred, np.ndarray) else (predict_proba(model_or_pred, Mt) >= 0.5)
    return pd.Series(pred.astype(int) == yt).groupby(att).mean()
