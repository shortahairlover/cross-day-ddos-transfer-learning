"""Kode deep learning bersama: representasi matriks, model, pelatihan, evaluasi."""
import copy
import io
import math
import time

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import class_weights, clf_metrics

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------- representasi matriks
def matrix_side(n_features):
    return math.ceil(math.sqrt(n_features))


def to_matrix(X):
    """(N, F) -> (N, 1, S, S): vektor fitur di-padding nol lalu dibentuk matriks S x S (baris demi baris)."""
    n, f = X.shape
    s = matrix_side(f)
    out = np.zeros((n, s * s), dtype=np.float32)
    out[:, :f] = X
    return out.reshape(n, 1, s, s)


# ---------------------------------------------------------------- model
class PretrainedNet(nn.Module):
    """Backbone ImageNet (timm). Matriks 1 kanal -> 3 kanal -> resize -> normalisasi ImageNet."""

    def __init__(self, arch, img_size=32, pretrained=True, dropout=0.2):
        super().__init__()
        self.img_size = img_size
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0)
        self.backbone.eval()
        with torch.no_grad():  # dimensi keluaran backbone (MobileNetV3 punya conv_head tambahan)
            dim = self.backbone(torch.zeros(2, 3, img_size, img_size)).shape[1]
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))
        self.register_buffer("mean", IMAGENET_MEAN.clone())
        self.register_buffer("std", IMAGENET_STD.clone())

    def forward(self, x):
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="nearest").repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        return self.head(self.backbone(x)).squeeze(1)

    def set_trainable(self, mode):
        """mode: 'full' = semua lapisan dilatih; 'head' = backbone dibekukan, hanya head yang dilatih."""
        for p in self.backbone.parameters():
            p.requires_grad = mode == "full"


class LightCNN(nn.Module):
    """CNN ringan dilatih dari awal (tanpa ImageNet) langsung pada matriks S x S."""

    def __init__(self, channels=(32, 64), dropout=0.2):
        super().__init__()
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(),
            nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c2, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)

    def set_trainable(self, mode):
        for p in self.features.parameters():
            p.requires_grad = mode == "full"


# ---------------------------------------------------------------- pelatihan
def _batches(M, y, w, bs, shuffle, rng):
    idx = rng.permutation(len(M)) if shuffle else np.arange(len(M))
    for i in range(0, len(M), bs):
        j = idx[i:i + bs]
        yield (torch.from_numpy(M[j]).to(DEVICE, non_blocking=True),
               torch.from_numpy(y[j]).float().to(DEVICE),
               torch.from_numpy(w[j]).to(DEVICE))


def train_model(model, M, y, epochs, lr, batch_size=512, mode="full", seed=42, verbose=False):
    """Latih dengan weighted BCE (Pers. 3.2). Bobot kelas dihitung dari (M, y) yang diberikan."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cw = class_weights(y)
    w = np.where(y == 1, cw[1], cw[0]).astype(np.float32)
    model.to(DEVICE).set_trainable(mode)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(M) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    history = []
    for ep in range(epochs):
        model.train()
        if mode == "head" and hasattr(model, "backbone"):
            model.backbone.eval()  # BatchNorm backbone tetap memakai statistik pralatih
        t0, tot = time.time(), 0.0
        for xb, yb, wb in _batches(M, y, w, batch_size, True, rng):
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                logits = model(xb)
            loss = (F.binary_cross_entropy_with_logits(logits.float(), yb, reduction="none") * wb).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(yb)
        history.append({"epoch": ep + 1, "loss": tot / len(M), "detik": time.time() - t0})
        if verbose:
            print(f"  epoch {ep + 1}/{epochs} loss={tot / len(M):.5f} ({time.time() - t0:.1f}s)")
    return model, history


@torch.no_grad()
def predict_proba(model, M, batch_size=4096):
    model.to(DEVICE).eval()
    out = []
    for i in range(0, len(M), batch_size):
        xb = torch.from_numpy(M[i:i + batch_size]).to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            out.append(torch.sigmoid(model(xb).float()).cpu().numpy())
    return np.concatenate(out)


def evaluate(model, M, y, threshold=0.5):
    return clf_metrics(y, (predict_proba(model, M) >= threshold).astype(int))


# ---------------------------------------------------------------- efisiensi
def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


@torch.no_grad()
def inference_ms(model, M, device="cuda", batch_size=1024, repeats=3):
    """Waktu inferensi per sampel (ms), FP32, termasuk transfer data ke perangkat."""
    m = copy.deepcopy(model).to(device).eval()
    x = torch.from_numpy(M)
    for i in range(0, min(len(x), batch_size * 2), batch_size):  # warm-up
        m(x[i:i + batch_size].to(device))
    times = []
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, len(x), batch_size):
            m(x[i:i + batch_size].to(device))
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.median(times) / len(x) * 1000)
