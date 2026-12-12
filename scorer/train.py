"""Train a deep autoencoder on NORMAL transactions only; anomaly score = reconstruction error.

Data: Kaggle "Credit Card Fraud Detection" (ULB) -> data/creditcard.csv
      columns: Time, V1..V28, Amount, Class (1 = fraud)
python train.py --csv ../data/creditcard.csv

Uses only PyTorch + NumPy + pandas (no scikit-learn): the scaler, split and metrics are
implemented below, which also keeps the install small.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
ART = Path(__file__).parent / "artifacts"


class AutoEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 20), nn.ReLU(), nn.Linear(20, 10), nn.ReLU(), nn.Linear(10, 5))
        self.dec = nn.Sequential(nn.Linear(5, 10), nn.ReLU(), nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, d))

    def forward(self, x):
        return self.dec(self.enc(x))


class Scaler:
    """Standardisation (z-score), fitted on normal training data."""
    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, x):
        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-8
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def to_json(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_json(cls, d):
        return cls(np.array(d["mean"]), np.array(d["std"]))


def stratified_split(y, test_frac, seed=42):
    """Return train/test index arrays with the same fraud ratio in both."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        k = int(round(len(idx) * test_frac))
        te.append(idx[:k]); tr.append(idx[k:])
    return np.concatenate(tr), np.concatenate(te)


def roc_auc(y, s):
    """Probability a random fraud scores higher than a random normal (Mann-Whitney U)."""
    order = s.argsort()
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def average_precision(y, s):
    """Area under the precision-recall curve (step-wise), i.e. PR-AUC."""
    order = np.argsort(-s)
    yt = y[order]
    tp = np.cumsum(yt)
    precision = tp / np.arange(1, len(yt) + 1)
    return float((precision * yt).sum() / yt.sum())


def recon_error(model, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        t = torch.tensor(x, dtype=torch.float32)
        return ((model(t) - t) ** 2).mean(dim=1).numpy()


def main(csv: str, epochs: int, pct: float):
    df = pd.read_csv(csv)
    X, y = df[FEATURES].values.astype(np.float64), df["Class"].values
    tr, te = stratified_split(y, 0.3)
    X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]

    normal = X_tr[y_tr == 0]
    fit_idx, val_idx = stratified_split(np.zeros(len(normal), dtype=int), 0.15)
    n_fit, n_val = normal[fit_idx], normal[val_idx]
    scaler = Scaler().fit(n_fit)

    torch.manual_seed(42)
    model = AutoEncoder(len(FEATURES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    data = torch.tensor(scaler.transform(n_fit), dtype=torch.float32)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(data))
        total = 0.0
        for i in range(0, len(data), 512):
            b = data[perm[i:i + 512]]
            loss = ((model(b) - b) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
        print(f"epoch {ep + 1}/{epochs} loss {total / len(data):.4f}", flush=True)

    # threshold = high percentile of errors on held-out NORMAL data (no fraud labels used)
    threshold = float(np.percentile(recon_error(model, scaler.transform(n_val)), pct))

    err = recon_error(model, scaler.transform(X_te))
    pred = (err > threshold).astype(int)
    tp = int(((pred == 1) & (y_te == 1)).sum())
    metrics = {"threshold": threshold, "percentile": pct,
               "roc_auc": round(float(roc_auc(y_te, err)), 4),
               "pr_auc": round(average_precision(y_te, err), 4),
               "precision": round(tp / max(pred.sum(), 1), 4),
               "recall": round(tp / max(y_te.sum(), 1), 4),
               "test_rows": int(len(y_te)), "test_frauds": int(y_te.sum()),
               "flagged": int(pred.sum())}
    print(json.dumps(metrics, indent=2))

    ART.mkdir(exist_ok=True)
    torch.save(model.state_dict(), ART / "ae.pt")
    (ART / "scaler.json").write_text(json.dumps(scaler.to_json()))
    (ART / "meta.json").write_text(json.dumps({"features": FEATURES, **metrics}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="../data/creditcard.csv")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--pct", type=float, default=99.0)
    a = ap.parse_args()
    main(a.csv, a.epochs, a.pct)
