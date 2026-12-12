"""FastAPI anomaly-scoring service, called by the Java risk-service.
uvicorn serve:app --port 8001
"""
import json
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel

from train import ART, AutoEncoder, Scaler, recon_error

meta = json.loads((ART / "meta.json").read_text())
FEATURES, THRESHOLD = meta["features"], meta["threshold"]
scaler = Scaler.from_json(json.loads((ART / "scaler.json").read_text()))
model = AutoEncoder(len(FEATURES))
model.load_state_dict(torch.load(ART / "ae.pt"))

app = FastAPI(title="Transaction anomaly scorer")


class Txn(BaseModel):
    features: dict[str, float]   # V1..V28, Amount


@app.post("/score")
def score(t: Txn):
    x = np.array([[t.features.get(f, 0.0) for f in FEATURES]])
    err = float(recon_error(model, scaler.transform(x))[0])
    return {"anomaly_score": err, "threshold": THRESHOLD,
            "normalized": round(err / THRESHOLD, 3), "is_anomaly": err > THRESHOLD}


@app.get("/health")
def health():
    return {"ok": True, "threshold": THRESHOLD}
