"""
GRU over the last N trades. It predicts a correction to the market:

    logit P(YES) = logit(market price) + GRU(trade sequence)

so a network that learns nothing reproduces the market baseline exactly, and
any improvement in Brier score is information the price did not already have.

  python src/train_gru.py --epochs 1   # timing run for the compute plan
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from pathlib import Path

# ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# D = os.path.join(ROOT, "data", "kalshi_weather_v1")

DATA_DIR = (Path(__file__).resolve().parent[1] / "data" / "kalshi_weather_v1")

def load_data():
    windows = np.load(DATA_DIR / "windows.npz")
    metadata = pd.read_parquet(DATA_DIR / "windows_meta.parquet")

    features = torch.as_tensor(windows["X"])

    probabilities = torch.as_tensor(np.clip(windows["P"], 0.01, 0.99))
    market_logits = torch.logit(probabilities)

    labels = torch.as_tensor(windows["y"])

    values = metadata["split"].to_numpy()
    idx = {split: np.flatnonzero(split_names == split)
           for split in ("train", "val")}

    return features, market_logits, labels, idx


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")

def brier_score(probabilities: np.ndarray, labels: np.mdarray) -> float:
    return float(np.mean((probabilities - labels)**2))


class TapeGRU(nn.Module):
    def __init__(self, n_feat=5, hidden=64):
        super().__init__()

        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, 32), nn.ReLU(), nn.Linear(32, 1))

        nn.init.zeros_(self.head[-1].weight)   # start exactly at the market
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, trades: torch.Tensor, p_logit):
        _, h = self.gru(trades)

        z = torch.cat([h[-1], p_logit[:, None]], dim=1)

        return p_logit + self.head(z).squeeze(1)

@torch.no_grad()
def evaluate(
    model: nn.Module,
    features: torch.Tensor,
    market_logits: torch.Tensor,
    labels: torch.Tensor,
    indexes: np.ndarray,
    device: torch.device,
    eval_batch_size: int = 4096,
) -> float:
    model.eval()
    predictions = []

    for start in range(0, len(indexes), eval_batch_size):
        batch_idx = indexes[start : start + eval_batch_size]

        logits = model(features[batch_idx].to(device),
                       market_logits[batch_idx].to(device),
                       )
        predictions.append(torch.sigmoid(logits).cpu())
    
    probabilities = torch.cat(predictions).numpy()
    actual = labels[indexes].numpy()

    return brier_score(probabilities, actual)


def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    features: torch.Tensor,
    market_logits: torch.Tensor,
    labels: torch.Tensor,
    indexes: np.ndarray,
    device: torch.device,
    batch_size: int,
    rng: np.random.Generator,
) -> float:
    model.train()
    
    perm_idx = rng.permutation(indexes)
    total_loss = 0.0
    total_examples = 0

    for start in range(0, len(perm_idx), batch_size):
        batch_idx = perm_idx[start: start + batch_idx]

        batch_features = features[batch_indices].to(device)
        batch_market_logits = market_logits[batch_indices].to(device)
        batch_labels = labels[batch_indices].to(device)

        logits = model(batch_features, batch_market_logits)
        loss = loss_function(logits, batch_labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_count = len(batch_idx)
        total_loss += loss.item() * batch_count
        total_examples += batch_count

    
    return total_loss/total_examples



def main(epochs, hidden, batch, lr, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    w = np.load(os.path.join(D, "windows.npz"))
    meta = pd.read_parquet(os.path.join(D, "windows_meta.parquet"))
    X = torch.tensor(w["X"])
    P = torch.tensor(np.clip(w["P"], 0.01, 0.99))
    PL = torch.log(P / (1 - P))
    y = torch.tensor(w["y"])
    idx = {s: np.where(meta.split.values == s)[0] for s in ("train", "val")}

    model = TapeGRU(X.shape[2], hidden).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    print(f"device={dev}  params={n_params:,}  train={len(idx['train']):,}  val={len(idx['val']):,}")

    def evaluate(ix):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(ix), 4096):
                b = ix[i:i + 4096]
                out.append(torch.sigmoid(model(X[b].to(dev), PL[b].to(dev))).cpu())
        p = torch.cat(out).numpy()
        return float(np.mean((p - y[ix].numpy()) ** 2))

    print(f"epoch 0  val Brier {evaluate(idx['val']):.4f}  (= market baseline)")
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        perm = np.random.permutation(idx["train"])
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = lossf(model(X[b].to(dev), PL[b].to(dev)), y[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if dev == "mps":
            torch.mps.synchronize()
        dt = time.time() - t0
        print(f"epoch {ep}  train loss {loss.item():.4f}  val Brier {evaluate(idx['val']):.4f}  "
              f"epoch time {dt:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.epochs, a.hidden, a.batch, a.lr, a.seed)
