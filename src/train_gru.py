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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "kalshi_weather_v1")


class TapeGRU(nn.Module):
    def __init__(self, n_feat=5, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 1, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)   # start exactly at the market
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, p_logit):
        _, h = self.gru(x)
        z = torch.cat([h[-1], p_logit[:, None]], dim=1)
        return p_logit + self.head(z).squeeze(1)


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
