"""
Main experiment. Compares the market price against:
  recalibrated - logistic regression on logit(price)
  mlp          - small MLP on summary features of the trade window
  gru_price    - GRU that only sees prices and timing (ablation)
  gru_full     - GRU over all 5 trade features

All learned models output logit(price) + correction, last layer starts at 0,
so before training they are exactly the market. Early stopping on val Brier.
Test set is only scored at the end.

  python src/experiment.py --seeds 3 --epochs 20
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "kalshi_weather_v1")
OUT = os.path.join(ROOT, "results")
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def logit(p, eps=0.01):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class TapeGRU(nn.Module):
    def __init__(self, n_feat, hidden=64, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden + 1, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, pl):
        _, h = self.gru(x)
        return pl + self.head(torch.cat([self.drop(h[-1]), pl[:, None]], 1)).squeeze(1)


class SummaryMLP(nn.Module):
    def __init__(self, n_in, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, pl):
        return pl + self.net(torch.cat([x, pl[:, None]], 1)).squeeze(1)


def summaries(X):
    """Hand-built window features: price change, net taker flow, volume, trade rate."""
    real = (np.abs(X).sum(2) > 0)                     # non-padded rows
    n = real.sum(1).clip(1)
    price, size, side, gap, hrs = (X[..., i] for i in range(5))
    first = np.array([price[i, -n[i]] for i in range(len(X))])
    last = price[:, -1]
    flow = (side * size * real).sum(1) / n            # net YES-taker pressure
    vol = (size * real).sum(1)
    span = np.array([hrs[i, -n[i]] - hrs[i, -1] for i in range(len(X))])
    rate = np.log1p(n / (span * 48 + 1e-3))
    f = np.stack([last - first, flow, np.log1p(vol), rate, np.log1p(n), hrs[:, -1]], 1)
    return f.astype(np.float32)


def train(make, Xin, PL, y, idx, epochs, lr, batch, seed, patience=4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()

    def predict(ix):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(ix), 4096):
                b = ix[i:i + 4096]
                out.append(torch.sigmoid(model(Xin[b].to(DEV), PL[b].to(DEV))).cpu())
        return torch.cat(out).numpy()

    def vbrier():
        return float(np.mean((predict(idx["val"]) - y[idx["val"]].numpy()) ** 2))

    best, best_state, bad, log = vbrier(), None, 0, []
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    t_epochs = []
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        perm = np.random.permutation(idx["train"])
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = lossf(model(Xin[b].to(DEV), PL[b].to(DEV)), y[b].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if DEV == "mps":
            torch.mps.synchronize()
        t_epochs.append(time.time() - t0)
        vb = vbrier()
        log.append(vb)
        if vb < best - 1e-6:
            best, bad = vb, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return predict, {"val_curve": log, "epoch_s": float(np.mean(t_epochs)), "best_val": best}


def boot_ci(diff, groups, n=2000, seed=0):
    """95% CI of mean(diff), resampling whole city-days."""
    df = pd.DataFrame({"d": diff, "g": groups}).groupby("g").d.agg(["sum", "count"])
    s, c = df["sum"].values, df["count"].values
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(s), (n, len(s)))
    m = s[k].sum(1) / c[k].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(seeds, epochs, lr, batch):
    os.makedirs(OUT, exist_ok=True)
    w = np.load(os.path.join(D, "windows.npz"))
    meta = pd.read_parquet(os.path.join(D, "windows_meta.parquet"))
    Xn, Pn, yn = w["X"], w["P"], w["y"]
    idx = {s: np.where(meta.split.values == s)[0] for s in ("train", "val", "test")}
    print(f"device={DEV}  examples={len(yn):,}  " + "  ".join(f"{k}={len(v):,}" for k, v in idx.items()))

    PL = torch.tensor(logit(Pn), dtype=torch.float32)
    y = torch.tensor(yn)
    X_full = torch.tensor(Xn)
    X_price = torch.tensor(Xn[..., [0, 3, 4]])         # price, gap, time: no size, no side
    S = summaries(Xn)
    mu, sd = S[idx["train"]].mean(0), S[idx["train"]].std(0) + 1e-6
    X_sum = torch.tensor((S - mu) / sd)

    preds = {"market": Pn.astype(np.float64)}
    lr_cal = LogisticRegression().fit(logit(Pn[idx["train"]])[:, None], yn[idx["train"]])
    preds["recalibrated"] = lr_cal.predict_proba(logit(Pn)[:, None])[:, 1]

    specs = {
        "mlp":       (lambda: SummaryMLP(X_sum.shape[1]), X_sum),
        "gru_price": (lambda: TapeGRU(3), X_price),
        "gru_full":  (lambda: TapeGRU(5), X_full),
    }
    info = {}
    allix = np.arange(len(yn))
    for name, (make, Xin) in specs.items():
        ps, runs = [], []
        for sd_ in range(seeds):
            t0 = time.time()
            predict, r = train(make, Xin, PL, y, idx, epochs, lr, batch, sd_)
            ps.append(predict(allix))
            r["wall_s"] = time.time() - t0
            runs.append(r)
            print(f"{name:10} seed {sd_}  best val Brier {r['best_val']:.5f}  "
                  f"epochs {len(r['val_curve'])}  {r['epoch_s']:.1f}s/epoch")
        preds[name] = np.mean(ps, 0)                    # seed ensemble
        info[name] = runs

    rows = []
    for split in ("val", "test"):
        for h in [None] + sorted(meta.horizon_h.unique()):
            ix = idx[split] if h is None else idx[split][meta.horizon_h.values[idx[split]] == h]
            row = {"split": split, "horizon_h": "all" if h is None else int(h), "n": len(ix)}
            for k, p in preds.items():
                row[k] = float(np.mean((p[ix] - yn[ix]) ** 2))
            row["climatology"] = float(np.mean((yn[idx["train"]].mean() - yn[ix]) ** 2))
            rows.append(row)
    res = pd.DataFrame(rows)

    ci = {}
    ev = meta.event.values
    for k in ("recalibrated", "mlp", "gru_price", "gru_full"):
        for h in [None] + sorted(meta.horizon_h.unique()):
            ix = idx["test"] if h is None else idx["test"][meta.horizon_h.values[idx["test"]] == h]
            d = (preds[k][ix] - yn[ix]) ** 2 - (Pn[ix] - yn[ix]) ** 2
            lo, hi = boot_ci(d, ev[ix])
            ci[f"{k}|{'all' if h is None else int(h)}"] = {"mean": float(d.mean()), "lo": lo, "hi": hi}

    cols = ["split", "horizon_h", "n", "climatology", "market", "recalibrated", "mlp", "gru_price", "gru_full"]
    print("\nBrier score (lower is better)")
    print(res[cols].round(5).to_string(index=False))
    print("\nTest: Brier(model) - Brier(market), 95% CI over city-days (negative = beats market)")
    for k, v in ci.items():
        print(f"  {k:22} {v['mean']:+.5f}  [{v['lo']:+.5f}, {v['hi']:+.5f}]")

    res.to_csv(os.path.join(OUT, "brier_by_horizon.csv"), index=False)
    json.dump({"ci_vs_market_test": ci, "runs": info}, open(os.path.join(OUT, "experiment.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "preds.npz"), y=yn, **preds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    main(a.seeds, a.epochs, a.lr, a.batch)
