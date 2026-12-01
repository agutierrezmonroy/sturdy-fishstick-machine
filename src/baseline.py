"""
Baselines, scored by Brier score (mean squared error of the probability).

  climatology : always predict the training YES rate (the floor)
  market      : the last traded price IS the forecast (the bar to beat)
  recalibrated: logistic regression on logit(price), fit on train only
                (tests the favorite-longshot bias the paper account ran into)
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "kalshi_weather_v1")


def logit(p, eps=0.01):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def main(eval_split="val"):
    w = np.load(os.path.join(D, "windows.npz"))
    P, y = w["P"], w["y"]
    meta = pd.read_parquet(os.path.join(D, "windows_meta.parquet"))
    tr = (meta.split == "train").values
    ev = (meta.split == eval_split).values

    base_rate = y[tr].mean()
    rows = []
    for h in sorted(meta.horizon_h.unique()):
        trh = tr & (meta.horizon_h == h).values
        evh = ev & (meta.horizon_h == h).values
        lr = LogisticRegression().fit(logit(P[trh])[:, None], y[trh])
        p_cal = lr.predict_proba(logit(P[evh])[:, None])[:, 1]
        rows.append({"horizon_h": h, "n": int(evh.sum()),
                     "climatology": brier(np.full(evh.sum(), base_rate), y[evh]),
                     "market": brier(P[evh], y[evh]),
                     "recalibrated": brier(p_cal, y[evh])})
    print(f"Brier score on {eval_split} (lower is better)")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
