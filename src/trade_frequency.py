"""
How much time do the last 64 trades cover? (question from the proposal feedback)

For every example: how many real trades are in the window, how many hours the
window spans (first to last trade), and how old the last trade is at time t.
Writes results/trade_frequency.csv.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "kalshi_weather_v1")
OUT = os.path.join(ROOT, "results")

w = np.load(os.path.join(D, "windows.npz"))
meta = pd.read_parquet(os.path.join(D, "windows_meta.parquet"))
X = w["X"]
real = X[..., 2] != 0                      # taker side is +1/-1 on real trades, 0 on padding
n = real.sum(1)
hrs = X[..., 4] * 48                        # hours until close
first = hrs[np.arange(len(X)), X.shape[1] - n]
last = hrs[:, -1]

df = pd.DataFrame({"horizon_h": meta.horizon_h.values, "n": n,
                   "span_h": first - last,
                   "last_age_min": (last - meta.horizon_h.values) * 60})

def q(s, p):
    return s.quantile(p)

rows = []
for h, g in [("all", df)] + list(df.groupby("horizon_h")):
    rows.append({"horizon_h": h, "examples": len(g),
                 "full_64_pct": round(100 * (g.n == 64).mean(), 1),
                 "median_trades": int(g.n.median()),
                 "span_h_p25": round(q(g.span_h, .25), 2),
                 "span_h_median": round(g.span_h.median(), 2),
                 "span_h_p75": round(q(g.span_h, .75), 2),
                 "last_trade_age_min_median": round(g.last_age_min.median(), 1)})
res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv(os.path.join(OUT, "trade_frequency.csv"), index=False)
