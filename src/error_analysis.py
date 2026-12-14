"""
Extra analysis for the report, all from saved results (no retraining).

  1. learning curves: val Brier per epoch for every seed (from experiment.json)
  2. calibration of the market price on test (is the price already a probability?)
  3. GRU minus market by city on test
  4. does the GRU's tiny edge survive Kalshi's trading fee?

  python src/error_analysis.py
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
F = os.path.join(ROOT, "figures")
D = os.path.join(ROOT, "data", "kalshi_weather_v1")
os.makedirs(F, exist_ok=True)

CITY = {"KXHIGHNY": "NYC", "KXHIGHCHI": "Chicago", "KXHIGHMIA": "Miami", "KXHIGHAUS": "Austin",
        "KXHIGHLAX": "LA", "KXHIGHDEN": "Denver", "KXHIGHPHIL": "Philadelphia"}

z = np.load(os.path.join(R, "preds.npz"))
meta = pd.read_parquet(os.path.join(D, "windows_meta.parquet"))
df = pd.DataFrame({k: z[k] for k in z.files})
df["series"] = meta["series"].values
df["event"] = meta["event"].values
df["h"] = meta["horizon_h"].values
df["split"] = meta["split"].values
test = df[df.split == "test"].copy()


def boot_ci(values, groups, n=2000, seed=0):
    """95% CI of the mean, resampling whole city-days like experiment.py does."""
    g = pd.Series(values).groupby(np.asarray(groups))
    sums, counts = g.sum().values, g.count().values
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        ix = rng.integers(0, len(sums), len(sums))
        means.append(sums[ix].sum() / counts[ix].sum())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


out = {}

# 1. learning curves
runs = json.load(open(os.path.join(R, "experiment.json")))["runs"]
val_market = pd.read_csv(os.path.join(R, "brier_by_horizon.csv")).query("split == 'val' and horizon_h == 'all'").market.iloc[0]
fig, ax = plt.subplots(figsize=(6, 3.6), dpi=200)
colors = {"mlp": "#8E8E93", "gru_price": "#0071E3", "gru_full": "#FF9500"}
labels = {"mlp": "MLP on summaries", "gru_price": "GRU, price only", "gru_full": "GRU, full tape"}
for name, rs in runs.items():
    for i, r in enumerate(rs):
        ax.plot(range(1, len(r["val_curve"]) + 1), r["val_curve"], color=colors[name], lw=1.6, alpha=0.8,
                label=labels[name] if i == 0 else None)
ax.axhline(val_market, color="black", lw=1, ls="--", label="market price")
ax.set_xlabel("epoch")
ax.set_ylabel("validation Brier")
ax.set_title("Validation Brier per epoch (3 seeds each)", fontsize=11)
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(F, "learning_curves.png"), facecolor="white")

# 2. calibration of the market price on test
bins = np.linspace(0, 1, 11)
test["bin"] = np.clip(np.digitize(test.market, bins) - 1, 0, 9)
cal = test.groupby("bin").agg(price=("market", "mean"), rate=("y", "mean"), n=("y", "size")).reset_index()
cal.to_csv(os.path.join(R, "calibration_market_test.csv"), index=False)
fig, ax = plt.subplots(figsize=(4.4, 4.2), dpi=200)
ax.plot([0, 1], [0, 1], color="black", lw=1, ls="--", label="perfect")
ax.plot(cal.price, cal.rate, "o-", color="#0071E3", label="market price")
for _, r in cal.iterrows():
    ax.annotate(f"{int(r.n):,}", (r.price, r.rate), textcoords="offset points", xytext=(4, -10), fontsize=7)
ax.set_xlabel("market price (implied probability)")
ax.set_ylabel("share that settled YES")
ax.set_title("Market price calibration, test set", fontsize=11)
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(F, "calibration.png"), facecolor="white")

# 3. by city
rows = []
for s, g in test.groupby("series"):
    d = (g.gru_price - g.y) ** 2 - (g.market - g.y) ** 2
    lo, hi = boot_ci(d.values, g.event.values)
    rows.append({"city": CITY.get(s, s), "n": len(g), "market_brier": ((g.market - g.y) ** 2).mean(),
                 "gru_price_minus_market": d.mean(), "lo": lo, "hi": hi})
by_city = pd.DataFrame(rows).sort_values("gru_price_minus_market")
by_city.to_csv(os.path.join(R, "by_city_test.csv"), index=False)

# 4. trading check: bet only when the GRU disagrees with the price by more than the fee
# Kalshi taker fee per contract is roundup(0.07 * p * (1 - p)) to the next cent.
# This is optimistic: we pretend we can trade at the last traded price, with no spread.
def fee(p):
    return math.ceil(round(100 * 0.07 * p * (1 - p), 6)) / 100

for model in ["gru_price", "gru_full"]:
    p, q, y = test.market.values, test[model].values, test.y.values
    f = np.array([fee(x) for x in p])
    buy_yes = q > p + f
    buy_no = q < p - f
    pnl = np.where(buy_yes, y - p - f, np.where(buy_no, p - y - f, np.nan))
    traded = ~np.isnan(pnl)
    lo, hi = boot_ci(pnl[traded], test.event.values[traded]) if traded.sum() else (None, None)
    out[f"trading_{model}"] = {
        "n_test_examples": int(len(p)),
        "n_bets": int(traded.sum()),
        "pct_bets": float(100 * traded.mean()),
        "mean_profit_per_contract": float(np.nanmean(pnl)) if traded.sum() else None,
        "ci95": [lo, hi],
        "mean_abs_model_minus_price": float(np.mean(np.abs(q - p))),
        "median_fee": float(np.median(f)),
    }

json.dump(out, open(os.path.join(R, "error_analysis.json"), "w"), indent=1)
print(cal.round(3).to_string(index=False))
print(by_city.round(5).to_string(index=False))
print(json.dumps(out, indent=1))
