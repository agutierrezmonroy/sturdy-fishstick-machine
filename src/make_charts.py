"""Charts for the final presentation, from results/ written by experiment.py."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
INK, GRAY, GRID, BLUE = "#1D1D1F", "#6E6E73", "#E5E5EA", "#0071E3"
plt.rcParams.update({"font.family": ["Inter", "Helvetica Neue", "Arial"], "font.size": 13,
                     "axes.edgecolor": GRID, "axes.labelcolor": GRAY, "xtick.color": GRAY,
                     "ytick.color": GRAY, "axes.spines.top": False, "axes.spines.right": False})

res = pd.read_csv(os.path.join(R, "brier_by_horizon.csv"))
ci = json.load(open(os.path.join(R, "experiment.json")))["ci_vs_market_test"]
t = res[(res.split == "test") & (res.horizon_h != "all")].copy()
t["h"] = t.horizon_h.astype(int)
t = t.sort_values("h")

# market price on its own, by horizon
fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=220)
ax.plot(t.h, t.market, color=BLUE, lw=2.5, marker="o", ms=8, mec="white", mew=2)
for h, v in zip(t.h, t.market):
    ax.annotate(f"{v:.3f}", (h, v), textcoords="offset points", xytext=(0, 10), ha="center",
                fontsize=11, color=INK)
ax.axhline(t.climatology.mean(), color=GRAY, lw=1, ls=(0, (4, 3)))
ax.text(36, t.climatology.mean() + 0.004, "always guess 17% YES", ha="left", fontsize=10, color=GRAY)
ax.set_xticks(t.h)
ax.set_xticklabels([f"{h}h" for h in t.h])
ax.set_xlabel("hours before the market closes")
ax.set_ylabel("Brier score (lower is better)")
ax.set_ylim(0, 0.16)
ax.invert_xaxis()  # count down to the close, left to right (presentation feedback)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(R, "chart_market_by_horizon.png"), transparent=False, facecolor="white")
fig.savefig(os.path.join(ROOT, "figures", "market_by_horizon.png"), facecolor="white")

# GRU minus market with 95% CI over city-days
fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=220)
hs = sorted(int(k.split("|")[1]) for k in ci if k.startswith("gru_full|") and not k.endswith("all"))
m = [ci[f"gru_full|{h}"]["mean"] * 1000 for h in hs]
lo = [ci[f"gru_full|{h}"]["lo"] * 1000 for h in hs]
hi = [ci[f"gru_full|{h}"]["hi"] * 1000 for h in hs]
ax.axhline(0, color=INK, lw=1)
ax.vlines(hs, lo, hi, color=BLUE, lw=2.5, alpha=0.35)
ax.plot(hs, m, "o", color=BLUE, ms=9, mec="white", mew=2)
ax.set_xticks(hs)
ax.set_xticklabels([f"{h}h" for h in hs])
ax.set_xlim(hs[0] - 3, hs[-1] + 3)
ax.set_xlabel("hours before the market closes")
ax.set_ylabel("GRU minus market (Brier x 1000)")
lim = max(abs(min(lo)), abs(max(hi))) * 1.25
ax.set_ylim(-lim, lim)
ax.invert_xaxis()
ax.text(hs[-1] + 2.6, -lim * 0.92, "0 = same as market, below 0 = GRU better", fontsize=10, color=GRAY)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(R, "chart_gru_vs_market.png"), facecolor="white")
fig.savefig(os.path.join(ROOT, "figures", "gru_vs_market.png"), facecolor="white")
print("charts written to", R)
