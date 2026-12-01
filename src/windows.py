"""
Turn the trade tape into supervised examples.

One example = (market, horizon h). We stand at time t = close_time - h and look
only at trades printed strictly before t (no lookahead). The label is whether
the market settled YES.

  input  : the last N trades before t, each as
           [yes_price, log1p(size), taker_side(+1 yes / -1 no),
            log1p(seconds since previous trade), hours until close / 48]
  extra  : the last traded price at t (this IS the market's forecast)
  label  : 1 if settled YES else 0

Split is by close date (time-ordered), so every bracket of a given city-day
lands in the same split and the test set is strictly in the future.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "kalshi_weather_v1")

HORIZONS_H = [6, 12, 18, 24, 30, 36]   # hours before close (close = local midnight)
N_TRADES = 64
N_FEAT = 5
SPLITS = {  # by market close date
    "train": ("2025-06-01", "2026-03-31"),
    "val":   ("2026-04-01", "2026-06-30"),
    "test":  ("2026-07-01", "2026-11-20"),
}


def build(n_trades=N_TRADES, horizons=HORIZONS_H, max_markets=None):
    mk = pd.read_parquet(os.path.join(D, "markets.parquet"))
    tr = pd.read_parquet(os.path.join(D, "trades.parquet"))
    if max_markets:
        mk = mk.sample(max_markets, random_state=0)
        tr = tr[tr.ticker.isin(mk.ticker)]
    tr = tr.sort_values(["ticker", "ts"])
    groups = {k: g for k, g in tr.groupby("ticker", sort=False)}

    X, P, y, meta = [], [], [], []
    for m in mk.itertuples():
        g = groups.get(m.ticker)
        if g is None or len(g) == 0:
            continue
        ts = g.ts.values.astype("datetime64[s]").astype(np.int64)
        price = g.yes_price.values
        size = np.log1p(g["count"].values)
        side = np.where(g.taker_side.values == "yes", 1.0, -1.0)
        gap = np.log1p(np.diff(ts, prepend=ts[0]).astype(float))
        close = int(m.close_time.timestamp())
        for h in horizons:
            t = close - h * 3600
            k = np.searchsorted(ts, t, side="left")   # trades strictly before t
            if k == 0:
                continue                              # nothing traded yet
            lo = max(0, k - n_trades)
            seq = np.stack([price[lo:k], size[lo:k], side[lo:k], gap[lo:k],
                            (close - ts[lo:k]) / 3600 / 48], axis=1)
            pad = np.zeros((n_trades, N_FEAT), dtype=np.float32)
            pad[-len(seq):] = seq                     # left-pad with zeros
            X.append(pad)
            P.append(price[k - 1])
            y.append(1.0 if m.result == "yes" else 0.0)
            meta.append((m.ticker, m.series, m.event_ticker, h, m.close_time))

    meta = pd.DataFrame(meta, columns=["ticker", "series", "event", "horizon_h", "close_time"])
    d = meta.close_time.dt.strftime("%Y-%m-%d")
    meta["split"] = None
    for name, (a, b) in SPLITS.items():
        meta.loc[(d >= a) & (d <= b), "split"] = name
    return (np.asarray(X, dtype=np.float32), np.asarray(P, dtype=np.float32),
            np.asarray(y, dtype=np.float32), meta)


if __name__ == "__main__":
    X, P, y, meta = build()
    print("X", X.shape, "P", P.shape, "y", y.shape)
    print(meta.groupby(["split", "horizon_h"]).size().unstack())
    np.savez_compressed(os.path.join(D, "windows.npz"), X=X, P=P, y=y)
    meta.to_parquet(os.path.join(D, "windows_meta.parquet"), index=False)
