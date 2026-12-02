"""
Small grid from the proposal: hidden 32/64 x dropout 0/0.2, 3 seeds each,
for both GRU variants (price only and full tape).

The best setting is picked on val Brier only. Test is scored after that, once,
for the picked setting of each variant. Writes results/grid.csv and results/grid.json.

  python src/grid.py --seeds 3 --epochs 20
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from experiment import D, DEV, OUT, TapeGRU, boot_ci, logit, train


def main(seeds, epochs, lr, batch):
    w = np.load(os.path.join(D, "windows.npz"))
    meta = pd.read_parquet(os.path.join(D, "windows_meta.parquet"))
    Xn, Pn, yn = w["X"], w["P"], w["y"]
    idx = {s: np.where(meta.split.values == s)[0] for s in ("train", "val", "test")}
    print(f"device={DEV}  train={len(idx['train']):,}  val={len(idx['val']):,}", flush=True)

    PL = torch.tensor(logit(Pn), dtype=torch.float32)
    y = torch.tensor(yn)
    inputs = {"gru_price": torch.tensor(Xn[..., [0, 3, 4]]), "gru_full": torch.tensor(Xn)}
    allix = np.arange(len(yn))
    yv = yn[idx["val"]]
    market_val = float(np.mean((Pn[idx["val"]] - yv) ** 2))
    print(f"market val Brier {market_val:.5f}", flush=True)

    rows, curves, ens = [], {}, {}
    for name, hidden, drop in itertools.product(inputs, (32, 64), (0.0, 0.2)):
        n_feat = inputs[name].shape[2]
        params = sum(p.numel() for p in TapeGRU(n_feat, hidden, drop).parameters())
        ps, vals, eps, secs = [], [], [], []
        for s in range(seeds):
            predict, r = train(lambda: TapeGRU(n_feat, hidden, drop), inputs[name], PL, y, idx,
                               epochs, lr, batch, s)
            ps.append(predict(allix))
            vals.append(r["best_val"])
            eps.append(len(r["val_curve"]))
            secs.append(r["epoch_s"])
            curves[f"{name}|h{hidden}|d{drop}|s{s}"] = r["val_curve"]
        p = np.mean(ps, 0)
        key = (name, hidden, drop)
        ens[key] = p
        row = {"model": name, "hidden": hidden, "dropout": drop, "params": params,
               "val_mean": float(np.mean(vals)), "val_sd": float(np.std(vals)),
               "val_ensemble": float(np.mean((p[idx["val"]] - yv) ** 2)),
               "epochs_mean": float(np.mean(eps)), "s_per_epoch": float(np.mean(secs))}
        rows.append(row)
        print(f"{name:10} h={hidden:<3} drop={drop:<4} params={params:>6,}  "
              f"val {row['val_mean']:.5f} +/- {row['val_sd']:.5f}  ens {row['val_ensemble']:.5f}  "
              f"epochs {row['epochs_mean']:.1f}  {row['s_per_epoch']:.1f}s/epoch", flush=True)

    grid = pd.DataFrame(rows)
    grid["val_minus_market"] = grid.val_ensemble - market_val
    grid.to_csv(os.path.join(OUT, "grid.csv"), index=False)

    # pick on val, then look at test once
    picked = {}
    ev, yt = meta.event.values, yn[idx["test"]]
    for name in inputs:
        best = grid[grid.model == name].sort_values("val_ensemble").iloc[0]
        p = ens[(name, int(best.hidden), float(best.dropout))][idx["test"]]
        d = (p - yt) ** 2 - (Pn[idx["test"]] - yt) ** 2
        lo, hi = boot_ci(d, ev[idx["test"]])
        picked[name] = {"hidden": int(best.hidden), "dropout": float(best.dropout),
                        "val_ensemble": float(best.val_ensemble),
                        "test_brier": float(np.mean((p - yt) ** 2)),
                        "test_minus_market": float(d.mean()), "ci_lo": lo, "ci_hi": hi}
    picked["market_test_brier"] = float(np.mean((Pn[idx["test"]] - yt) ** 2))

    print("\nGrid (val only, ensemble of seeds)")
    print(grid.round(5).to_string(index=False))
    print("\nPicked on val, scored on test:")
    print(json.dumps(picked, indent=1))
    json.dump({"picked": picked, "curves": curves}, open(os.path.join(OUT, "grid.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    t0 = time.time()
    main(a.seeds, a.epochs, a.lr, a.batch)
    print(f"total {time.time() - t0:.0f}s")
