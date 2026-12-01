"""
Download a frozen snapshot of settled Kalshi daily-temperature markets and
every trade printed in them, from Kalshi's public market-data API (no account
or API key needed, free, read-only).

Two phases, both resumable (state lives in data/raw.sqlite):

  1. markets : list every settled market in the chosen series and date range
  2. trades  : pull the full trade tape for each of those markets

Then `--export` writes the frozen files the project actually uses:

  data/kalshi_weather_v1/markets.parquet
  data/kalshi_weather_v1/trades.parquet

Usage:
  python src/download_data.py --phase markets
  python src/download_data.py --phase trades --workers 4
  python src/download_data.py --export
"""
import argparse
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests

BASE = "https://api.elections.kalshi.com/trade-api/v2"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "data", "raw.sqlite")
OUT = os.path.join(ROOT, "data", "kalshi_weather_v1")

# Daily high-temperature markets for seven US cities. Same contract design in
# every city: each day has ~6 strike/bracket markets that settle on the NWS
# climate report, so the family is large but homogeneous.
SERIES = ["KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS",
          "KXHIGHLAX", "KXHIGHDEN", "KXHIGHPHIL"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
  ticker TEXT PRIMARY KEY, event_ticker TEXT, series TEXT, title TEXT,
  strike_type TEXT, floor_strike REAL, cap_strike REAL,
  open_time TEXT, close_time TEXT, result TEXT, volume REAL
);
CREATE TABLE IF NOT EXISTS trades (
  trade_id TEXT PRIMARY KEY, ticker TEXT, ts TEXT, yes_price REAL,
  count REAL, taker_side TEXT
);
CREATE TABLE IF NOT EXISTS done (ticker TEXT PRIMARY KEY, n INTEGER);
"""

_lock = threading.Lock()
_last = [0.0]
MIN_GAP = 0.09  # global cap: ~11 requests/second across all threads


def get(path, params, tries=6):
    for i in range(tries):
        with _lock:  # simple global rate limiter
            wait = _last[0] + MIN_GAP - time.time()
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        try:
            r = requests.get(BASE + path, params=params, timeout=30)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** i)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(2 ** i)
    raise RuntimeError(f"gave up on {path} {params}")


def paged(path, params, key):
    cur = None
    while True:
        p = dict(params)
        if cur:
            p["cursor"] = cur
        d = get(path, p)
        yield from d.get(key, [])
        cur = d.get("cursor")
        if not cur:
            return


def fnum(x):
    try:
        return float(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def phase_markets(con, start, end):
    for s in SERIES:
        rows = []
        # Kalshi moves older settled markets to /historical; newer ones stay on
        # /markets. Query both and de-duplicate on ticker.
        sources = [("/historical/markets", {"series_ticker": s, "limit": 1000}),
                   ("/markets", {"series_ticker": s, "status": "settled", "limit": 1000})]
        for path, params in sources:
            for m in paged(path, params, "markets"):
                ct = m.get("close_time") or ""
                if m.get("result") not in ("yes", "no") or not (start <= ct[:10] <= end):
                    continue
                rows.append((m["ticker"], m.get("event_ticker"), s, m.get("title"),
                             m.get("strike_type"), fnum(m.get("floor_strike")),
                             fnum(m.get("cap_strike")), m.get("open_time"), ct,
                             m["result"], fnum(m.get("volume_fp") or m.get("volume"))))
        con.executemany("INSERT OR REPLACE INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
        con.commit()
        print(f"{s:12} {len(rows):6} settled markets")
    n = con.execute("SELECT COUNT(*) FROM markets").fetchone()[0]
    print(f"total markets: {n}")


def fetch_tape(ticker):
    out = []
    # The trade endpoint serves both live and archived trades; fall back to
    # the /historical route if the live one comes back empty.
    for path in ("/markets/trades", "/historical/trades"):
        for t in paged(path, {"ticker": ticker, "limit": 1000}, "trades"):
            out.append((t["trade_id"], ticker, t["created_time"],
                        fnum(t.get("yes_price_dollars")),
                        fnum(t.get("count_fp") or t.get("count")),
                        t.get("taker_side")))
        if out:
            break
    return ticker, out


def phase_trades(con, workers, limit):
    todo = [r[0] for r in con.execute(
        "SELECT ticker FROM markets WHERE ticker NOT IN (SELECT ticker FROM done) "
        "ORDER BY random()").fetchall()][:limit]
    print(f"{len(todo)} markets still need trades")
    t0, n_tr = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_tape, tk) for tk in todo]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                tk, rows = f.result()
            except Exception as e:
                print("  ERR", e)
                continue
            con.executemany("INSERT OR IGNORE INTO trades VALUES (?,?,?,?,?,?)", rows)
            con.execute("INSERT OR REPLACE INTO done VALUES (?,?)", (tk, len(rows)))
            n_tr += len(rows)
            if i % 100 == 0 or i == len(todo):
                con.commit()
                el = time.time() - t0
                print(f"  {i}/{len(todo)} markets  {n_tr:,} trades  {el/60:.1f} min")
    con.commit()


def export(con):
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    mk = pd.read_sql("SELECT m.* FROM markets m JOIN done d USING(ticker)", con)
    tr = pd.read_sql("SELECT * FROM trades", con)
    for c in ("open_time", "close_time"):
        mk[c] = pd.to_datetime(mk[c], utc=True, format="ISO8601")
    tr["ts"] = pd.to_datetime(tr["ts"], utc=True, format="ISO8601")
    tr = tr.sort_values(["ticker", "ts"]).reset_index(drop=True)
    mk.to_parquet(os.path.join(OUT, "markets.parquet"), index=False)
    tr.to_parquet(os.path.join(OUT, "trades.parquet"), index=False)
    print(f"exported {len(mk):,} markets and {len(tr):,} trades to {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["markets", "trades"])
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--start", default="2025-06-01")
    ap.add_argument("--end", default="2026-11-20")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=10**9)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    con = sqlite3.connect(DB, timeout=120)
    con.executescript(SCHEMA)
    if a.phase == "markets":
        phase_markets(con, a.start, a.end)
    elif a.phase == "trades":
        phase_trades(con, a.workers, a.limit)
    if a.export:
        export(con)
