"""Proposal evidence: the frozen dataset is on disk and loads."""
import os
import pandas as pd

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "data", "kalshi_weather_v1")

markets = pd.read_parquet(os.path.join(D, "markets.parquet"))
trades = pd.read_parquet(os.path.join(D, "trades.parquet"))

print(f"markets: {len(markets):,}   trades: {len(trades):,}")
print(f"cities: {markets.series.nunique()}   city-days (events): {markets.event_ticker.nunique():,}")
print(f"close dates: {markets.close_time.min():%Y-%m-%d} -> {markets.close_time.max():%Y-%m-%d}")
print(f"resolved YES: {(markets.result == 'yes').mean():.1%}")
print(f"trades per market: median {trades.groupby('ticker').size().median():.0f}")
m = markets.iloc[0]
rng = "-".join(f"{v:g}" for v in (m.floor_strike, m.cap_strike) if pd.notna(v))
print(f"\none market: {m.ticker}  ({m.strike_type} {rng}F, result={m.result})")
print(trades[trades.ticker == m.ticker].head(3)[["ts", "yes_price", "count", "taker_side"]]
      .assign(ts=lambda d: d.ts.dt.strftime("%Y-%m-%d %H:%M:%S")).to_string(index=False))
