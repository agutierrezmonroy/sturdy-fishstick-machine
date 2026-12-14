# Can the trade tape beat the price?

CST 463 final project. Nazar Geldymuradov, Alexis Gutierrez Monroy, Andrew Cabello.

On Kalshi a contract pays $1 if the event happens, so the price is basically the
crowd's probability. We wanted to know if the recent trades (size, which side is
buying, how fast) tell you anything the price doesn't already. We used the daily
high temperature markets for 7 cities (NYC, Chicago, Miami, Austin, LA, Denver,
Philadelphia), June 2025 to November 2026.

- Baseline: the last traded price, scored with Brier score
- Models: recalibrated price, MLP on window summaries, GRU on prices only, GRU on the full trade tape
- Horizons: 6, 12, 18, 24, 30, 36 hours before the market closes
- Split by close date: train Jun 2025 - Mar 2026, val Apr - Jun 2026, test Jul - Nov 2026

Short answer: no. Best test Brier was 0.0761 vs 0.0763 for the market price and the
confidence interval includes 0. Full numbers are in `results/`.

## Data

Everything comes from Kalshi's public market data API (no account needed). We pulled it
once and saved it as parquet files so the experiments don't depend on the live API:

- `data/kalshi_weather_v1/markets.parquet` - 22,594 settled markets
- `data/kalshi_weather_v1/trades.parquet` - 16.8M trades

The data folder is too big for GitHub (about 700 MB), so it's not in the repo. Ask us
for the Google Drive link or rebuild it with the download script (takes a couple hours
because of rate limits).

## Running it

```
pip install -r requirements.txt

# only if you don't have the data folder
python src/download_data.py --phase markets
python src/download_data.py --phase trades --workers 8
python src/download_data.py --export

python src/load_check.py      # sanity check, prints counts and one market
python src/windows.py         # builds (market, horizon) examples -> windows.npz
python src/baseline.py        # baselines on val
python src/experiment.py      # all models, val + test, writes results/
python src/make_charts.py     # charts in results/
python src/grid.py            # hidden size x dropout grid, picked on val
python src/trade_frequency.py # how much time the 64-trade windows cover
python src/error_analysis.py  # learning curves, calibration, by-city errors, trading-fee check
```

Training runs on a MacBook GPU (MPS) at about 4-5 s per epoch for the GRU. It also
works on CPU or CUDA, just slower.

## Files

```
src/download_data.py   download + export the dataset
src/load_check.py      quick check that the data loads
src/windows.py         turns trades into examples (last 64 trades before time t)
src/baseline.py        climatology, market price, recalibrated price
src/train_gru.py       single GRU run, used for the timing in the proposal
src/experiment.py      main experiment
src/make_charts.py     charts for the presentation/report
src/grid.py            hidden 32/64 x dropout 0/0.2 grid for both GRUs
src/trade_frequency.py how many hours the last 64 trades span
src/error_analysis.py  figures for the report + fee check (from saved results, no retraining)
results/               all numbers quoted in the report
figures/               figures used in report.md
proposal.md            project proposal
report.md / report.pdf final report (make compile-report)
```

The `data/` folder and the old summer trading bot (`legacy_bot/`) are not included in the
submitted zip. The bot is only mentioned as motivation in the report.
