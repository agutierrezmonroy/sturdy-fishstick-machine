# Proposal: Can the Trade Tape Beat the Price?

## 1. Team and idea

**Team:** Nazar Geldymuradov, Alexis Gutierrez Monroy, Andrew Cabello. **Submitting:** Nazar Geldymuradov.

**Background.** Over the summer Nazar ran a bot that watched Kalshi, a regulated US prediction market, for unusual trading and paper-traded a fake $1,000 account (no real money). After about 370 bets it won 45.6% of the time, while its entry prices implied 47.7%, and the account fell to $385. "Can we make money?" turned out to be a messy question, so this project asks a narrower one that we can test with a controlled experiment.

**Problem.** A Kalshi contract pays $1 if an event happens, so its price is the crowd's probability. Do the *recent trades* say anything about the outcome that the *current price* doesn't? We use one family of markets: daily high temperature in seven US cities ("Will NYC's high be 79–80° today?"). They settle on the official NWS report, and every contract is built the same way.

- **Input:** the last 64 trades in one market before time *t*. Each trade has 5 features: YES price, log size, taker side (±1), log seconds since the previous trade, and hours to close.
- **Output:** the probability that the market settles YES.

Markets are supposed to be efficient, so the baseline is strong, and that's what makes this interesting. If a network can't beat the price, that's still a real result, as long as it's measured carefully.

**Baseline goal.** Use the market's last price as the forecast and score it with **Brier score** (mean squared error between the probability and the 0/1 outcome; lower is better) on a test set that is later in time than the training set. Next to it we report two more: a logistic recalibration of the price, which corrects the favorite-longshot bias (the bot's bets under 20¢ won 1 of 23 when the prices implied ~16%), and always predicting the training YES rate.

**Stretch question.** Does a GRU over the last 64 trades beat the price, and how does that depend on the horizon (36, 30, 24, 18, 12, and 6 hours before close)? These markets close at about local midnight, so the horizon measures how much of the day's weather has already happened. *Hypothesis:* the GRU ties the price at 30–36 h, when everyone is trading on the same forecasts. If it helps anywhere, it will be at 12–18 h, while the temperature is being observed. By 6 h the high is known, so 6 h is only a sanity check. One ablation asks the bot's original question directly: does adding size and taker side beat a GRU that sees only the price path?

## 2. Dataset

**Source:** Kalshi public market-data API, <https://docs.kalshi.com> (free, no account needed). `src/download_data.py` pulls it **once** and freezes it into two Parquet files (markets, trades), so no experiment touches the live API. We'll share the frozen copy with the class in a Google Drive folder, and the script rebuilds it for anyone.

**Size:** seven cities (NYC, Chicago, Miami, Austin, LA, Denver, Philadelphia), with markets closing between Jun 1, 2025 and Nov 20, 2026: **22,594 settled markets** in total. The download is rate-limited and finishes tonight. It runs in random order, so the snapshot below (**3,179 markets, 1,935 city-days, 2.48 M trades, 18,426 examples**) already covers every month. Only ~17% resolve YES, because one bracket per city-day wins.

**One example** = (market, horizon). The input is the last 64 trades (time, price, size, side) printed **strictly before** the forecast time, left-padded with zeros. The label is the settled result. The bot's old backtest had a lookahead bug, and this design rules it out.

**Split:** by close date. Train is Jun 2025 – Mar 2026, validation is Apr – Jun 2026, and test is Jul – Nov 2026. All brackets of a city-day stay in one split. We use the test set once, at the end, and bootstrap confidence intervals over city-days.

```
$ python src/load_check.py
markets: 3,179   trades: 2,484,486
cities: 7   city-days (events): 1,935
close dates: 2025-06-01 -> 2026-11-20
resolved YES: 16.7%
trades per market: median 424

one market: KXHIGHNY-26SEP12-B79.5  (between 79-80F, result=no)
                 ts  yes_price  count taker_side
2026-09-11 14:01:17       0.25    2.0         no
2026-09-11 14:04:32       0.25    1.0        yes
2026-09-11 14:04:32       0.24   25.0        yes

$ python src/baseline.py        # Brier score, validation split (lower is better)
 horizon_h   n  climatology  market  recalibrated
         6 458       0.1514  0.0031        0.0039
        12 458       0.1514  0.0770        0.0765
        18 458       0.1514  0.0983        0.0973
        24 458       0.1514  0.1098        0.1097
        30 458       0.1514  0.1112        0.1114
        36 457       0.1517  0.1187        0.1194
```

The price is already good, and it gets worse as the horizon grows (0.003 at 6 h, 0.119 at 36 h). Recalibration barely changes it. That's the bar the GRU has to clear.

**Ethics and licensing:** public market data. Trades are anonymous (no account IDs), so there's no personal information. We use it for coursework only. Nothing in this project places orders.

## 3. Techniques

We compare five models: (1) climatology, (2) the **market price (baseline)**, (3) recalibrated price, (4) an MLP on hand-built window summaries (price change, net taker flow, volume, trade rate), and (5) **a 1-layer GRU** over the 64 trades. The GRU predicts a *correction*, `logit P = logit(price) + f(trades)`, and its last layer starts at zero. So an untrained GRU reproduces the baseline exactly, and any gain is information the price didn't already have. We train with binary cross-entropy and Adam, early-stop on validation Brier, and run a small grid (hidden 32/64 × dropout 0/0.2 × 3 seeds), plus the price-only ablation and, if there's time, a 1D CNN.

**Pretrained models:** there's no natural one for trade data, and we'd rather say so than force one in. The closest candidates are time-series foundation models like Chronos (Amazon, on Hugging Face), but they forecast continuous values, while our task is a yes/no outcome from irregular trades on a 1¢ grid. Our models train from scratch in seconds. A zero-shot Chronos run on the price path is an optional side comparison.

**From class:** RNNs/GRUs and the Jena climate forecasting workflow (naive baseline first, time-ordered splits, no peeking ahead). Also binary cross-entropy, early stopping, dropout, ablations, and calibration plots.

## 4. Compute

Training runs on Nazar's MacBook (Apple M5 Pro, PyTorch on the MPS GPU). Alexis and Andrew can run the same code on free Colab or a laptop CPU, because the model is tiny.

**Measured:** the GRU has 15,777 parameters. One epoch over 7,694 training examples (snapshot) took **1.0 s**, and building those examples from the raw trades took 1.6 s. The full dataset is about 7× larger, so about 7 s per epoch and 2–3 minutes for a 20-epoch run. One model covers all horizons (hours to close is an input), so the whole grid fits well under an hour. The slow part is the one-time download (~2.5 h, because of rate limits), and it's running now.

```
$ python src/train_gru.py --epochs 1
device=mps  params=15,777  train=7,694  val=2,747
epoch 0  val Brier 0.0863  (= market baseline)
epoch 1  train loss 0.1790  val Brier 0.0868  epoch time 1.0s
```

**If it's too slow:** shrink the window to 32 trades, use three horizons (36, 24, 12 h), skip the CNN, and use one seed for the grid.
