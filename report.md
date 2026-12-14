# Final Project: Can the Trade Tape Beat the Price?

## Abstract

Kalshi sells contracts that pay $1 if an event happens, so the price works like the crowd's probability. We asked whether the most recent trades in a market (price, size, which side is buying, timing) say anything about the outcome that the current price does not. Using 22,594 daily high temperature markets from 7 US cities and 16.8M trades, split by date, we predicted whether each contract settles YES at 6 to 36 hours before close. Our baselines were a logistic recalibration of the price and an MLP on window summaries, and our stretch model was a GRU over the raw trades. On a later test period, no model beat the price by more than noise. The best Brier score was 0.0761 against 0.0763, with a 95% interval that includes zero. Trade size and side added nothing, and after trading fees the edge is not clearly above zero.

## Background and Motivation

Kalshi is a US prediction market. A contract on "NYC's high is 85°F or above tomorrow" trading at 30¢ pays $1 if it happens, so the market is saying about 30%. If the market is efficient, the price already reflects public information and nobody can predict outcomes better than it.

The question came from a paper trading bot one of us ran last summer that bet on unusual trading activity. It lost: about 370 bets won 45.6% of the time while their prices implied 47.7%. Instead of trying more trading rules, we wanted to test the idea behind the bot directly with a model. If you can see every trade, is there information in how people are trading that the price has not absorbed yet?

Two outside ideas matter here. The favorite-longshot bias is the finding that in betting markets, cheap long shots win less often than their prices say (Snowberg and Wolfers, 2010). If it exists here, a simple recalibration of the price fixes it. The Brier score (Brier, 1950) is the mean squared error between a predicted probability and the 0/1 outcome. Lower is better.

We picked daily high temperature markets because every contract has the same structure, there are thousands of them, and they settle on an official National Weather Service number. A null result is still useful here, because it shows the trade tape is not a shortcut to beating these markets.

## Problem Statement

We are not forecasting the temperature or the next price. For one contract at time *t* (6, 12, 18, 24, 30 or 36 hours before close), we predict whether it settles YES.

- **Input:** the last 64 trades before *t* (YES price, log size, taker side, log time since the previous trade, hours to close) plus the last traded price.
- **Output:** P(YES).
- **Metric:** test Brier score, with a 95% bootstrap CI over city-days.

The bar to clear is the last traded price. Baseline goal: train a logistic recalibration of the price and an MLP on window summaries, and see if either beats it. Stretch question: does a GRU over the raw trades beat the price, and do size and side help over a GRU that sees only prices and timing? Hypothesis: no gain at 30 to 36 h, maybe a small one at 12 to 18 h.

## Data

The data comes from Kalshi's public market data API (<https://docs.kalshi.com>). Trades are anonymous. We have 22,594 settled markets from June 2025 to November 2026 with 16.8M trades. About 17% settle YES, since only one bracket per city-day wins.

An example is a (market, horizon) pair: the last 64 trades strictly before *t*, left-padded with zeros, labeled with the settled result. There are 130,009 in total. We also measured how often trades happen. A 64-trade window covers a median of 4.5 hours (middle half 2 to 9 hours), and the last trade is a median of 17 minutes old at *t*. At 36 h most markets are new, and only 11% have 64 trades yet (`results/trade_frequency.csv`).

Because the download takes about 2.5 hours, we saved it once to Parquet and every experiment reads that frozen copy. We never shuffle across time. We split by close date: train June 2025 to March 2026 (71,406), validation April to June 2026 (22,917), and test July to November 2026 (35,686), keeping each city-day in one split. Scaling and recalibration are fit on train only, early stopping and the grid use validation only, and we scored test once at the end.

## System Design

Every model has the form `logit P = logit(price) + f(inputs)`, and the last layer of *f* starts at zero, so before training each model outputs exactly the market price. We did this because the price is already strong (test Brier 0.0763 against 0.139 for always guessing the base rate), and a model trained from scratch would spend its capacity relearning it. Any improvement has to come from information the price does not have.

1. **Recalibrated price (baseline):** logistic regression on logit(price), fit on train. This was the sensible first check, since a favorite-longshot bias would be fixed by this alone.
2. **MLP on summaries (baseline):** six hand-built window features (price change, net taker flow, log volume, trade rate, trade count, hours to close) and one hidden layer of 32.
3. **GRU, price only (ablation):** a one-layer GRU over price, time gap and hours to close.
4. **GRU, full tape (stretch):** the same GRU with size and taker side added.

We used a GRU because trades are an ordered sequence and it is the recurrent model from class that trains quickly on a laptop. Nothing is pretrained. There is no pretrained model for trade sequences, and time series models like Chronos forecast continuous values, not a yes/no outcome from irregular events. Our proposal mentioned the Jena climate example, which was confusing. We only borrowed its workflow (naive baseline first, time-ordered splits), and we never forecast weather.

## Evaluation

**Setup.** All neural models use Adam (learning rate 1e-3), batch size 256, binary cross-entropy, and up to 20 epochs with early stopping on validation Brier (patience 4). Each model is trained with seeds 0, 1 and 2 and the predictions are averaged. Everything ran on a MacBook (Apple M5 Pro, PyTorch on MPS). A GRU epoch takes about 4.4 s and an MLP epoch 0.2 s, and training took about 4.5 minutes (main experiment) and 18 minutes (grid) (`results/experiment.json`, `results/grid_log.txt`). The main run uses hidden size 64 with no dropout (15,393 parameters for the price-only GRU, 15,777 for the full one, 289 for the MLP). Figure 1 shows validation Brier per epoch: every model drops below the market in the first epoch or two and then mostly stays within about 0.0001 of its best, with a few one-epoch spikes to the market line, which is why early stopping ends at 6 to 13 epochs.

<p align="center"><img src="figures/learning_curves.png" alt="Learning curves" width="70%"><br><em>Figure 1. Validation Brier per epoch for each model and seed. The dashed line is the market price.</em></p>

**Main result** (test set, all horizons, `results/brier_by_horizon.csv`):

| Model | Test Brier | Minus market [95% CI] |
|---|---|---|
| Always guess train YES rate | 0.1391 | |
| Market price | 0.07629 | |
| Recalibrated price | 0.07622 | −0.00007 [−0.00039, +0.00026] |
| MLP on summaries | 0.07616 | −0.00014 [−0.00042, +0.00017] |
| GRU, price only | 0.07612 | −0.00017 [−0.00035, +0.00003] |
| GRU, full tape | 0.07617 | −0.00012 [−0.00034, +0.00012] |

Every interval includes zero. Adding size and side made the GRU slightly worse (0.07617 vs 0.07612), so the tape adds nothing beyond the price path.

**By horizon.** The price gets better as the close gets closer (Figure 2, left), from 0.103 at 36 h to 0.002 at 6 h. The GRU's difference from the market stays inside the noise at every horizon (Figure 2, right). Our hypothesis was wrong: 12 h is where the full-tape GRU does worst relative to the market, and the small gains are at 24 to 36 h.

<p align="center"><img src="figures/market_by_horizon.png" alt="Market Brier by horizon" width="48%"> <img src="figures/gru_vs_market.png" alt="GRU minus market" width="48%"><br><em>Figure 2. Left: market Brier by horizon. Right: GRU (full tape) minus market with 95% CI.</em></p>

**Grid.** On validation we tried hidden 32 or 64 and dropout 0 or 0.2 for both GRUs (`results/grid.csv`). All eight settings landed within 0.00002 of each other, about the seed-to-seed spread. We picked hidden 32 with dropout 0.2 on validation and scored test once, getting the same answer (price-only −0.00018, CI [−0.00039, +0.00006]).

**Error analysis.** The market price is already close to calibrated (Figure 3). The largest relative gap is at the cheap end: contracts priced around 2% won 1.1% of the time, a small favorite-longshot effect, which is all the recalibration can fix. By city, the price-only GRU minus market ranges from −0.00031 (LA) to +0.00010 (Miami), and no city's interval excludes zero (`results/by_city_test.csv`).

<p align="center"><img src="figures/calibration.png" alt="Calibration" width="45%"><br><em>Figure 3. Market price calibration on the test set, with the number of examples per bin.</em></p>

**Would it make money?** In the presentation we were asked if a 0.2% Brier gain gets lost in trading costs. We bet only when the price-only GRU disagreed with the price by more than Kalshi's fee (0.07·p·(1−p), rounded up to the next cent). That happened on 32% of test examples and earned +0.6¢ per contract, with a 95% CI of [−0.4¢, +1.5¢] (`results/error_analysis.json`). That is still optimistic, because it assumes trading at the last price with no spread. The edge is not real money.

## Future Directions & Challenges

The biggest surprise was how well calibrated the market already is. The summer bot's losses had made us expect a strong longshot bias, but recalibration barely moves the price.

Our main obstacles were data related. The download takes about 2.5 hours because of rate limits. We fetched markets in random order so an early partial copy covered every month. That shuffle was only the download order, never the train/test split, and we froze one snapshot. The bot's old backtest also had a lookahead bug, which is why every window here uses only trades strictly before *t*.

One limitation is that a fixed 64-trade window is a poor fit for long horizons: at 36 h the median window has only 17 trades. Days next to a split boundary also share weather, so the split is not perfectly independent.

In the presentation we were asked if our next step, adding NWS forecasts, avoids the question. It does change the question, so the next experiment that stays on ours is a time-based window (all trades in the last 6 hours) plus order book quotes, not just trades. That gives the model more of how people trade without giving it outside information.

## Conclusion

On 22,594 Kalshi temperature markets, neither simple baselines nor a GRU reading the full trade tape beat the price by more than noise, and trade size and side added nothing beyond the price path. After trading fees, the tiny edge we saw is not clearly above zero. For these markets the price already contains what the recent trades know, which also explains why the summer bot lost money.

## Sources and Attribution

- Kalshi public market data API, <https://docs.kalshi.com> (all data), and the Kalshi fee schedule (fee formula).
- PyTorch, scikit-learn, pandas, NumPy and matplotlib (libraries).
- Chollet, *Deep Learning with Python*, timeseries chapter (only the workflow idea of a naive baseline and time-ordered splits).
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1).
- Snowberg, E. and Wolfers, J. (2010). Explaining the favorite-longshot bias. *Journal of Political Economy*, 118(4).
- All code in `src/` was written for this project. Nothing was copied from other repositories.
