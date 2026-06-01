# Kalshi Pre-Release Information Leakage

Detecting abnormal price and volatility patterns in Kalshi prediction markets ahead of macroeconomic data releases.

## Overview

This project tests whether Kalshi prediction markets exhibit statistically unusual price movements in the minutes before major U.S. macroeconomic announcements. Using Kalshi's public REST API, I built a data pipeline that pulls 1-minute candlestick data across five macro series (~60 events, 2023–2025), identifies the winning contract for each release, and computes z-scores comparing last-hour and last-10-minute volatility to an 8-hour intraday baseline.

**Series covered:** CPI (YoY), Core PCE, Nonfarm Payrolls, Fed rate decisions, Unemployment (U3)

## Key Findings

| Series | Median \|z\| last hour | ~50% of events exceed \|z\| > 2 |
|---|---|---|
| Core PCE | High (5–8σ tail events) | Yes |
| Nonfarm Payrolls | Moderate–high | Yes |
| CPI (YoY) | Moderate, episodic | No (1/10 events) |
| Fed decisions | Low | No |
| Unemployment U3 | Very low | No |

- **Core PCE and Payrolls** dominate the high-volatility cluster across every z-score horizon — half of events show |z| > 2 in the last hour, with some exceeding 7–8 standard deviations
- **CPI** shows occasional large spikes (e.g., ~5σ) but the pattern is not persistent: a permutation test on October 2025 CPI returned p ≈ 0.87, consistent with noise
- **Fed and unemployment** markets are the calmest across all horizons, serving as a methodology sanity check
- A one-sided t-test across all windows finds a significant positive signed z-score drift (mean ≈ 0.72, p < 6×10⁻¹¹), suggesting systematic upward price pressure ahead of macro releases

## Methods

| Step | Description |
|---|---|
| Data collection | Kalshi Trade API v2 — 1-min OHLCV candles per event (`/candlesticks` endpoint) |
| Baseline window | 8h–1h before release (7-hour intraday baseline) |
| Signal windows | Last 60 minutes and last 10 minutes before release |
| Z-score | Mean absolute return in signal window standardized against baseline |
| Statistical tests | Permutation test, binomial test, k-means clustering (k=3), PCA on volatility term structure |
| Winner-contract logic | For Fed/unemployment: selects the contract that resolved YES to focus on the most informative market |

## Repo Structure

```
pipeline.py                       data collection: Kalshi API → CSV (all 5 series)
live_monitor.py                   real-time z-score monitor for soon-to-close markets
analysis.qmd                      statistical analysis in R (PCA, k-means, permutation tests, plots)
data/
  kalshi_events_summary.csv       processed dataset (~60 macro events)
assets/
  equations.png                   z-score formula reference
  inflation_oct2025.png           October 2025 CPI price chart
```

## Running

```bash
# Collect data for all 5 macro series (~60 events, writes to data/)
python pipeline.py

# Real-time monitor: flags soon-to-close markets with unusual z-scores
python live_monitor.py
```

Render `analysis.qmd` with [Quarto](https://quarto.org/) to reproduce all figures and statistical tests.

## Stack

**Python:** `requests`, `pandas`, `numpy` — API pipeline and live monitor  
**R:** `ggplot2`, `dplyr`, `tidyr`, `stats`, `httr` — statistical analysis and visualization  
**API:** [Kalshi Trade API v2](https://trading-api.readme.io/reference/getmarketseries)
