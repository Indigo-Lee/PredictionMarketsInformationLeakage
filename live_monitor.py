"""
Real-time z-score monitor for Kalshi markets approaching close.

Pulls 1-minute candlestick history for soon-to-close markets and flags
any whose current price sits significantly above or below its recent baseline.
"""

import math
import time
from datetime import datetime, timedelta, timezone

import matplotlib.pyplot as plt
import pandas as pd
import requests

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"


def markets_closing_soon(window_minutes: int = 180) -> pd.DataFrame:
    """Return all open Kalshi markets closing within the next window_minutes."""
    now = datetime.now(timezone.utc)
    params = {
        "status": "open",
        "min_close_ts": int(now.timestamp()),
        "max_close_ts": int((now + timedelta(minutes=window_minutes)).timestamp()),
    }
    r = requests.get(f"{BASE_URL}/markets", params=params, timeout=30)
    r.raise_for_status()

    rows = []
    for m in r.json().get("markets", []):
        close_raw = m.get("close_time") or m.get("latest_expiration_time")
        if not close_raw:
            continue
        close_dt = datetime.fromisoformat(close_raw.replace("Z", "+00:00"))
        rows.append({
            "series_ticker": m.get("series_ticker"),
            "event_ticker":  m.get("event_ticker"),
            "market_ticker": m["ticker"],
            "close_time":    close_dt,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["mins_to_close"] = (df["close_time"] - now).dt.total_seconds() / 60
    return df.sort_values("mins_to_close").reset_index(drop=True)


def get_candle_history(event_ticker: str, market_ticker: str,
                       hours: int = 8, period_minutes: int = 1) -> pd.DataFrame:
    series_ticker = event_ticker.split("-")[0]
    now = datetime.now(timezone.utc)
    params = {
        "start_ts":       int((now - timedelta(hours=hours)).timestamp()),
        "end_ts":         int(now.timestamp()),
        "period_interval": period_minutes,
    }
    url = f"{BASE_URL}/series/{series_ticker}/markets/{market_ticker}/candlesticks"
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"  Error fetching {market_ticker}: {e}")
        return pd.DataFrame()

    rows = []
    for c in r.json().get("candlesticks", []):
        close_cents = (c.get("price") or {}).get("close")
        if close_cents is None:
            continue
        rows.append({
            "timestamp": datetime.fromtimestamp(c["end_period_ts"], tz=timezone.utc),
            "close":     close_cents / 100.0,
            "volume":    c.get("volume", 0),
        })
    return pd.DataFrame(rows)


def compute_z_scores(df_soon: pd.DataFrame, hours: int = 8, period_minutes: int = 1,
                     n_markets: int = 10, min_candles: int = 5,
                     pause_sec: float = 0.3) -> tuple[pd.DataFrame, dict]:
    """
    For the n_markets soonest-closing markets with sufficient history,
    compute z-score of the current price vs. its recent baseline.
    """
    results = []
    history = {}
    used = 0

    for _, row in df_soon.iterrows():
        if used >= n_markets:
            break

        event_ticker  = row["event_ticker"]
        market_ticker = row["market_ticker"]

        # skip notoriously thin series
        if isinstance(event_ticker, str) and event_ticker.startswith("KXUSDJPY"):
            continue

        df_hist = get_candle_history(event_ticker, market_ticker, hours, period_minutes)
        time.sleep(pause_sec)

        if df_hist.empty or len(df_hist) < min_candles:
            continue

        mu    = df_hist["close"].mean()
        sigma = df_hist["close"].std()
        last  = df_hist["close"].iloc[-1]

        if sigma == 0 or math.isnan(sigma):
            continue

        results.append({
            "event_ticker":  event_ticker,
            "market_ticker": market_ticker,
            "mins_to_close": row["mins_to_close"],
            "last_price":    last,
            "mean_price":    mu,
            "std_price":     sigma,
            "z_score":       (last - mu) / sigma,
        })
        history[market_ticker] = df_hist
        used += 1
        print(f"  {market_ticker}: z = {(last - mu) / sigma:.2f}  ({row['mins_to_close']:.0f} min to close)")

    if not results:
        return pd.DataFrame(), history

    df_z = pd.DataFrame(results).sort_values("z_score", key=lambda s: s.abs(), ascending=False)
    return df_z, history


def plot_z_scores(df_z: pd.DataFrame, top_n: int = 10):
    top = df_z.head(top_n)
    plt.figure(figsize=(10, 6))
    plt.barh(top["market_ticker"], top["z_score"])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Z-score  (current price vs. last 8h baseline)")
    plt.ylabel("Market ticker")
    plt.title("Soonest-closing markets — most unusual recent prices")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()


def plot_price_paths(df_z: pd.DataFrame, history: dict, df_soon: pd.DataFrame, top_n: int = 3):
    top_markets = df_z["market_ticker"].head(top_n).tolist()
    plt.figure(figsize=(10, 6))

    for mkt in top_markets:
        df_hist = history[mkt].copy()
        close_time = df_soon.loc[df_soon["market_ticker"] == mkt, "close_time"].iloc[0]
        df_hist["mins_to_close"] = (close_time - df_hist["timestamp"]).dt.total_seconds() / 60
        df_hist = df_hist[df_hist["mins_to_close"] > 0]
        plt.plot(df_hist["mins_to_close"], df_hist["close"], label=mkt)

    plt.gca().invert_xaxis()
    plt.xlabel("Minutes until market close")
    plt.ylabel("YES price ($)")
    plt.title("Price paths as markets approach close")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("Fetching soon-to-close markets...")
    df_soon = markets_closing_soon(window_minutes=180)

    if df_soon.empty:
        print("No markets closing in the next 3 hours.")
    else:
        print(f"Found {len(df_soon)} markets. Computing z-scores...\n")
        df_z, history = compute_z_scores(df_soon, hours=8, period_minutes=1,
                                         n_markets=10, min_candles=5)

        if df_z.empty:
            print("No markets had sufficient candle history.")
        else:
            print("\nTop anomalies:")
            print(df_z[["market_ticker", "mins_to_close", "last_price", "z_score"]].to_string(index=False))
            plot_z_scores(df_z)
            plot_price_paths(df_z, history, df_soon)
