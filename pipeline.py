import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"


def get_market_close_et(market_ticker: str):
    url = f"{BASE_URL}/markets/{market_ticker}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    market = resp.json()["market"]
    close_utc = datetime.fromisoformat(market["close_time"].replace("Z", "+00:00"))
    return close_utc.astimezone(ZoneInfo("America/New_York"))


def fetch_event_candles(series_ticker, event_ticker, release_et,
                        hours_before=8, period_minutes=1, winner_market=None):
    release_utc = release_et.astimezone(ZoneInfo("UTC"))
    start_utc = release_utc - timedelta(hours=hours_before)

    url = f"{BASE_URL}/series/{series_ticker}/events/{event_ticker}/candlesticks"
    params = {
        "start_ts": int(start_utc.timestamp()),
        "end_ts": int(release_utc.timestamp()),
        "period_interval": period_minutes,
    }

    resp = requests.get(url, params=params, timeout=30)
    if resp.status_code == 404:
        print(f"Warning: 404 for {series_ticker}/{event_ticker} – skipping.")
        return pd.DataFrame()
    resp.raise_for_status()

    data = resp.json()
    market_tickers = data.get("market_tickers", [])
    market_candles = data.get("market_candlesticks", [])

    if not market_tickers or not market_candles:
        return pd.DataFrame()

    rows = []
    for mkt, candles in zip(market_tickers, market_candles):
        if winner_market is not None and mkt != winner_market:
            continue
        for c in candles:
            ts = datetime.fromtimestamp(c["end_period_ts"], tz=ZoneInfo("UTC"))
            price = c.get("price", {})
            rows.append({
                "event": event_ticker,
                "market": mkt,
                "end_period_ts": c["end_period_ts"],
                "end_period_utc": ts,
                "minutes_to_release": (release_utc - ts).total_seconds() / 60,
                "price_open": price.get("open"),
                "price_high": price.get("high"),
                "price_low": price.get("low"),
                "price_close": price.get("close"),
                "volume": c.get("volume"),
                "open_interest": c.get("open_interest"),
            })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["market", "end_period_utc"]).reset_index(drop=True)


def analyze_event_window(df: pd.DataFrame, release_et: datetime) -> dict:
    extended_windows = {
        "3h":  (180, 0),
        "6h":  (360, 0),
        "12h": (720, 0),
        "24h": (1440, 0),
        "48h": (2880, 0),
        "72h": (4320, 0),
    }
    extended_stats = {}

    empty_result = {
        "top_market": "ALL_MARKETS",
        "n_markets": 0,
        "n_total": 0,
        "n_baseline": 0,
        "n_last_hour": 0,
        "n_last_10m": 0,
        "mean_abs_ret_baseline": np.nan,
        "mean_abs_ret_last_hour": np.nan,
        "mean_abs_ret_last_10m": np.nan,
        "z_last_hour": np.nan,
        "z_last_10m": np.nan,
        "mean_ret_last_hour": np.nan,
        "price_change_last_hour": np.nan,
        "slope_price_vs_time_last_hour": np.nan,
    }

    if df.empty or "market" not in df.columns:
        return empty_result

    mkt_df = (
        df.dropna(subset=["price_close"])
          .sort_values(["market", "end_period_utc"])
          .copy()
    )
    mkt_df["ret"] = mkt_df.groupby("market")["price_close"].diff()
    mkt_df = mkt_df.dropna(subset=["ret"])

    if mkt_df.empty:
        return {**empty_result, "n_markets": df["market"].nunique() if "market" in df.columns else 0}

    def window_slice(d, hi_min, lo_min):
        return d[(d["minutes_to_release"] <= hi_min) & (d["minutes_to_release"] > lo_min)]

    base_df = window_slice(mkt_df, 480, 60)
    if len(base_df) < 2:
        base_df = mkt_df[mkt_df["minutes_to_release"] > 0]
    if len(base_df) < 2:
        return {**empty_result, "n_markets": mkt_df["market"].nunique(),
                "n_total": len(mkt_df), "n_baseline": len(base_df), **extended_stats}

    last_hour_df = window_slice(mkt_df, 60, 0)
    last_10m_df  = window_slice(mkt_df, 10, 0)

    base_abs = base_df["ret"].abs()
    mu_base    = base_abs.mean()
    sigma_base = base_abs.std(ddof=1)

    def mean_and_z(window_df):
        if len(window_df) == 0:
            return np.nan, np.nan
        abs_ret  = window_df["ret"].abs()
        mean_abs = abs_ret.mean()
        if sigma_base == 0:
            return mean_abs, np.nan
        z = (mean_abs - mu_base) / (sigma_base / np.sqrt(len(abs_ret)))
        return mean_abs, z

    mean_last_hour, z_last_hour = mean_and_z(last_hour_df)
    mean_last_10m,  z_last_10m  = mean_and_z(last_10m_df)

    if len(last_hour_df) >= 3:
        mean_ret_last_hour = last_hour_df["ret"].mean()
        s = last_hour_df.sort_values(["market", "end_period_utc"])
        price_change_last_hour = (
            s.groupby("market")["price_close"].last().mean()
            - s.groupby("market")["price_close"].first().mean()
        )
        x = last_hour_df["minutes_to_release"].values
        y = last_hour_df["price_close"].values
        slope = np.polyfit(x, y, 1)[0] if len(np.unique(x)) >= 2 else np.nan
    else:
        mean_ret_last_hour = price_change_last_hour = slope = np.nan

    for label, (hi, lo) in extended_windows.items():
        wdf = window_slice(mkt_df, hi, lo)
        mean_abs, z = mean_and_z(wdf)
        extended_stats[f"mean_{label}"] = mean_abs
        extended_stats[f"z_{label}"]    = z
        extended_stats[f"n_{label}"]    = len(wdf)

    return {
        "top_market": "ALL_MARKETS",
        "n_markets": mkt_df["market"].nunique(),
        "n_total": len(mkt_df),
        "n_baseline": len(base_df),
        "n_last_hour": len(last_hour_df),
        "n_last_10m": len(last_10m_df),
        "mean_abs_ret_baseline": mu_base,
        "mean_abs_ret_last_hour": mean_last_hour,
        "mean_abs_ret_last_10m": mean_last_10m,
        "z_last_hour": z_last_hour,
        "z_last_10m": z_last_10m,
        "mean_ret_last_hour": mean_ret_last_hour,
        "price_change_last_hour": price_change_last_hour,
        "slope_price_vs_time_last_hour": slope,
        **extended_stats,
    }


def get_available_markets(series_ticker, event):
    df_tmp = fetch_event_candles(series_ticker, event["event_ticker"],
                                 event["release_et"], hours_before=1)
    if df_tmp.empty or "market" not in df_tmp.columns:
        return []
    return sorted(df_tmp["market"].unique())


def find_winner_market(series_ticker, event):
    outcome = event["actual_outcome"]
    markets = get_available_markets(series_ticker, event)
    if not markets:
        return None

    outcome_map = {
        "CUT25":    ["CUT25", "-25BP", "-25BPS", "C25"],
        "CUT50":    ["CUT50", "-50BP", "-50BPS", "C50", "C>25", "C26"],
        "NOCHANGE": ["UNCH", "NOCHANGE", "H0", "C0"],
        "HIKE25":   ["HIKE25", "+25BP", "+25BPS", "H25"],
    }
    for m in markets:
        if any(p.upper() in m.upper() for p in outcome_map[outcome]):
            return m
    print(f"Warning: could not match outcome {outcome} for {event['event_ticker']}.")
    return None


def find_winner_unemp_market(series_ticker, event):
    actual = event.get("actual_rate")
    if actual is None:
        return None
    markets = get_available_markets(series_ticker, event)
    if not markets:
        return None

    parsed = []
    for m in markets:
        if "-T" in m:
            try:
                parsed.append((m, float(m.split("-T")[-1])))
            except ValueError:
                pass

    eligible = [(m, thr) for m, thr in parsed if actual >= thr]
    if not eligible:
        return None
    winner_market, winner_thr = max(eligible, key=lambda x: x[1])
    print(f"Unemp winner for {event['event_ticker']}: {winner_market} (T{winner_thr})")
    return winner_market


EVENTS = {
    "KXCPIYOY": [
        {"event_ticker": "KXCPIYOY-24DEC", "release_et": datetime(2025, 1, 15, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXCPIYOY-25JAN", "release_et": datetime(2025, 2, 12, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXCPIYOY-25FEB", "release_et": datetime(2025, 3, 12, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXCPIYOY-25MAR", "release_et": datetime(2025, 4, 10, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXCPIYOY-25APR", "release_et": datetime(2025, 5, 13, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXCPIYOY-25MAY", "release_et": datetime(2025, 6, 11, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXCPIYOY-25JUN", "release_et": datetime(2025, 7, 15, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXCPIYOY-25JUL", "release_et": datetime(2025, 8, 12, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXCPIYOY-25AUG", "release_et": datetime(2025, 9, 11, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXCPIYOY-25SEP", "release_et": datetime(2025, 10, 15, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXCPIYOY-25OCT", "release_et": datetime(2025, 11, 13, 8, 29, tzinfo=ZoneInfo("America/New_York"))},
    ],
    "KXFEDDECISION": [
        {"event_ticker": "KXFEDDECISION-25OCT", "release_et": datetime(2025, 10, 29, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "CUT25"},
        {"event_ticker": "KXFEDDECISION-25SEP", "release_et": datetime(2025, 9, 17, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "CUT25"},
        {"event_ticker": "KXFEDDECISION-25JUL", "release_et": datetime(2025, 7, 30, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "KXFEDDECISION-25JUN", "release_et": datetime(2025, 6, 18, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "KXFEDDECISION-25MAY", "release_et": datetime(2025, 5, 7,  13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "KXFEDDECISION-25MAR", "release_et": datetime(2025, 3, 19, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "KXFEDDECISION-25JAN", "release_et": datetime(2025, 1, 29, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "FEDDECISION-24DEC",   "release_et": datetime(2024, 12, 18, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "CUT25"},
        {"event_ticker": "FEDDECISION-24NOV",   "release_et": datetime(2024, 11, 7,  13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "CUT25"},
        {"event_ticker": "FEDDECISION-24SEP",   "release_et": datetime(2024, 9, 18, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "CUT50"},
        {"event_ticker": "FEDDECISION-24JUL",   "release_et": datetime(2024, 7, 31, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "FEDDECISION-24JUN",   "release_et": datetime(2024, 6, 12, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "FEDDECISION-24MAY",   "release_et": datetime(2024, 5, 1,  13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "FEDDECISION-24MAR",   "release_et": datetime(2024, 3, 20, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "FEDDECISION-23DEC",   "release_et": datetime(2023, 12, 13, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "FEDDECISION-23NOV",   "release_et": datetime(2023, 11, 1,  13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "FEDDECISION-23SEP",   "release_et": datetime(2023, 9, 20, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "FEDDECISION-23JUL",   "release_et": datetime(2023, 7, 26, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "HIKE25"},
        {"event_ticker": "FEDDECISION-23JUN",   "release_et": datetime(2023, 6, 14, 13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "NOCHANGE"},
        {"event_ticker": "FEDDECISION-23MAY",   "release_et": datetime(2023, 5, 3,  13, 55, tzinfo=ZoneInfo("America/New_York")), "actual_outcome": "HIKE25"},
    ],
    "KXPAYROLLS": [
        {"event_ticker": "KXPAYROLLS-24NOV", "release_et": datetime(2024, 12, 6, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 227000},
        {"event_ticker": "KXPAYROLLS-24DEC", "release_et": datetime(2025, 1, 3,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 256000},
        {"event_ticker": "KXPAYROLLS-25JAN", "release_et": datetime(2025, 2, 7,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 143000},
        {"event_ticker": "KXPAYROLLS-25FEB", "release_et": datetime(2025, 3, 7,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 151000},
        {"event_ticker": "KXPAYROLLS-25MAR", "release_et": datetime(2025, 4, 4,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 228000},
        {"event_ticker": "KXPAYROLLS-25APR", "release_et": datetime(2025, 5, 2,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 177000},
        {"event_ticker": "KXPAYROLLS-25MAY", "release_et": datetime(2025, 6, 6,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 139000},
        {"event_ticker": "KXPAYROLLS-25JUN", "release_et": datetime(2025, 7, 3,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 147000},
        {"event_ticker": "KXPAYROLLS-25JUL", "release_et": datetime(2025, 8, 1,  8, 29, tzinfo=ZoneInfo("America/New_York")), "actual_value": 73000},
        {"event_ticker": "KXPAYROLLS-25AUG", "release_et": datetime(2025, 9, 5,  8, 29, tzinfo=ZoneInfo("America/New_York")), "actual_value": 22000},
        {"event_ticker": "KXPAYROLLS-25SEP", "release_et": datetime(2025, 10, 3, 8, 29, tzinfo=ZoneInfo("America/New_York")), "actual_value": 119000},
    ],
    "KXPCECORE": [
        {"event_ticker": "KXPCECORE-25JAN", "release_et": datetime(2025, 2, 28, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 0.3},
        {"event_ticker": "KXPCECORE-25FEB", "release_et": datetime(2025, 3, 28, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 0.4},
        {"event_ticker": "KXPCECORE-25MAR", "release_et": datetime(2025, 4, 30, 8, 25, tzinfo=ZoneInfo("America/New_York"))},
        {"event_ticker": "KXPCECORE-25APR", "release_et": datetime(2025, 5, 30, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 0.1},
        {"event_ticker": "KXPCECORE-25MAY", "release_et": datetime(2025, 6, 27, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 0.2},
        {"event_ticker": "KXPCECORE-25JUN", "release_et": datetime(2025, 7, 31, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 0.3},
        {"event_ticker": "KXPCECORE-25JUL", "release_et": datetime(2025, 8, 29, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 0.3},
        {"event_ticker": "KXPCECORE-25AUG", "release_et": datetime(2025, 9, 26, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_value": 0.2},
    ],
    "KXU3": [
        {"event_ticker": "KXU3-24FEB", "release_et": datetime(2024, 3, 8,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 3.9},
        {"event_ticker": "KXU3-24MAR", "release_et": datetime(2024, 4, 5,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 3.9},
        {"event_ticker": "KXU3-24APR", "release_et": datetime(2024, 5, 3,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 3.9},
        {"event_ticker": "KXU3-24MAY", "release_et": datetime(2024, 6, 7,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.0},
        {"event_ticker": "KXU3-24JUN", "release_et": datetime(2024, 7, 5,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.1},
        {"event_ticker": "KXU3-24JUL", "release_et": datetime(2024, 8, 2,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.2},
        {"event_ticker": "KXU3-24AUG", "release_et": datetime(2024, 9, 6,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.2},
        {"event_ticker": "KXU3-24SEP", "release_et": datetime(2024, 10, 4, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.1},
        {"event_ticker": "KXU3-24OCT", "release_et": datetime(2024, 11, 8, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.1},
        {"event_ticker": "KXU3-24NOV", "release_et": datetime(2024, 12, 6, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.2},
        {"event_ticker": "KXU3-24DEC", "release_et": datetime(2025, 1, 10, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.1},
        {"event_ticker": "KXU3-25JAN", "release_et": datetime(2025, 2, 7,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.0},
        {"event_ticker": "KXU3-25FEB", "release_et": datetime(2025, 3, 7,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.1},
        {"event_ticker": "KXU3-25MAR", "release_et": datetime(2025, 4, 4,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.2},
        {"event_ticker": "KXU3-25APR", "release_et": datetime(2025, 5, 2,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.2},
        {"event_ticker": "KXU3-25MAY", "release_et": datetime(2025, 6, 6,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.2},
        {"event_ticker": "KXU3-25JUN", "release_et": datetime(2025, 7, 3,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.1},
        {"event_ticker": "KXU3-25JUL", "release_et": datetime(2025, 8, 1,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.2},
        {"event_ticker": "KXU3-25AUG", "release_et": datetime(2025, 9, 5,  8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.3},
        {"event_ticker": "KXU3-25SEP", "release_et": datetime(2025, 10, 3, 8, 25, tzinfo=ZoneInfo("America/New_York")), "actual_rate": 4.4},
    ],
}


def run_pipeline(output_path="data/kalshi_events_summary.csv"):
    results = []

    for series_ticker, events in EVENTS.items():
        for e in events:
            event_ticker = e["event_ticker"]
            release_et   = e["release_et"]
            print(f"\nProcessing {series_ticker} — {event_ticker}")

            if series_ticker == "KXFEDDECISION":
                winner_market = find_winner_market(series_ticker, e)
                df_ev = fetch_event_candles(series_ticker, event_ticker, release_et,
                                            winner_market=winner_market)
                stats = analyze_event_window(df_ev, release_et)
                stats["actual_outcome"] = e.get("actual_outcome")
                stats["winner_market"]  = winner_market

            elif series_ticker == "KXU3":
                winner_market = find_winner_unemp_market(series_ticker, e)
                df_ev = fetch_event_candles(series_ticker, event_ticker, release_et,
                                            winner_market=winner_market)
                stats = analyze_event_window(df_ev, release_et)
                stats["actual_outcome"] = e.get("actual_rate")
                stats["winner_market"]  = winner_market or "ALL_MARKETS"

            else:
                df_ev = fetch_event_candles(series_ticker, event_ticker, release_et)
                stats = analyze_event_window(df_ev, release_et)
                stats["actual_outcome"] = None
                stats["winner_market"]  = "ALL_MARKETS"

            stats["series"] = series_ticker
            stats["event"]  = event_ticker
            results.append(stats)

    summary = pd.DataFrame(results)
    summary = summary.rename(columns={
        "mean_abs_ret_last_hour":        "mean_hr",
        "mean_abs_ret_last_10m":         "mean_10m",
        "mean_abs_ret_baseline":         "mean_base",
        "n_last_hour":                   "n_hr",
        "n_last_10m":                    "n_10m",
        "n_baseline":                    "n_base",
        "n_total":                       "n_tot",
        "top_market":                    "scope",
        "mean_ret_last_hour":            "mean_ret_hr",
        "price_change_last_hour":        "d_price_hr",
        "slope_price_vs_time_last_hour": "slope_hr",
    })

    ordered_cols = [
        "series", "event", "z_last_hour", "z_last_10m",
        "z_3h", "z_6h", "z_12h", "z_24h", "z_48h", "z_72h",
        "mean_hr", "mean_10m", "mean_base",
        "mean_ret_hr", "d_price_hr", "slope_hr",
        "n_hr", "n_10m", "n_base", "n_tot",
        "actual_outcome", "winner_market", "scope",
    ]
    ordered_cols = [c for c in ordered_cols if c in summary.columns]
    summary = summary[ordered_cols]

    summary["flag_no_data"]   = summary["n_tot"] == 0
    summary["flag_thin_base"] = summary["n_base"] < 3
    summary["flag_flat_base"] = (
        (summary["n_base"] >= 3)
        & summary["mean_base"].notna()
        & (summary["mean_base"] == 0)
    )
    summary["big_move_last_hr"]  = summary["z_last_hour"].abs() > 2
    summary["big_move_last_10m"] = summary["z_last_10m"].abs()  > 2

    summary.to_csv(output_path, index=False)
    print(f"\nSaved {len(summary)} events → {output_path}")
    return summary


if __name__ == "__main__":
    run_pipeline()
