#!/usr/bin/env python3
"""Multi-timeframe forex analysis and email report.

Primary workflow: H4 direction -> H1 setup -> M30/M5 confirmation.
D1 is background context only. This script produces suggestions; it never places trades.
"""
import os
import time
import csv
import smtplib
import math
import logging
from datetime import datetime, timedelta, timezone
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import numpy as np
import pandas as pd
import requests
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------- CONFIG ----------------
TD_API_KEY = os.environ.get("TD_API_KEY")
NEWSAPI_KEY = os.environ.get("NEWSAPI_KEY")
FROM_EMAIL = os.environ.get("FOREX_FROM_EMAIL")
APP_PASSWORD = os.environ.get("FOREX_APP_PASSWORD")
TO_EMAILS = [x.strip() for x in os.environ.get("FOREX_TO_EMAILS", "").split(",") if x.strip()]

missing = [name for name, value in {
    "TD_API_KEY": TD_API_KEY,
    "NEWSAPI_KEY": NEWSAPI_KEY,
    "FOREX_FROM_EMAIL": FROM_EMAIL,
    "FOREX_APP_PASSWORD": APP_PASSWORD,
    "FOREX_TO_EMAILS": TO_EMAILS,
}.items() if not value]
if missing:
    raise ValueError("Missing required GitHub Secrets/environment variables: " + ", ".join(missing))

ACCOUNT_SIZE = float(os.environ.get("ACCOUNT_SIZE", "10.0"))
RISK_PER_TRADE_PCT = float(os.environ.get("RISK_PER_TRADE_PCT", "0.01"))
STOP_ATR_MULT = float(os.environ.get("STOP_ATR_MULT", "1.5"))
TARGET_RR = float(os.environ.get("TARGET_RR", "2.0"))
if ACCOUNT_SIZE <= 0 or not (0 < RISK_PER_TRADE_PCT < 1):
    raise ValueError("ACCOUNT_SIZE must be positive and RISK_PER_TRADE_PCT must be between 0 and 1.")
if STOP_ATR_MULT <= 0 or TARGET_RR <= 0:
    raise ValueError("STOP_ATR_MULT and TARGET_RR must be positive.")

PAIRS = [
    ("EUR/USD", "EUR", "USD"),
    ("GBP/USD", "GBP", "USD"),
    ("USD/JPY", "USD", "JPY"),
    ("USD/CHF", "USD", "CHF"),
    ("AUD/USD", "AUD", "USD"),
    ("USD/CAD", "USD", "CAD"),
    ("XAU/USD", "XAU", "USD"),
]

LOG_FILE = os.environ.get("FOREX_LOG_FILE", "forex_trades_log.csv")
SIGNAL_LOG_FILE = os.environ.get("FOREX_SIGNAL_LOG_FILE", "forex_signals_log.csv")
# Twelve Data free plans can have strict per-minute limits. Increase this if you see 429 errors.
TD_SLEEP_SECONDS = float(os.environ.get("TD_SLEEP_SECONDS", "8.0"))
NEWS_SLEEP_SECONDS = float(os.environ.get("NEWS_SLEEP_SECONDS", "1.0"))
TEST_MODE = os.environ.get("TEST_MODE", "False").lower() in ("1", "true", "yes")

LOT_SIZE_UNITS = 100_000
MIN_LOT = 0.01
LOT_STEP = 0.01

# Timeframe history sizes. Enough candles for indicators and recent structure checks.
TIMEFRAMES = {
    "D1": ("1day", 500),
    "H4": ("4h", 220),
    "H1": ("1h", 260),
    "M30": ("30min", 180),
    "M5": ("5min", 180),
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
news_client = NewsApiClient(api_key=NEWSAPI_KEY) if NEWSAPI_KEY else None
vader = SentimentIntensityAnalyzer()

# ---------------- DATA FETCHING ----------------
def td_time_series(symbol: str, interval: str, outputsize: int):
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TD_API_KEY,
        "format": "JSON",
        "timezone": "UTC",
    }
    try:
        response = requests.get(url, params=params, timeout=25)
        try:
            payload = response.json()
        except ValueError:
            payload = {"http_status": response.status_code, "body": response.text[:500]}
        if response.status_code >= 400:
            return None, {"http_status": response.status_code, "response": payload}
        if isinstance(payload, dict) and isinstance(payload.get("values"), list):
            return payload["values"], None
        return None, payload
    except Exception as exc:
        return None, {"error": str(exc)}


def fetch_timeframe(base: str, quote: str, interval: str, outputsize: int):
    symbol = f"{base}/{quote}"
    values, error = td_time_series(symbol, interval, outputsize)
    time.sleep(TD_SLEEP_SECONDS)
    if values is None:
        # Some Twelve Data instruments accept the compact symbol form.
        values, second_error = td_time_series(f"{base}{quote}", interval, outputsize)
        time.sleep(TD_SLEEP_SECONDS)
        if values is None:
            return None, error or second_error
    df = values_to_df(values)
    if df.empty:
        return None, {"error": "API returned no usable OHLC candles", "symbol": symbol, "interval": interval}
    return drop_incomplete_latest_candle(df, interval), None


def values_to_df(values):
    rows = []
    for item in values or []:
        try:
            stamp = item.get("datetime")
            rows.append({
                "date": pd.to_datetime(stamp, utc=True),
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
            })
        except (TypeError, ValueError, KeyError):
            continue
    if not rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close"])
    return pd.DataFrame(rows).sort_values("date").drop_duplicates("date").reset_index(drop=True)


def drop_incomplete_latest_candle(df, interval):
    """Avoid using a still-forming latest candle when its timestamp shows it is incomplete."""
    minutes = {"5min": 5, "30min": 30, "1h": 60, "4h": 240, "1day": 1440}.get(interval)
    if minutes is None or len(df) < 3:
        return df
    latest_time = df.iloc[-1]["date"]
    if pd.isna(latest_time):
        return df
    now = pd.Timestamp.now(tz="UTC")
    if latest_time + pd.Timedelta(minutes=minutes) > now:
        return df.iloc[:-1].reset_index(drop=True)
    return df

# ---------------- INDICATORS & STRUCTURE ----------------
def add_indicators(df):
    df = df.copy()
    df["EMA9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["EMA20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14, min_periods=14).mean()
    avg_loss = loss.rolling(14, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14, min_periods=14).mean()
    return df


def pivot_points(df, left=2, right=2):
    highs, lows = [], []
    if len(df) < left + right + 3:
        return highs, lows
    for i in range(left, len(df) - right):
        high_window = df["high"].iloc[i-left:i+right+1]
        low_window = df["low"].iloc[i-left:i+right+1]
        if df["high"].iloc[i] == high_window.max() and (high_window == df["high"].iloc[i]).sum() == 1:
            highs.append((i, float(df["high"].iloc[i])))
        if df["low"].iloc[i] == low_window.min() and (low_window == df["low"].iloc[i]).sum() == 1:
            lows.append((i, float(df["low"].iloc[i])))
    return highs, lows


def market_direction(df):
    if len(df) < 60:
        return "UNKNOWN", "Not enough candles for H4 trend"
    d = add_indicators(df)
    last = d.iloc[-1]
    highs, lows = pivot_points(d.tail(100).reset_index(drop=True))
    higher_highs = higher_lows = lower_highs = lower_lows = False
    if len(highs) >= 2 and len(lows) >= 2:
        higher_highs = highs[-1][1] > highs[-2][1]
        lower_highs = highs[-1][1] < highs[-2][1]
        higher_lows = lows[-1][1] > lows[-2][1]
        lower_lows = lows[-1][1] < lows[-2][1]
    bullish = last["EMA20"] > last["EMA50"] and last["close"] > last["EMA20"] and (higher_highs or higher_lows)
    bearish = last["EMA20"] < last["EMA50"] and last["close"] < last["EMA20"] and (lower_highs or lower_lows)
    if bullish:
        return "BULLISH", "EMA20 above EMA50; price above EMA20; recent structure supports higher highs/lows"
    if bearish:
        return "BEARISH", "EMA20 below EMA50; price below EMA20; recent structure supports lower highs/lows"
    return "RANGING/UNCLEAR", "H4 trend and structure are not sufficiently aligned"


def find_recent_fvg(df, lookback=35):
    """Simple three-candle fair-value-gap detection; returns the newest detected gap."""
    start = max(2, len(df) - lookback)
    for i in range(len(df) - 1, start - 1, -1):
        # Bullish FVG: current candle low is above the high two candles earlier.
        if float(df.iloc[i]["low"]) > float(df.iloc[i-2]["high"]):
            return {"direction": "BULLISH", "low": float(df.iloc[i-2]["high"]), "high": float(df.iloc[i]["low"]), "index": i}
        # Bearish FVG: current candle high is below the low two candles earlier.
        if float(df.iloc[i]["high"]) < float(df.iloc[i-2]["low"]):
            return {"direction": "BEARISH", "low": float(df.iloc[i]["high"]), "high": float(df.iloc[i-2]["low"]), "index": i}
    return None


def detect_h1_setup(df):
    """Detect recent H1 sweep, post-sweep CHOCH and nearby zone context.

    Returns both a confirmed setup and partial setup diagnostics. WATCHLIST
    candidates are informational only and never create trade levels.
    """
    empty = {
        "direction": None, "candidate_direction": None,
        "choch_confirmed": False, "zone_confirmed": False,
        "reason": "Not enough H1 candles", "sweep": "None",
        "choch": "None", "zone": "None", "fvg": None
    }
    if len(df) < 60:
        return empty

    d = add_indicators(df).reset_index(drop=True)
    last = d.iloc[-1]
    atr = float(last["ATR14"]) if pd.notna(last["ATR14"]) else 0.0
    if atr <= 0:
        empty["reason"] = "H1 ATR is unavailable"
        return empty

    sweep_candidates = []
    # Search a slightly wider recent window so a valid setup is not missed
    # simply because the sweep happened just over 10 candles ago.
    sweep_start = max(20, len(d) - 24)
    for i in range(sweep_start, len(d)):
        prior = d.iloc[max(0, i-20):i]
        if len(prior) < 10:
            continue
        prior_high = float(prior["high"].max())
        prior_low = float(prior["low"].min())
        candle = d.iloc[i]
        candle_range = max(float(candle["high"] - candle["low"]), 1e-12)
        # Reject tiny pokes: require a minimum penetration relative to candle range.
        bull_penetration = prior_low - float(candle["low"])
        bear_penetration = float(candle["high"]) - prior_high
        if bull_penetration > 0 and float(candle["close"]) > prior_low and bull_penetration >= candle_range * 0.05:
            sweep_candidates.append({"direction": "BULLISH", "index": i, "level": prior_low})
        if bear_penetration > 0 and float(candle["close"]) < prior_high and bear_penetration >= candle_range * 0.05:
            sweep_candidates.append({"direction": "BEARISH", "index": i, "level": prior_high})

    sweep = None
    if sweep_candidates:
        latest_index = max(x["index"] for x in sweep_candidates)
        latest_candidates = [x for x in sweep_candidates if x["index"] == latest_index]
        if len({x["direction"] for x in latest_candidates}) == 1:
            sweep = latest_candidates[-1]

    fvg = find_recent_fvg(d)
    if sweep is None:
        fvg_text = (
            f"{fvg['direction']} FVG {fvg['low']:.5f}-{fvg['high']:.5f}"
            if fvg else "No recent FVG detected"
        )
        return {
            **empty,
            "reason": "No clear H1 liquidity sweep in the recent 24-candle scan",
            "sweep": "No unambiguous liquidity sweep in the recent H1 candles",
            "choch": "No CHOCH assessed because no clear sweep was found",
            "zone": fvg_text,
            "fvg": fvg
        }

    sweep_index = sweep["index"]
    direction = sweep["direction"]
    sweep_text = (
        f"{direction} liquidity sweep at H1 candle {sweep_index}; "
        f"price swept {sweep['level']:.5f} and closed back through the level"
    )

    # Use the nearest confirmed swing before the sweep, then require a later
    # candle close beyond it. The sweep candle itself cannot confirm CHOCH.
    pre_sweep = d.iloc[:sweep_index].reset_index(drop=True)
    swing_highs, swing_lows = pivot_points(pre_sweep)
    post_sweep = d.iloc[sweep_index + 1:]
    choch = False
    choch_level = None

    if direction == "BULLISH" and swing_highs and not post_sweep.empty:
        choch_level = float(swing_highs[-1][1])
        choch = bool((post_sweep["close"] > choch_level).any())
        choch_text = (
            f"Bullish CHOCH after sweep: H1 close broke above {choch_level:.5f}"
            if choch else f"No bullish CHOCH after sweep; waiting for break above {choch_level:.5f}"
        )
    elif direction == "BEARISH" and swing_lows and not post_sweep.empty:
        choch_level = float(swing_lows[-1][1])
        choch = bool((post_sweep["close"] < choch_level).any())
        choch_text = (
            f"Bearish CHOCH after sweep: H1 close broke below {choch_level:.5f}"
            if choch else f"No bearish CHOCH after sweep; waiting for break below {choch_level:.5f}"
        )
    else:
        choch_text = "No suitable confirmed swing point after the sweep"

    structure = d.iloc[:-2].tail(100).reset_index(drop=True)
    recent_highs, recent_lows = pivot_points(structure)
    recent_high = float(recent_highs[-1][1]) if recent_highs else None
    recent_low = float(recent_lows[-1][1]) if recent_lows else None
    current_price = float(last["close"])

    # Zone context is deliberately approximate. A nearby aligned FVG OR
    # a nearby relevant swing zone is sufficient context; both are not needed.
    demand_near = recent_low is not None and abs(current_price - recent_low) <= atr * 2.0
    supply_near = recent_high is not None and abs(current_price - recent_high) <= atr * 2.0
    fvg_near = bool(
        fvg and fvg["low"] - atr * 0.75 <= current_price <= fvg["high"] + atr * 0.75
    )
    bullish_zone = demand_near or (fvg_near and fvg["direction"] == "BULLISH")
    bearish_zone = supply_near or (fvg_near and fvg["direction"] == "BEARISH")
    zone_confirmed = bullish_zone if direction == "BULLISH" else bearish_zone

    zone_parts = []
    if fvg:
        zone_parts.append(
            f"{fvg['direction']} FVG {fvg['low']:.5f}-{fvg['high']:.5f}"
            + (" (price nearby)" if fvg_near else " (not near current price)")
        )
    else:
        zone_parts.append("No recent FVG detected")
    if demand_near:
        zone_parts.append(f"price near approximate demand/swing low {recent_low:.5f}")
    if supply_near:
        zone_parts.append(f"price near approximate supply/swing high {recent_high:.5f}")
    if not demand_near and not supply_near:
        zone_parts.append("price not near the latest approximate swing zone")
    zone_text = "; ".join(zone_parts)

    if direction == "BULLISH" and choch and bullish_zone:
        return {
            "direction": "BULLISH", "candidate_direction": direction,
            "choch_confirmed": True, "zone_confirmed": True,
            "reason": "H1 bullish sweep followed by bullish CHOCH and nearby demand/FVG context",
            "sweep": sweep_text, "choch": choch_text, "zone": zone_text, "fvg": fvg
        }
    if direction == "BEARISH" and choch and bearish_zone:
        return {
            "direction": "BEARISH", "candidate_direction": direction,
            "choch_confirmed": True, "zone_confirmed": True,
            "reason": "H1 bearish sweep followed by bearish CHOCH and nearby supply/FVG context",
            "sweep": sweep_text, "choch": choch_text, "zone": zone_text, "fvg": fvg
        }

    missing = []
    if not choch:
        missing.append("CHOCH")
    if not zone_confirmed:
        missing.append("aligned nearby zone/FVG")
    return {
        "direction": None, "candidate_direction": direction,
        "choch_confirmed": bool(choch), "zone_confirmed": bool(zone_confirmed),
        "reason": "H1 partial " + direction.lower() + " setup; still waiting for " + " and ".join(missing),
        "sweep": sweep_text, "choch": choch_text, "zone": zone_text, "fvg": fvg
    }


def detect_h1_advanced_setups(df, lookback=36):
    """Detect separate continuation and supporting reversal context on H1.

    These are rule-based approximations, not institutional order-flow data.
    A liquidity run is treated as a breakout that holds beyond a prior range;
    SBR/RBS requires a later retest and close on the breakout side.
    """
    result = {
        "continuation_direction": None,
        "liquidity_run": "No confirmed liquidity run",
        "bos": "No recent H1 BOS",
        "retest": "No SBR/RBS retest confirmed",
        "qml_direction": None,
        "qml": "No clear QML structure detected",
        "fakeout": "No separate fakeout detected",
        "continuation_confirmed": False,
        "continuation_level": None,
    }
    if df is None or len(df) < 60:
        return result

    d = df.reset_index(drop=True)
    start = max(20, len(d) - lookback)
    candidates = []

    # Break of a recent 20-candle range. A close outside is BOS; a later
    # successful retest of that same level is the SBR/RBS confirmation.
    for i in range(start, len(d)):
        prior = d.iloc[max(0, i - 20):i]
        if len(prior) < 15:
            continue
        prior_high = float(prior["high"].max())
        prior_low = float(prior["low"].min())
        candle = d.iloc[i]
        close = float(candle["close"])
        if close > prior_high and float(d.iloc[i - 1]["close"]) <= prior_high:
            candidates.append({"direction": "BULLISH", "index": i, "level": prior_high})
        elif close < prior_low and float(d.iloc[i - 1]["close"]) >= prior_low:
            candidates.append({"direction": "BEARISH", "index": i, "level": prior_low})

    if candidates:
        br = candidates[-1]
        direction, idx, level = br["direction"], br["index"], br["level"]
        result["continuation_direction"] = direction
        result["continuation_level"] = level
        result["bos"] = f"{direction} BOS: H1 candle closed beyond {level:.5f}"
        body = abs(float(d.iloc[idx]["close"]) - float(d.iloc[idx]["open"]))
        candle_range = max(float(d.iloc[idx]["high"]) - float(d.iloc[idx]["low"]), 1e-12)
        held = False
        for j in range(idx + 1, len(d)):
            c = d.iloc[j]
            if direction == "BULLISH" and float(c["close"]) > level:
                held = True
            elif direction == "BEARISH" and float(c["close"]) < level:
                held = True
        if held and body / candle_range >= 0.25:
            result["liquidity_run"] = (
                f"Possible {direction.lower()} liquidity run: breakout held beyond {level:.5f}"
            )
        else:
            result["liquidity_run"] = (
                f"{direction} breakout at {level:.5f}, but follow-through is not yet convincing"
            )

        # Retest must occur after the breakout; tolerance adapts to H1 ATR.
        atr_series = add_indicators(d)["ATR14"]
        atr = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else 0.0
        tolerance = max(atr * 0.20, abs(level) * 0.00005)
        retested = False
        for j in range(idx + 1, len(d)):
            c = d.iloc[j]
            if direction == "BULLISH":
                touched = float(c["low"]) <= level + tolerance
                held_side = float(c["close"]) > level
                label = "RBS"
            else:
                touched = float(c["high"]) >= level - tolerance
                held_side = float(c["close"]) < level
                label = "SBR"
            if touched and held_side:
                retested = True
                break
        if retested:
            result["retest"] = f"{label} confirmed: breakout level {level:.5f} was retested and held"
            result["continuation_confirmed"] = bool(held and body / candle_range >= 0.25)
        else:
            result["retest"] = f"Waiting for a valid {('RBS' if direction == 'BULLISH' else 'SBR')} retest of {level:.5f}"

    # Fakeout: a recent wick pierces a prior range boundary but closes back inside.
    # This overlaps conceptually with a liquidity sweep, so it is diagnostic only.
    fakeouts = []
    for i in range(max(20, len(d) - 12), len(d)):
        prior = d.iloc[max(0, i - 20):i]
        if len(prior) < 10:
            continue
        ph, pl = float(prior["high"].max()), float(prior["low"].min())
        c = d.iloc[i]
        if float(c["high"]) > ph and float(c["close"]) < ph:
            fakeouts.append(f"Bearish upside fakeout above {ph:.5f}, close returned below")
        if float(c["low"]) < pl and float(c["close"]) > pl:
            fakeouts.append(f"Bullish downside fakeout below {pl:.5f}, close returned above")
    if fakeouts:
        result["fakeout"] = fakeouts[-1]

    # Conservative QML heuristic from alternating confirmed pivots.
    highs, lows = pivot_points(d.tail(100).reset_index(drop=True))
    pivots = [(i, "H", p) for i, p in highs] + [(i, "L", p) for i, p in lows]
    pivots.sort(key=lambda x: x[0])
    # Compress adjacent same-type pivots, keeping the more extreme one.
    compressed = []
    for item in pivots:
        if compressed and compressed[-1][1] == item[1]:
            old = compressed[-1]
            more_extreme = (item[2] > old[2]) if item[1] == "H" else (item[2] < old[2])
            if more_extreme:
                compressed[-1] = item
        else:
            compressed.append(item)
    if len(compressed) >= 5:
        p = compressed[-5:]
        types = "".join(x[1] for x in p)
        vals = [x[2] for x in p]
        if types == "HLHLH":
            # Higher high, lower low, then lower high: bearish QML candidate.
            if vals[2] > vals[0] and vals[3] < vals[1] and vals[4] < vals[2]:
                result["qml_direction"] = "BEARISH"
                result["qml"] = "Potential bearish QML structure; require rejection/CHOCH confirmation"
        elif types == "LHLHL":
            if vals[2] < vals[0] and vals[3] > vals[1] and vals[4] > vals[2]:
                result["qml_direction"] = "BULLISH"
                result["qml"] = "Potential bullish QML structure; require rejection/CHOCH confirmation"

    return result


def is_bullish_engulfing(df):
    if len(df) < 2:
        return False
    prev, cur = df.iloc[-2], df.iloc[-1]
    return (prev["close"] < prev["open"] and cur["close"] > cur["open"]
            and cur["open"] <= prev["close"] and cur["close"] >= prev["open"])


def is_bearish_engulfing(df):
    if len(df) < 2:
        return False
    prev, cur = df.iloc[-2], df.iloc[-1]
    return (prev["close"] > prev["open"] and cur["close"] < cur["open"]
            and cur["open"] >= prev["close"] and cur["close"] <= prev["open"])


def lower_timeframe_confirmation(m30, m5, direction):
    for name, frame in (("M30", m30), ("M5", m5)):
        if frame is None or len(frame) < 3:
            continue
        if direction == "BULLISH" and is_bullish_engulfing(frame):
            return True, f"Bullish engulfing candle on {name}", float(frame.iloc[-1]["close"])
        if direction == "BEARISH" and is_bearish_engulfing(frame):
            return True, f"Bearish engulfing candle on {name}", float(frame.iloc[-1]["close"])
    return False, "No matching engulfing confirmation on M30 or M5", None

# ---------------- D1 BACKGROUND SCORE & LEGACY BACKTEST ----------------
def compute_daily_indicators(df):
    """Original daily indicator set, retained as background context."""
    d = df.copy()
    d["EMA9"] = d["close"].ewm(span=9, adjust=False).mean()
    d["EMA21"] = d["close"].ewm(span=21, adjust=False).mean()
    ema12 = d["close"].ewm(span=12, adjust=False).mean()
    ema26 = d["close"].ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    delta = d["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14, min_periods=14).mean()
    avg_loss = loss.rolling(14, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    d["ATR14"] = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift()).abs(),
        (d["low"] - d["close"].shift()).abs()
    ], axis=1).max(axis=1).rolling(14, min_periods=14).mean()
    return d


def score_daily_row(row, history):
    """Original four-condition daily score; informational only, not the entry trigger."""
    score, reasons = 0, []
    try:
        if pd.notna(row.get("EMA9")) and pd.notna(row.get("EMA21")):
            if row["EMA9"] > row["EMA21"]:
                score += 1
                reasons.append("EMA9>EMA21")
            else:
                reasons.append("EMA9<EMA21")
        if pd.notna(row.get("MACD")) and pd.notna(row.get("MACD_signal")):
            if row["MACD"] > row["MACD_signal"]:
                score += 1
                reasons.append("MACD>Signal")
            else:
                reasons.append("MACD<Signal")
        if pd.notna(row.get("RSI")):
            if row["RSI"] <= 30:
                score += 1
                reasons.append(f"RSI{row['RSI']:.1f}(oversold)")
            elif 40 < row["RSI"] < 70:
                score += 1
                reasons.append(f"RSI{row['RSI']:.1f}(momentum OK)")
            elif row["RSI"] >= 70:
                reasons.append(f"RSI{row['RSI']:.1f}(overbought)")
        ma50 = history["close"].rolling(50, min_periods=1).mean().iloc[-1]
        if row["close"] > ma50:
            score += 1
            reasons.append("Price>50MA")
        else:
            reasons.append("Price<50MA")
        label = "BUY" if score >= 3 else ("SELL" if score <= 1 else "HOLD")
        return label, score, reasons
    except Exception as exc:
        return "HOLD", 0, [f"daily scoring error: {exc}"]


def backtest_daily_baseline(df):
    """Original one-day baseline, not a backtest of the new multi-timeframe strategy.

    If TP and SL are both touched in one daily candle, assume SL first because
    OHLC candles do not reveal which level was hit first.
    """
    d = compute_daily_indicators(df).reset_index(drop=True)
    trades = []
    for i in range(50, len(d) - 1):
        row = d.iloc[i]
        label, score, reasons = score_daily_row(row, d.iloc[:i + 1])
        if label == "HOLD":
            continue
        bar = d.iloc[i + 1]
        entry = float(bar["open"])
        atr = row.get("ATR14", np.nan)
        if pd.isna(atr) or atr <= 0:
            continue
        distance = float(atr) * STOP_ATR_MULT
        if label == "BUY":
            stop, target = entry - distance, entry + distance * TARGET_RR
            sl_hit = float(bar["low"]) <= stop
            tp_hit = float(bar["high"]) >= target
            if sl_hit:
                exit_price, reason = stop, "SL" if not tp_hit else "SL_AND_TP_ASSUME_SL"
            elif tp_hit:
                exit_price, reason = target, "TP"
            else:
                exit_price, reason = float(bar["close"]), "CLOSE"
            ret = (exit_price - entry) / entry
        else:
            stop, target = entry + distance, entry - distance * TARGET_RR
            sl_hit = float(bar["high"]) >= stop
            tp_hit = float(bar["low"]) <= target
            if sl_hit:
                exit_price, reason = stop, "SL" if not tp_hit else "SL_AND_TP_ASSUME_SL"
            elif tp_hit:
                exit_price, reason = target, "TP"
            else:
                exit_price, reason = float(bar["close"]), "CLOSE"
            ret = (entry - exit_price) / entry
        trades.append({
            "date": str(bar["date"].date()), "label": label, "score": score,
            "reasons": ";".join(reasons), "entry": entry, "stop": stop,
            "target": target, "exit": exit_price, "exit_reason": reason, "return": ret
        })

    if not trades:
        return {"trades": 0}
    returns = np.array([t["return"] for t in trades], dtype=float)
    equity = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak
    return {
        "trades": int(len(returns)),
        "wins": int((returns > 0).sum()),
        "win_rate": round(float((returns > 0).mean() * 100), 2),
        "avg_return": round(float(returns.mean() * 100), 4),
        "median_return": round(float(np.median(returns) * 100), 4),
        "cumulative_return_pct": round(float((np.prod(1 + returns) - 1) * 100), 4),
        "max_drawdown_pct": round(float(drawdown.min() * 100), 4),
        "sample_trades": trades[:5]
    }


def log_backtest_trade(path, pair, trade):
    fields = ["date", "pair", "signal", "score", "reasons", "entry", "stop",
              "target", "exit", "exit_reason", "return"]
    new_file = not os.path.exists(path)
    try:
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if new_file:
                writer.writeheader()
            writer.writerow({
                "date": trade.get("date", ""), "pair": pair,
                "signal": trade.get("label", ""), "score": trade.get("score", ""),
                "reasons": trade.get("reasons", ""), "entry": trade.get("entry", ""),
                "stop": trade.get("stop", ""), "target": trade.get("target", ""),
                "exit": trade.get("exit", ""), "exit_reason": trade.get("exit_reason", ""),
                "return": trade.get("return", "")
            })
    except Exception as exc:
        logging.warning("Backtest CSV logging failed: %s", exc)


# ---------------- RISK / TRADE LEVELS ----------------
def trade_levels(price, atr, direction):
    if direction not in ("BUY", "SELL"):
        return None, None, None
    if atr is None or not np.isfinite(atr) or atr <= 0:
        return None, None, None
    distance = atr * STOP_ATR_MULT
    if direction == "BUY":
        return float(price), float(price - distance), float(price + distance * TARGET_RR)
    return float(price), float(price + distance), float(price - distance * TARGET_RR)


def quote_to_usd_rate(base, quote, frames):
    """Return USD value of one unit of quote currency for the configured pairs."""
    if quote == "USD":
        return 1.0
    if base == "USD" and quote in ("JPY", "CHF", "CAD"):
        daily = frames.get("D1")
        if daily is not None and not daily.empty:
            market_price = float(daily.iloc[-1]["close"])
            return (1.0 / market_price) if market_price > 0 else None
    values, error = fetch_timeframe(quote, "USD", "1day", 5)
    if values is not None and not values.empty:
        rate = float(values.iloc[-1]["close"])
        return rate if rate > 0 else None
    logging.warning("Could not convert %s to USD for lot sizing: %s", quote, error)
    return None

def suggested_lot_and_units(account_size, risk_pct, entry, stop, quote, conversion_rate):
    risk_cash = account_size * risk_pct
    price_distance = abs(entry - stop)
    if price_distance <= 0 or conversion_rate is None or conversion_rate <= 0:
        return 0.0, 0, risk_cash
    risk_per_base_unit_usd = price_distance * conversion_rate
    raw_units = risk_cash / risk_per_base_unit_usd
    raw_lots = raw_units / LOT_SIZE_UNITS
    rounded_lots = math.floor(raw_lots / LOT_STEP) * LOT_STEP
    if rounded_lots < MIN_LOT:
        # Do not round up to the broker minimum if that would exceed the selected risk.
        return 0.0, int(raw_units), risk_cash
    units = int(rounded_lots * LOT_SIZE_UNITS)
    return round(rounded_lots, 2), units, risk_cash

# ---------------- NEWS SENTIMENT ----------------
def fetch_news_for_keyword(keyword, hours=24, page_size=5):
    if news_client is None:
        return None, []
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        start = end - timedelta(hours=hours)
        response = news_client.get_everything(
            q=keyword,
            language="en",
            from_param=start.isoformat(timespec="seconds"),
            to=end.isoformat(timespec="seconds"),
            sort_by="publishedAt",
            page_size=page_size,
        )
        articles = response.get("articles", [])
        if not articles:
            return None, []
        scores, headlines = [], []
        for article in articles:
            title = (article.get("title") or "").strip()
            description = (article.get("description") or "").strip()
            text = f"{title} {description}".strip()
            if not text:
                continue
            compound = vader.polarity_scores(text)["compound"]
            scores.append(compound)
            headlines.append((title, compound, article.get("url", "")))
        return (sum(scores) / len(scores) if scores else None), headlines
    except Exception as exc:
        logging.warning("NewsAPI issue for %s: %s", keyword, exc)
        return None, []


def aggregate_pair_sentiment(base, quote):
    """Original multi-keyword news aggregation, retained as supporting context."""
    if base == "XAU" or quote == "XAU":
        keywords = ["gold", "XAU", "gold price", "inflation", "Federal Reserve"]
    else:
        keywords = [
            f"{base}/{quote}", f"{base}{quote}", base, quote,
            "Federal Reserve", "interest rates", "inflation", "central bank"
        ]

    scores, headlines = [], []
    seen_urls = set()
    max_calls = int(os.environ.get("NEWS_MAX_KEYWORDS", "8"))
    for keyword in keywords[:max_calls]:
        average, articles = fetch_news_for_keyword(keyword, hours=24, page_size=6)
        time.sleep(NEWS_SLEEP_SECONDS)
        if average is not None:
            scores.append(average)
        for title, compound, url in articles:
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            headlines.append((title, compound, url))
        if len(headlines) >= 8:
            break

    overall = (sum(scores) / len(scores)) if scores else None
    return overall, headlines[:8]

def sentiment_label(score):
    if score is None:
        return "No relevant news data"
    if score >= 0.2:
        return f"Bullish ({score:+.2f})"
    if score <= -0.2:
        return f"Bearish ({score:+.2f})"
    return f"Neutral ({score:+.2f})"

# ---------------- FULL ANALYSIS ----------------
def analyze_pair(pair_name, base, quote):
    frames, errors = {}, {}
    for label, (interval, size) in TIMEFRAMES.items():
        df, error = fetch_timeframe(base, quote, interval, size)
        if df is None:
            errors[label] = error
        else:
            frames[label] = df

    required = ["H4", "H1", "M30", "M5"]
    missing_frames = [tf for tf in required if tf not in frames or len(frames[tf]) < 60]
    if missing_frames:
        return None, f"{pair_name}: missing/insufficient data for {', '.join(missing_frames)}; API details: {errors}"

    h4_direction, h4_reason = market_direction(frames["H4"])
    h1 = detect_h1_setup(frames["H1"])
    advanced = detect_h1_advanced_setups(frames["H1"])

    # Separate reversal and continuation pathways; do not count one sweep twice.
    setup_type = "REVERSAL" if h1.get("direction") else "NONE"
    confirmation_direction = h1.get("direction")
    if not confirmation_direction and advanced.get("continuation_confirmed"):
        confirmation_direction = advanced.get("continuation_direction")
        setup_type = "CONTINUATION"

    confirmed, confirmation_text, confirmation_entry = (False, "H1 setup not present", None)
    if confirmation_direction:
        confirmed, confirmation_text, confirmation_entry = lower_timeframe_confirmation(
            frames["M30"], frames["M5"], confirmation_direction
        )

    decision = "HOLD"
    decision_reason = "No sufficiently developed setup yet; continue monitoring."
    candidate_direction = h1.get("candidate_direction")

    if h4_direction == "BULLISH" and confirmation_direction == "BULLISH" and confirmed:
        decision = "BUY"
        decision_reason = (
            "H4 bullish + H1 BOS/liquidity run/RBS retest + M30/M5 confirmation."
            if setup_type == "CONTINUATION" else
            "H4 bullish + H1 sweep/CHOCH/zone + M30/M5 confirmation."
        )
    elif h4_direction == "BEARISH" and confirmation_direction == "BEARISH" and confirmed:
        decision = "SELL"
        decision_reason = (
            "H4 bearish + H1 BOS/liquidity run/SBR retest + M30/M5 confirmation."
            if setup_type == "CONTINUATION" else
            "H4 bearish + H1 sweep/CHOCH/zone + M30/M5 confirmation."
        )
    elif (confirmation_direction and h4_direction not in ("UNKNOWN", "RANGING/UNCLEAR")
          and confirmation_direction != h4_direction and confirmed):
        # Countertrend reversals need all existing checks plus a matching QML.
        if (setup_type == "REVERSAL" and h1.get("choch_confirmed")
                and h1.get("zone_confirmed")
                and advanced.get("qml_direction") == confirmation_direction):
            decision = "BUY" if confirmation_direction == "BULLISH" else "SELL"
            decision_reason = (
                "Countertrend reversal: sweep + CHOCH + aligned zone + matching QML "
                "+ M30/M5 confirmation. Demo validation is especially important."
            )
        else:
            decision = "WATCHLIST"
            decision_reason = "Setup conflicts with H4; wait for stronger countertrend evidence including matching QML."
    elif confirmation_direction and h4_direction == confirmation_direction and not confirmed:
        decision = "WATCHLIST"
        decision_reason = "H4 and H1 setup align; wait for a matching M30/M5 engulfing confirmation."
    elif (advanced.get("continuation_direction") == h4_direction
          and advanced.get("continuation_direction") is not None
          and not advanced.get("continuation_confirmed")):
        decision = "WATCHLIST"
        decision_reason = "H4 and H1 BOS align; waiting for a valid SBR/RBS retest and M30/M5 confirmation."
    elif candidate_direction and h4_direction == candidate_direction and (
        h1.get("choch_confirmed") or h1.get("zone_confirmed")
    ):
        decision = "WATCHLIST"
        waiting_for = []
        if not h1.get("choch_confirmed"):
            waiting_for.append("H1 CHOCH")
        if not h1.get("zone_confirmed"):
            waiting_for.append("nearby aligned supply/demand or FVG context")
        decision_reason = (
            f"H4 and H1 {candidate_direction.lower()} direction align; "
            f"early setup only. Still waiting for " + " and ".join(waiting_for) + "."
        )
    elif candidate_direction and h4_direction not in (candidate_direction, "UNKNOWN", "RANGING/UNCLEAR"):
        decision_reason = "H1 sweep candidate conflicts with H4 direction; stand aside."
    elif h4_direction == "RANGING/UNCLEAR":
        decision_reason = "H4 direction is unclear; wait rather than force a trade."
    elif not h1["direction"] and not h1.get("candidate_direction"):
        decision_reason = "No recent H1 liquidity sweep candidate; continue monitoring."
    elif not h1["direction"]:
        decision_reason = "H1 has a partial setup, but it does not yet align with H4 or lacks enough confirmation."

    # Retain the original D1 indicator score and historical baseline as background only.
    d1_score = {"label": "Unavailable", "score": 0, "reasons": [], "stats": {"trades": 0}}
    if "D1" in frames and len(frames["D1"]) >= 60:
        d1_indicators = compute_daily_indicators(frames["D1"])
        d1_latest = d1_indicators.iloc[-1]
        d1_label, d1_points, d1_reasons = score_daily_row(d1_latest, d1_indicators)
        d1_score = {
            "label": d1_label, "score": d1_points, "reasons": d1_reasons,
            "stats": backtest_daily_baseline(frames["D1"])
        }

    # Use H1 ATR for trade levels, and only create levels when the final decision is BUY/SELL.
    h1_indicators = add_indicators(frames["H1"])
    latest_h1 = h1_indicators.iloc[-1]
    entry = stop = target = None
    lots, units, risk_cash = 0.0, 0, ACCOUNT_SIZE * RISK_PER_TRADE_PCT
    if decision in ("BUY", "SELL"):
        entry, stop, target = trade_levels(
            confirmation_entry if confirmation_entry is not None else float(latest_h1["close"]),
            latest_h1["ATR14"], decision
        )
        if entry is not None:
            # Gold contract sizing varies substantially by broker; do not invent a lot size.
            if base == "XAU":
                conversion = None
                lots, units, risk_cash = 0.0, 0, ACCOUNT_SIZE * RISK_PER_TRADE_PCT
            else:
                conversion = quote_to_usd_rate(base, quote, frames)
                lots, units, risk_cash = suggested_lot_and_units(
                    ACCOUNT_SIZE, RISK_PER_TRADE_PCT, entry, stop, quote, conversion
                )
        else:
            decision = "HOLD"
            decision_reason = "Entry signal found, but H1 ATR is unavailable; no trade levels generated."

    # D1 is deliberately background context only; it cannot override the H4 strategy.
    d1_context = "Unavailable"
    if "D1" in frames and len(frames["D1"]) >= 55:
        d1_direction, d1_reason = market_direction(frames["D1"])
        d1_context = f"{d1_direction} — {d1_reason}"

    news_score, headlines = aggregate_pair_sentiment(base, quote)
    return {
        "pair": pair_name,
        "price": float(frames["H1"].iloc[-1]["close"]),
        "as_of": str(frames["H1"].iloc[-1]["date"]),
        "h4_direction": h4_direction,
        "h4_reason": h4_reason,
        "d1_context": d1_context,
        "h1": h1,
        "advanced": advanced,
        "setup_type": setup_type,
        "confirmation": confirmation_text,
        "decision": decision,
        "decision_reason": decision_reason,
        "entry": entry,
        "stop": stop,
        "target": target,
        "lots": lots,
        "units": units,
        "risk_cash": risk_cash,
        "news_score": news_score,
        "headlines": headlines,
        "h1_atr": float(latest_h1["ATR14"]) if pd.notna(latest_h1["ATR14"]) else None,
        "d1_score": d1_score,
    }, None

# ---------------- REPORT / LOGGING ----------------
def log_signal(result):
    fields = ["generated_utc", "pair", "decision", "h4_direction", "h1_setup", "confirmation", "entry", "stop", "target", "lots", "units"]
    new_file = not os.path.exists(SIGNAL_LOG_FILE)
    try:
        with open(SIGNAL_LOG_FILE, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if new_file:
                writer.writeheader()
            writer.writerow({
                "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "pair": result["pair"],
                "decision": result["decision"],
                "h4_direction": result["h4_direction"],
                "h1_setup": result["h1"]["reason"],
                "confirmation": result["confirmation"],
                "entry": result["entry"] or "",
                "stop": result["stop"] or "",
                "target": result["target"] or "",
                "lots": result["lots"],
                "units": result["units"],
            })
    except Exception as exc:
        logging.warning("Could not write signal log: %s", exc)


def build_report():
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"MULTI-TIMEFRAME FOREX REPORT — {stamp}\n",
        "Strategy: H4 direction -> H1 setup -> M30/M5 entry confirmation\n",
        "D1 is background context only; its indicators do not trigger entries. This report does not place trades.\n",
        "Reversal: sweep + CHOCH + zone; continuation: BOS + liquidity run + SBR/RBS retest; both require M30/M5 confirmation.\n",
        "WATCHLIST means a developing setup only; it is not an entry signal and has no trade levels.\\n",
        "News sentiment is supporting context only and cannot create an entry by itself.\n",
        f"Account assumption: ${ACCOUNT_SIZE:.2f}; risk setting: {RISK_PER_TRADE_PCT * 100:.2f}% (${ACCOUNT_SIZE * RISK_PER_TRADE_PCT:.2f})\n",
        "=" * 65 + "\n\n",
    ]
    for pair_name, base, quote in PAIRS:
        try:
            result, error = analyze_pair(pair_name, base, quote)
            if error:
                lines.append(error + "\n\n")
                continue
            lines.append(f"{result['pair']} | {result['as_of']}\n")
            lines.append(f"  H4 direction: {result['h4_direction']} — {result['h4_reason']}\n")
            lines.append(f"  D1 background: {result['d1_context']}\n")
            d1 = result["d1_score"]
            lines.append(
                f"  D1 legacy indicator score (background only): {d1['label']} "
                f"(Score {d1['score']}/4) — {', '.join(d1['reasons'])}\n"
            )
            lines.append(f"  H1 liquidity sweep: {result['h1']['sweep']}\n")
            lines.append(f"  H1 CHOCH: {result['h1']['choch']}\n")
            lines.append(f"  H1 supply/demand and FVG context: {result['h1']['zone']}\n")
            lines.append(f"  H1 setup assessment: {result['h1']['reason']}\n")
            lines.append(f"  H1 BOS: {result['advanced']['bos']}\n")
            lines.append(f"  H1 liquidity run: {result['advanced']['liquidity_run']}\n")
            lines.append(f"  H1 SBR/RBS retest: {result['advanced']['retest']}\n")
            lines.append(f"  H1 QML context: {result['advanced']['qml']}\n")
            lines.append(f"  H1 fakeout check: {result['advanced']['fakeout']}\n")
            lines.append(f"  Setup type: {result['setup_type']}\n")
            lines.append(f"  M30/M5 confirmation: {result['confirmation']}\n")
            lines.append(f"  News sentiment: {sentiment_label(result['news_score'])}\n")
            lines.append(f"  FINAL DECISION: {result['decision']}\n")
            lines.append(f"  Reason: {result['decision_reason']}\n")
            if result["decision"] in ("BUY", "SELL") and result["entry"] is not None:
                lines.append("  Trade plan (approximate; verify broker contract specifications):\n")
                lines.append(f"    Entry: {result['entry']:.5f}\n")
                lines.append(f"    Stop loss: {result['stop']:.5f} (H1 ATR x {STOP_ATR_MULT})\n")
                lines.append(f"    Take profit: {result['target']:.5f} (RR {TARGET_RR}:1)\n")
                lines.append(f"    Risk budget: ${result['risk_cash']:.2f}\n")
                lines.append(f"    Suggested lot: {result['lots']:.2f}; base units: {result['units']}\n")
                if result["lots"] == 0 and result["pair"] == "XAU/USD":
                    lines.append("    Note: gold lot sizing omitted because broker contract specifications vary; verify your MT5 symbol contract size.\n")
                elif result["lots"] == 0:
                    lines.append("    Note: calculated size is below the 0.01 minimum or conversion data is unavailable; it was not rounded up because that could exceed your risk limit.\n")
            else:
                lines.append("  Trade plan: None — no entry levels generated for HOLD/WATCHLIST.\n")
            stats = result["d1_score"].get("stats", {})
            if stats and stats.get("trades", 0) > 0:
                lines.append("  D1 baseline backtest (NOT a backtest of the new H4/H1/M30/M5 strategy):\n")
                lines.append(
                    f"    Trades: {stats['trades']}, Wins: {stats['wins']}, "
                    f"Win rate: {stats['win_rate']}%\n"
                )
                lines.append(
                    f"    Avg return: {stats['avg_return']}%; Median: {stats['median_return']}%\n"
                )
                lines.append(
                    f"    Cumulative return: {stats['cumulative_return_pct']}%; "
                    f"Max drawdown: {stats['max_drawdown_pct']}%\n"
                )
                for trade in stats.get("sample_trades", []):
                    log_backtest_trade(LOG_FILE, result["pair"], trade)
            if result["headlines"]:
                lines.append("  Recent headlines:\n")
                for title, score, url in result["headlines"][:4]:
                    lines.append(f"    - {title} (sentiment {score:+.2f}) {url}\n")
            log_signal(result)
            lines.append("\n")
        except Exception as exc:
            logging.exception("Analysis failed for %s", pair_name)
            lines.append(f"{pair_name}: analysis error — {exc}\n\n")
    lines.append("\nIMPORTANT: Signals are rule-based research suggestions, not guaranteed predictions. Test on demo and check spreads, slippage, contract size and broker minimum lot before considering any live use.\n")
    return "".join(lines)

# ---------------- EMAIL ----------------
def send_email(body):
    if TEST_MODE:
        print("TEST_MODE enabled — email suppressed. Report follows:\n")
        print(body)
        return
    message = MIMEMultipart()
    message["From"] = FROM_EMAIL
    message["To"] = ", ".join(TO_EMAILS)
    message["Subject"] = "Multi-Timeframe Forex Analysis Report"
    message.attach(MIMEText(body, "plain", "utf-8"))
    try:
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(FROM_EMAIL, APP_PASSWORD)
            server.send_message(message)
        logging.info("Email sent successfully.")
    except smtplib.SMTPAuthenticationError as exc:
        logging.error("Gmail SMTP authentication failed: %s", exc)
        raise
    except Exception as exc:
        logging.exception("Email delivery failed: %s", exc)
        raise


if __name__ == "__main__":
    report = build_report()
    print(report)
    send_email(report)
