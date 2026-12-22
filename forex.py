#!/usr/bin/env python3
"""Multi-timeframe forex analysis and email report.

Primary workflow: H4 direction -> H1 setup -> M30/M5 confirmation.
D1 is background context only. This script produces suggestions; it never places trades.

GitHub Actions note: files written by the runner (the CSV logs) disappear when the job
ends. Commit them back to the repo or upload them with actions/upload-artifact if you
want to keep them.
"""
import csv
import logging
import os
import smtplib
import time
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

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

FIXED_LOT = float(os.environ.get("FIXED_LOT", "0.01"))  # every trade uses this lot size
STOP_ATR_MULT = float(os.environ.get("STOP_ATR_MULT", "1.5"))
TARGET_RR = float(os.environ.get("TARGET_RR", "2.0"))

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
TD_MAX_RETRIES = int(os.environ.get("TD_MAX_RETRIES", "2"))
TD_RATE_LIMIT_WAIT = float(os.environ.get("TD_RATE_LIMIT_WAIT", "30.0"))
NEWS_SLEEP_SECONDS = float(os.environ.get("NEWS_SLEEP_SECONDS", "1.0"))
NEWS_LOOKBACK_HOURS = int(os.environ.get("NEWS_LOOKBACK_HOURS", "72"))
NEWS_MAX_KEYWORDS_PER_CCY = int(os.environ.get("NEWS_MAX_KEYWORDS", "2"))
TEST_MODE = os.environ.get("TEST_MODE", "False").lower() in ("1", "true", "yes")

# Contract size in base units per 1.0 lot. Use 1000 for a cent account if your broker does.
LOT_SIZE_UNITS = int(os.environ.get("CONTRACT_SIZE", "100000"))

# Latest closed M5 candle older than this means the market is closed or the feed is stale.
STALE_MINUTES = float(os.environ.get("STALE_MINUTES", "45"))
# Round-trip cost (spread + slippage) subtracted from each trade in the D1 baseline backtest.
BACKTEST_COST_PCT = float(os.environ.get("BACKTEST_COST_PCT", "0.0001"))

# Strategy tuning constants (kept in one place so they can be backtested and adjusted).
SWEEP_LOOKBACK = 20
SWEEP_SCAN_CANDLES = 24
SWEEP_MIN_ATR_FRAC = 0.10   # minimum wick penetration beyond the prior range, in H1 ATR
MAX_CHOCH_AGE = 12          # CHOCH break must be within this many H1 candles of now
ZONE_ATR_MULT = 1.5         # "nearby" zone distance, in H1 ATR
FVG_MIN_ATR_FRAC = 0.10     # ignore fair value gaps smaller than this fraction of ATR
CONFIRM_LOOKBACK = {"M30": 2, "M5": 6}  # how many recent closed candles may hold the engulfing

# Timeframe history sizes. Enough candles for indicators and recent structure checks.
TIMEFRAMES = {
    "D1": ("1day", 500),
    "H4": ("4h", 220),
    "H1": ("1h", 260),
    "M30": ("30min", 180),
    "M5": ("5min", 180),
}
INTERVAL_MINUTES = {"5min": 5, "30min": 30, "1h": 60, "4h": 240, "1day": 1440}

CURRENCY_NEWS_KEYWORDS = {
    "EUR": ["euro", "European Central Bank"],
    "USD": ["US dollar", "Federal Reserve"],
    "GBP": ["British pound", "Bank of England"],
    "JPY": ["Japanese yen", "Bank of Japan"],
    "CHF": ["Swiss franc", "Swiss National Bank"],
    "AUD": ["Australian dollar", "Reserve Bank of Australia"],
    "CAD": ["Canadian dollar", "Bank of Canada"],
    "XAU": ["gold price", "gold futures"],
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
vader = SentimentIntensityAnalyzer()
_news_client = None
_currency_news_cache = {}


def validate_config():
    """Validate secrets and numeric settings. Called from main(), not at import time."""
    missing = [name for name, value in {
        "TD_API_KEY": TD_API_KEY,
        "NEWSAPI_KEY": NEWSAPI_KEY,
        "FOREX_FROM_EMAIL": FROM_EMAIL,
        "FOREX_APP_PASSWORD": APP_PASSWORD,
        "FOREX_TO_EMAILS": TO_EMAILS,
    }.items() if not value]
    if missing:
        raise ValueError("Missing required GitHub Secrets/environment variables: " + ", ".join(missing))
    if FIXED_LOT <= 0:
        raise ValueError("FIXED_LOT must be positive.")
    if STOP_ATR_MULT <= 0 or TARGET_RR <= 0:
        raise ValueError("STOP_ATR_MULT and TARGET_RR must be positive.")
    if LOT_SIZE_UNITS <= 0:
        raise ValueError("CONTRACT_SIZE must be positive.")


def get_news_client():
    global _news_client
    if _news_client is None and NEWSAPI_KEY:
        _news_client = NewsApiClient(api_key=NEWSAPI_KEY)
    return _news_client


def redact(value):
    """Return text with any secret value masked, so keys never reach logs or the email."""
    text = str(value)
    for secret in (TD_API_KEY, NEWSAPI_KEY, APP_PASSWORD):
        if secret:
            text = text.replace(secret, "***")
    return text


# ---------------- DATA FETCHING ----------------
def td_time_series(symbol: str, interval: str, outputsize: int):
    """Fetch candles. The API key goes in a header so it never appears in a URL or exception text."""
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "format": "JSON",
        "timezone": "UTC",
    }
    headers = {"Authorization": f"apikey {TD_API_KEY}"}
    last_error = {"kind": "other", "error": "no attempt made"}
    for attempt in range(TD_MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=25)
        except Exception as exc:
            return None, {"kind": "network", "error": redact(exc)}
        try:
            payload = response.json()
        except ValueError:
            payload = {"body": response.text[:300]}
        code = payload.get("code") if isinstance(payload, dict) else None

        if response.status_code == 429 or code == 429:
            last_error = {"kind": "rate_limit", "http_status": response.status_code,
                          "response": redact(payload)}
            if attempt < TD_MAX_RETRIES:
                wait = TD_RATE_LIMIT_WAIT * (attempt + 1)
                logging.warning("Twelve Data rate limit for %s %s; waiting %.0fs", symbol, interval, wait)
                time.sleep(wait)
                continue
            return None, last_error

        if isinstance(payload, dict) and isinstance(payload.get("values"), list):
            return payload["values"], None

        message = str(payload.get("message", "")).lower() if isinstance(payload, dict) else ""
        kind = "symbol" if ("symbol" in message or code == 404) else "other"
        return None, {"kind": kind, "http_status": response.status_code, "response": redact(payload)}
    return None, last_error


def fetch_timeframe(base: str, quote: str, interval: str, outputsize: int):
    symbol = f"{base}/{quote}"
    values, error = td_time_series(symbol, interval, outputsize)
    time.sleep(TD_SLEEP_SECONDS)
    # Only try the compact symbol form when the API says the symbol itself is the problem.
    if values is None and error and error.get("kind") == "symbol":
        retry_values, _ = td_time_series(f"{base}{quote}", interval, outputsize)
        time.sleep(TD_SLEEP_SECONDS)
        if retry_values is not None:
            values = retry_values
    if values is None:
        return None, error
    df = values_to_df(values)
    if df.empty:
        return None, {"error": "API returned no usable OHLC candles", "symbol": symbol, "interval": interval}
    return drop_incomplete_latest_candle(df, interval), None


def values_to_df(values):
    rows = []
    skipped = 0
    for item in values or []:
        try:
            stamp = item.get("datetime")
            if stamp is None:
                skipped += 1
                continue
            date = pd.to_datetime(stamp, utc=True, errors="coerce")
            if pd.isna(date):
                skipped += 1
                continue
            o, h, l, c = (float(item["open"]), float(item["high"]),
                          float(item["low"]), float(item["close"]))
            if not all(np.isfinite(v) for v in (o, h, l, c)):
                skipped += 1
                continue
            rows.append({"date": date, "open": o, "high": h, "low": l, "close": c})
        except (TypeError, ValueError, KeyError, AttributeError):
            skipped += 1
    if skipped:
        logging.warning("Skipped %d unusable candle rows", skipped)
    if not rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close"])
    # keep="last": if the provider revises a candle, use the newest version.
    return (pd.DataFrame(rows).sort_values("date")
            .drop_duplicates("date", keep="last").reset_index(drop=True))


def drop_incomplete_latest_candle(df, interval):
    """Avoid using a still-forming latest candle when its timestamp shows it is incomplete."""
    minutes = INTERVAL_MINUTES.get(interval)
    if minutes is None:
        logging.warning("Unknown interval %s: cannot check for an incomplete latest candle", interval)
        return df
    if len(df) < 3:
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
    close = df["close"]
    df["EMA9"] = close.ewm(span=9, adjust=False).mean()
    df["EMA21"] = close.ewm(span=21, adjust=False).mean()
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # Wilder-smoothed RSI and ATR (matches TradingView / MT5 conventions).
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    # No losses in the window: RSI is 100 (or 50 if there were no gains either), never NaN.
    rsi = np.where(avg_loss == 0, np.where(avg_gain == 0, 50.0, 100.0), rsi)
    df["RSI"] = pd.Series(rsi, index=df.index)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - close.shift()).abs(),
        (df["low"] - close.shift()).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    return df


def pivot_points(df, left=2, right=2):
    """Confirmed swing highs/lows. Equal highs/lows count (the first one is the pivot)."""
    highs, lows = [], []
    n = len(df)
    if n < left + right + 3:
        return highs, lows
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    for i in range(left, n - right):
        if h[i] > h[i - left:i].max() and h[i] >= h[i + 1:i + right + 1].max():
            highs.append((i, float(h[i])))
        if l[i] < l[i - left:i].min() and l[i] <= l[i + 1:i + right + 1].min():
            lows.append((i, float(l[i])))
    return highs, lows


def market_direction(df, tf_name="H4"):
    """Trend call from EMA alignment plus swing structure (both HH and HL, or both LH and LL)."""
    if len(df) < 60:
        return "UNKNOWN", f"Not enough candles for {tf_name} trend"
    d = add_indicators(df)
    last = d.iloc[-1]
    highs, lows = pivot_points(d.tail(100).reset_index(drop=True))
    higher_highs = higher_lows = lower_highs = lower_lows = False
    if len(highs) >= 2 and len(lows) >= 2:
        higher_highs = highs[-1][1] > highs[-2][1]
        lower_highs = highs[-1][1] < highs[-2][1]
        higher_lows = lows[-1][1] > lows[-2][1]
        lower_lows = lows[-1][1] < lows[-2][1]
    bullish = (last["EMA20"] > last["EMA50"] and last["close"] > last["EMA20"]
               and higher_highs and higher_lows)
    bearish = (last["EMA20"] < last["EMA50"] and last["close"] < last["EMA20"]
               and lower_highs and lower_lows)
    if bullish:
        return "BULLISH", f"{tf_name}: EMA20 above EMA50; price above EMA20; higher high and higher low"
    if bearish:
        return "BEARISH", f"{tf_name}: EMA20 below EMA50; price below EMA20; lower high and lower low"
    return "RANGING/UNCLEAR", f"{tf_name} trend and structure are not sufficiently aligned"


def find_recent_fvg(df, lookback=35, atr=None, direction=None, min_index=None):
    """Newest unfilled three-candle fair value gap.

    Gaps smaller than FVG_MIN_ATR_FRAC * ATR are ignored, fully filled gaps are skipped,
    and the search can be limited to a direction and to gaps formed at/after min_index.
    """
    n = len(df)
    if n < 3:
        return None
    hi = df["high"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    start = max(2, n - lookback)
    if min_index is not None:
        start = max(start, min_index)
    min_size = (atr * FVG_MIN_ATR_FRAC) if atr else 0.0
    for i in range(n - 1, start - 1, -1):
        if direction in (None, "BULLISH") and lo[i] > hi[i - 2]:
            gap_low, gap_high = float(hi[i - 2]), float(lo[i])
            filled = i < n - 1 and lo[i + 1:].min() <= gap_low
            if gap_high - gap_low >= min_size and not filled:
                return {"direction": "BULLISH", "low": gap_low, "high": gap_high, "index": i}
        if direction in (None, "BEARISH") and hi[i] < lo[i - 2]:
            gap_low, gap_high = float(hi[i]), float(lo[i - 2])
            filled = i < n - 1 and hi[i + 1:].max() >= gap_high
            if gap_high - gap_low >= min_size and not filled:
                return {"direction": "BEARISH", "low": gap_low, "high": gap_high, "index": i}
    return None


def _assess_sweep(d, sweep, atr):
    """Evaluate one liquidity sweep: CHOCH (recent, not invalidated) and nearby aligned zone."""
    n = len(d)
    idx, direction = sweep["index"], sweep["direction"]
    closes = d["close"].to_numpy(dtype=float)
    current_price = float(closes[-1])
    sweep_text = (
        f"{direction} liquidity sweep at H1 candle {idx}; "
        f"price swept {sweep['level']:.5f} and closed back through the level"
    )

    pre_sweep = d.iloc[:idx].reset_index(drop=True)
    swing_highs, swing_lows = pivot_points(pre_sweep)
    post = d.iloc[idx + 1:]
    post_closes = closes[idx + 1:]

    # The setup is dead if price later trades beyond the sweep extreme.
    invalidated = False
    if not post.empty:
        if direction == "BULLISH":
            invalidated = float(post["low"].min()) < sweep["extreme"]
        else:
            invalidated = float(post["high"].max()) > sweep["extreme"]

    choch = False
    choch_level = None
    broke = None
    word = side = ""
    if direction == "BULLISH" and swing_highs and not post.empty:
        choch_level = float(swing_highs[-1][1])
        broke = np.flatnonzero(post_closes > choch_level)
        word, side = "Bullish", "above"
    elif direction == "BEARISH" and swing_lows and not post.empty:
        choch_level = float(swing_lows[-1][1])
        broke = np.flatnonzero(post_closes < choch_level)
        word, side = "Bearish", "below"

    if choch_level is None:
        choch_text = "No suitable confirmed swing point after the sweep"
    elif broke is not None and broke.size:
        age = (n - 1) - (idx + 1 + int(broke[0]))
        if invalidated:
            choch_text = (f"{word} CHOCH level {choch_level:.5f} was broken, but price later "
                          f"traded beyond the sweep extreme, so the setup is invalidated")
        elif age > MAX_CHOCH_AGE:
            choch_text = (f"{word} CHOCH broke {side} {choch_level:.5f} {age} H1 candles ago; "
                          f"too old to act on")
        else:
            choch = True
            choch_text = (f"{word} CHOCH after sweep: H1 close broke {side} {choch_level:.5f} "
                          f"({age} candles ago)")
    else:
        choch_text = (f"No {word.lower()} CHOCH after sweep; waiting for a close {side} {choch_level:.5f}")

    # Zone context: an unfilled aligned FVG formed since the sweep, or a nearby swing/sweep extreme.
    fvg = find_recent_fvg(d, atr=atr, direction=direction, min_index=idx)
    structure = d.iloc[:-2].tail(100).reset_index(drop=True)
    recent_highs, recent_lows = pivot_points(structure)
    recent_high = float(recent_highs[-1][1]) if recent_highs else None
    recent_low = float(recent_lows[-1][1]) if recent_lows else None
    low_refs = [r for r in (recent_low, sweep["extreme"] if direction == "BULLISH" else None) if r is not None]
    high_refs = [r for r in (recent_high, sweep["extreme"] if direction == "BEARISH" else None) if r is not None]
    demand_near = any(abs(current_price - r) <= atr * ZONE_ATR_MULT for r in low_refs)
    supply_near = any(abs(current_price - r) <= atr * ZONE_ATR_MULT for r in high_refs)
    fvg_near = bool(fvg and fvg["low"] - atr * 0.75 <= current_price <= fvg["high"] + atr * 0.75)
    bullish_zone = demand_near or fvg_near
    bearish_zone = supply_near or fvg_near
    zone_confirmed = bullish_zone if direction == "BULLISH" else bearish_zone

    zone_parts = []
    if fvg:
        zone_parts.append(
            f"{fvg['direction']} FVG {fvg['low']:.5f}-{fvg['high']:.5f}"
            + (" (price nearby)" if fvg_near else " (not near current price)")
        )
    else:
        zone_parts.append(f"No unfilled aligned FVG since the sweep")
    if demand_near:
        zone_parts.append("price near approximate demand/swing low or sweep low")
    if supply_near:
        zone_parts.append("price near approximate supply/swing high or sweep high")
    if not demand_near and not supply_near:
        zone_parts.append("price not near the latest approximate swing zone")
    zone_text = "; ".join(zone_parts)

    base = {
        "candidate_direction": direction,
        "sweep": sweep_text, "choch": choch_text, "zone": zone_text, "fvg": fvg,
        "sweep_extreme": float(sweep["extreme"]), "sweep_index": idx,
    }
    if invalidated and not choch:
        return {**base, "direction": None, "choch_confirmed": False, "zone_confirmed": bool(zone_confirmed),
                "reason": f"H1 {direction.lower()} sweep invalidated: price later traded beyond the sweep extreme"}
    if choch and zone_confirmed:
        label = "demand" if direction == "BULLISH" else "supply"
        return {**base, "direction": direction, "choch_confirmed": True, "zone_confirmed": True,
                "reason": f"H1 {direction.lower()} sweep followed by {direction.lower()} CHOCH "
                          f"and nearby {label}/FVG context"}
    missing = []
    if not choch:
        missing.append("CHOCH")
    if not zone_confirmed:
        missing.append("aligned nearby zone/FVG")
    return {**base, "direction": None, "choch_confirmed": bool(choch), "zone_confirmed": bool(zone_confirmed),
            "reason": "H1 partial " + direction.lower() + " setup; still waiting for " + " and ".join(missing)}


def detect_h1_setup(df):
    """Detect a recent H1 sweep, post-sweep CHOCH and nearby zone context.

    Every recent sweep is assessed (newest first); the first fully confirmed one is returned,
    otherwise the newest sweep is returned as a partial setup. WATCHLIST candidates are
    informational only and never create trade levels.
    """
    empty = {
        "direction": None, "candidate_direction": None,
        "choch_confirmed": False, "zone_confirmed": False,
        "reason": "Not enough H1 candles", "sweep": "None",
        "choch": "None", "zone": "None", "fvg": None,
        "sweep_extreme": None, "sweep_index": None,
    }
    if len(df) < 60:
        return empty

    d = add_indicators(df).reset_index(drop=True)
    last = d.iloc[-1]
    atr = float(last["ATR14"]) if pd.notna(last["ATR14"]) else 0.0
    if atr <= 0:
        return {**empty, "reason": "H1 ATR is unavailable"}

    highs = d["high"].to_numpy(dtype=float)
    lows = d["low"].to_numpy(dtype=float)
    closes = d["close"].to_numpy(dtype=float)
    atr_arr = d["ATR14"].to_numpy(dtype=float)

    candidates = []
    ambiguous = 0
    start = max(20, len(d) - SWEEP_SCAN_CANDLES)
    for i in range(start, len(d)):
        lo_i = max(0, i - SWEEP_LOOKBACK)
        if i - lo_i < 10:
            continue
        prior_high = float(highs[lo_i:i].max())
        prior_low = float(lows[lo_i:i].min())
        atr_i = float(atr_arr[i]) if np.isfinite(atr_arr[i]) and atr_arr[i] > 0 else atr
        min_pen = atr_i * SWEEP_MIN_ATR_FRAC
        bull = (prior_low - lows[i] >= min_pen) and closes[i] > prior_low
        bear = (highs[i] - prior_high >= min_pen) and closes[i] < prior_high
        if bull and bear:
            ambiguous += 1  # outside bar swept both sides: direction is unclear, skip it
        elif bull:
            candidates.append({"direction": "BULLISH", "index": i, "level": prior_low,
                               "extreme": float(lows[i])})
        elif bear:
            candidates.append({"direction": "BEARISH", "index": i, "level": prior_high,
                               "extreme": float(highs[i])})

    if not candidates:
        fvg = find_recent_fvg(d, atr=atr)
        fvg_text = (f"{fvg['direction']} FVG {fvg['low']:.5f}-{fvg['high']:.5f}"
                    if fvg else "No recent unfilled FVG detected")
        note = f" ({ambiguous} outside bar(s) ignored)" if ambiguous else ""
        return {
            **empty,
            "reason": "No clear H1 liquidity sweep in the recent 24-candle scan" + note,
            "sweep": "No unambiguous liquidity sweep in the recent H1 candles" + note,
            "choch": "No CHOCH assessed because no clear sweep was found",
            "zone": fvg_text, "fvg": fvg,
        }

    ordered = sorted(candidates, key=lambda c: c["index"], reverse=True)[:6]
    first = None
    for sweep in ordered:
        assessed = _assess_sweep(d, sweep, atr)
        if first is None:
            first = assessed
        if assessed["direction"] is not None:
            return assessed
    return first


def detect_h1_advanced_setups(df, lookback=36):
    """Detect continuation (BOS + hold + SBR/RBS retest) and supporting reversal context on H1.

    Rule-based approximations, not order-flow data. A breakout that later closes back through
    its level is treated as failed, and no continuation direction is reported for it.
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
    n = len(d)
    opens = d["open"].to_numpy(dtype=float)
    highs = d["high"].to_numpy(dtype=float)
    lows = d["low"].to_numpy(dtype=float)
    closes = d["close"].to_numpy(dtype=float)
    atr_series = add_indicators(d)["ATR14"]
    atr = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else 0.0

    candidates = []
    for i in range(max(20, n - lookback), n):
        lo_i = max(0, i - 20)
        if i - lo_i < 15:
            continue
        prior_high = float(highs[lo_i:i].max())
        prior_low = float(lows[lo_i:i].min())
        if closes[i] > prior_high and closes[i - 1] <= prior_high:
            candidates.append({"direction": "BULLISH", "index": i, "level": prior_high})
        elif closes[i] < prior_low and closes[i - 1] >= prior_low:
            candidates.append({"direction": "BEARISH", "index": i, "level": prior_low})

    if candidates:
        br = candidates[-1]
        direction, idx, level = br["direction"], br["index"], br["level"]
        bullish = direction == "BULLISH"
        after = closes[idx + 1:]
        broken_back = bool(after.size and ((after <= level).any() if bullish else (after >= level).any()))

        if broken_back:
            result["bos"] = (f"{direction} BOS at {level:.5f} failed: a later H1 close "
                             f"returned through the level")
            result["liquidity_run"] = "Breakout failed (price closed back through the level)"
        else:
            result["continuation_direction"] = direction
            result["continuation_level"] = level
            result["bos"] = f"{direction} BOS: H1 candle closed beyond {level:.5f}"
            body = abs(closes[idx] - opens[idx])
            candle_range = max(highs[idx] - lows[idx], 1e-12)
            strong_body = body / candle_range >= 0.25
            held = bool(after.size) and strong_body
            if held:
                result["liquidity_run"] = (
                    f"Possible {direction.lower()} liquidity run: breakout held beyond {level:.5f}")
            else:
                result["liquidity_run"] = (
                    f"{direction} breakout at {level:.5f}, but follow-through is not yet convincing")

            tolerance = max(atr * 0.20, abs(level) * 0.00005)
            retested = False
            label = "RBS" if bullish else "SBR"
            for j in range(idx + 1, n):
                if bullish:
                    touched = lows[j] <= level + tolerance
                    held_side = closes[j] > level
                else:
                    touched = highs[j] >= level - tolerance
                    held_side = closes[j] < level
                if touched and held_side:
                    retested = True
                    break
            if retested:
                result["retest"] = f"{label} confirmed: breakout level {level:.5f} was retested and held"
                result["continuation_confirmed"] = bool(held)
            else:
                result["retest"] = f"Waiting for a valid {label} retest of {level:.5f}"

    # Fakeout: a recent wick pierces a prior range boundary but closes back inside.
    # Overlaps conceptually with a liquidity sweep, so it is diagnostic only.
    fakeouts = []
    for i in range(max(20, n - 12), n):
        lo_i = max(0, i - 20)
        if i - lo_i < 10:
            continue
        ph, pl = float(highs[lo_i:i].max()), float(lows[lo_i:i].min())
        if highs[i] > ph and closes[i] < ph:
            fakeouts.append(f"Bearish upside fakeout above {ph:.5f}, close returned below")
        if lows[i] < pl and closes[i] > pl:
            fakeouts.append(f"Bullish downside fakeout below {pl:.5f}, close returned above")
    if fakeouts:
        result["fakeout"] = fakeouts[-1]

    # Conservative QML heuristic from alternating confirmed pivots.
    p_highs, p_lows = pivot_points(d.tail(100).reset_index(drop=True))
    pivots = [(i, "H", p) for i, p in p_highs] + [(i, "L", p) for i, p in p_lows]
    pivots.sort(key=lambda x: x[0])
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
            if vals[2] > vals[0] and vals[3] < vals[1] and vals[4] < vals[2]:
                result["qml_direction"] = "BEARISH"
                result["qml"] = "Potential bearish QML structure; require rejection/CHOCH confirmation"
        elif types == "LHLHL":
            if vals[2] < vals[0] and vals[3] > vals[1] and vals[4] > vals[2]:
                result["qml_direction"] = "BULLISH"
                result["qml"] = "Potential bullish QML structure; require rejection/CHOCH confirmation"
    return result


def is_bullish_engulfing(df, i=None):
    i = len(df) - 1 if i is None else i
    if i < 1 or i >= len(df):
        return False
    prev, cur = df.iloc[i - 1], df.iloc[i]
    return bool(prev["close"] < prev["open"] and cur["close"] > cur["open"]
                and cur["open"] <= prev["close"] and cur["close"] >= prev["open"])


def is_bearish_engulfing(df, i=None):
    i = len(df) - 1 if i is None else i
    if i < 1 or i >= len(df):
        return False
    prev, cur = df.iloc[i - 1], df.iloc[i]
    return bool(prev["close"] > prev["open"] and cur["close"] < cur["open"]
                and cur["open"] >= prev["close"] and cur["close"] <= prev["open"])


def lower_timeframe_confirmation(m30, m5, direction):
    """Look for an engulfing candle among the last few closed M30 / M5 candles.

    The entry price is the latest M5 close, not the close of the (possibly older)
    engulfing candle, so the plan reflects the price you would actually get now.
    """
    for name, frame in (("M30", m30), ("M5", m5)):
        if frame is None or len(frame) < 3:
            continue
        n = len(frame)
        for back in range(CONFIRM_LOOKBACK[name]):
            i = n - 1 - back
            if i < 1:
                break
            hit = (is_bullish_engulfing(frame, i) if direction == "BULLISH"
                   else is_bearish_engulfing(frame, i))
            if hit:
                ago = "latest candle" if back == 0 else f"{back} candle(s) ago"
                entry_frame = m5 if (m5 is not None and len(m5)) else frame
                return (True,
                        f"{direction.title()} engulfing candle on {name} ({ago})",
                        float(entry_frame.iloc[-1]["close"]))
    return False, "No matching engulfing confirmation on M30 or M5", None


# ---------------- D1 BACKGROUND SCORE & LEGACY BACKTEST ----------------
def compute_daily_indicators(df):
    """Daily indicator set (shared with add_indicators) plus a 50-period moving average."""
    d = add_indicators(df)
    d["MA50"] = d["close"].rolling(50, min_periods=50).mean()
    return d


def score_daily_row(row):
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
            else:
                reasons.append(f"RSI{row['RSI']:.1f}(weak)")
        if pd.notna(row.get("MA50")):
            if row["close"] > row["MA50"]:
                score += 1
                reasons.append("Price>50MA")
            else:
                reasons.append("Price<50MA")
        label = "BUY" if score >= 3 else ("SELL" if score <= 1 else "HOLD")
        return label, score, reasons
    except Exception as exc:
        return "HOLD", 0, [f"daily scoring error: {exc}"]


def backtest_daily_baseline(df):
    """One-day baseline of the legacy D1 score. NOT a backtest of the multi-timeframe strategy.

    If TP and SL are both touched in one daily candle, assume SL first because OHLC candles
    do not reveal which level was hit first. A round-trip cost (BACKTEST_COST_PCT) is
    subtracted from each trade. Returns assume a full-size position, not risk-based sizing.
    """
    d = compute_daily_indicators(df).reset_index(drop=True)
    trades = []
    for i in range(50, len(d) - 1):
        row = d.iloc[i]
        label, score, reasons = score_daily_row(row)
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
        gross = (exit_price - entry) / entry if label == "BUY" else (entry - exit_price) / entry
        ret = gross - BACKTEST_COST_PCT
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
        "sample_trades": trades[-5:],  # most recent trades
    }


def log_backtest_trade(path, pair, trade):
    """Append a sample trade, skipping ones already in the file (no duplicate rows per run)."""
    fields = ["date", "pair", "signal", "score", "reasons", "entry", "stop",
              "target", "exit", "exit_reason", "return"]
    key = (str(trade.get("date", "")), pair, str(trade.get("label", "")))
    new_file = not os.path.exists(path)
    try:
        if not new_file:
            with open(path, "r", newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if (row.get("date"), row.get("pair"), row.get("signal")) == key:
                        return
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
def trade_levels(price, atr, direction, structure_level=None, buffer_atr=0.25):
    """Entry/stop/target. Uses a structure-based stop when it is a sensible size, else ATR.

    Returns (entry, stop, target, stop_description). The structure stop sits beyond
    structure_level (sweep extreme or broken level) plus a buffer, and is only used when
    its distance is between 0.5 and 3 ATR.
    """
    if direction not in ("BUY", "SELL"):
        return None, None, None, "none"
    if atr is None or not np.isfinite(atr) or atr <= 0:
        return None, None, None, "none"
    distance = atr * STOP_ATR_MULT
    mode = f"H1 ATR x {STOP_ATR_MULT}"
    if structure_level is not None:
        if direction == "BUY":
            struct_dist = price - (structure_level - buffer_atr * atr)
        else:
            struct_dist = (structure_level + buffer_atr * atr) - price
        if 0.5 * atr <= struct_dist <= 3.0 * atr:
            distance = struct_dist
            mode = f"beyond structure level {structure_level:.5f} (+{buffer_atr} ATR buffer)"
    if direction == "BUY":
        return float(price), float(price - distance), float(price + distance * TARGET_RR), mode
    return float(price), float(price + distance), float(price - distance * TARGET_RR), mode


def quote_to_usd_rate(base, quote, frames, fetcher=None):
    """USD value of one unit of the quote currency, or None if it cannot be determined."""
    if quote == "USD":
        return 1.0
    if base == "USD":
        ref = frames.get("M5")
        if ref is None or ref.empty:
            ref = frames.get("D1")
        if ref is not None and not ref.empty:
            market_price = float(ref.iloc[-1]["close"])
            return (1.0 / market_price) if market_price > 0 else None
    if fetcher is not None:
        values, error = fetcher(quote, "USD", "1day", 5)
        if values is not None and not values.empty:
            rate = float(values.iloc[-1]["close"])
            return rate if rate > 0 else None
        logging.warning("Could not convert %s to USD for lot sizing: %s", quote, redact(error))
    return None


def fixed_lot_risk(entry, stop, conversion_rate):
    """Estimated USD loss if the stop is hit at FIXED_LOT, or None if it cannot be computed."""
    distance = abs(entry - stop)
    if distance <= 0 or conversion_rate is None or conversion_rate <= 0:
        return None
    return FIXED_LOT * LOT_SIZE_UNITS * distance * conversion_rate


# ---------------- NEWS SENTIMENT ----------------
def fetch_news_for_keyword(keyword, hours=72, page_size=5):
    client = get_news_client()
    if client is None:
        return None, []
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        start = end - timedelta(hours=hours)
        response = client.get_everything(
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
        logging.warning("NewsAPI issue for %s: %s", keyword, redact(exc))
        return None, []


def currency_sentiment(currency):
    """Average headline sentiment for ONE currency (cached per run, so USD is queried once)."""
    if currency in _currency_news_cache:
        return _currency_news_cache[currency]
    scores, headlines, seen = [], [], set()
    keywords = CURRENCY_NEWS_KEYWORDS.get(currency, [currency])[:NEWS_MAX_KEYWORDS_PER_CCY]
    for keyword in keywords:
        average, articles = fetch_news_for_keyword(keyword, hours=NEWS_LOOKBACK_HOURS, page_size=6)
        if get_news_client() is not None:
            time.sleep(NEWS_SLEEP_SECONDS)
        if average is not None:
            scores.append(average)
        for title, compound, url in articles:
            if url and url in seen:
                continue
            if url:
                seen.add(url)
            headlines.append((f"[{currency}] {title}", compound, url))
    result = ((sum(scores) / len(scores)) if scores else None, headlines[:6])
    _currency_news_cache[currency] = result
    return result


def aggregate_pair_sentiment(base, quote):
    """Pair-aware sentiment: positive base-currency news minus positive quote-currency news.

    A currency with no news counts as neutral (0). Returns (score or None, headlines).
    """
    base_score, base_heads = currency_sentiment(base)
    quote_score, quote_heads = currency_sentiment(quote)
    if base_score is None and quote_score is None:
        return None, []
    overall = (base_score or 0.0) - (quote_score or 0.0)
    return overall, (base_heads[:4] + quote_heads[:4])


def sentiment_label(score):
    if score is None:
        return "No relevant news data"
    if score >= 0.2:
        return f"Bullish for the pair ({score:+.2f})"
    if score <= -0.2:
        return f"Bearish for the pair ({score:+.2f})"
    return f"Neutral ({score:+.2f})"


# ---------------- DECISION LOGIC & FULL ANALYSIS ----------------
def analyze_frames(pair_name, base, quote, frames, news=(None, []), now=None, rate_fetcher=None):
    """Pure analysis of already-fetched candles (no API calls unless rate_fetcher is given).

    Because it needs no network, this is the function to walk forward over historical data
    when backtesting the real H4/H1/M30/M5 strategy.
    """
    now = now if now is not None else pd.Timestamp.now(tz="UTC")

    h4_direction, h4_reason = market_direction(frames["H4"], "H4")
    h1 = detect_h1_setup(frames["H1"])
    advanced = detect_h1_advanced_setups(frames["H1"])

    # Reversal and continuation are separate pathways. If both exist, prefer the one that
    # agrees with H4; otherwise reversal is listed first.
    options = []
    if h1.get("direction"):
        options.append(("REVERSAL", h1["direction"]))
    if advanced.get("continuation_confirmed") and advanced.get("continuation_direction"):
        options.append(("CONTINUATION", advanced["continuation_direction"]))
    setup_type, confirmation_direction = "NONE", None
    if options:
        aligned = [o for o in options if o[1] == h4_direction]
        setup_type, confirmation_direction = (aligned or options)[0]

    confirmed, confirmation_text, confirmation_entry = (False, "H1 setup not present", None)
    if confirmation_direction:
        confirmed, confirmation_text, confirmation_entry = lower_timeframe_confirmation(
            frames["M30"], frames["M5"], confirmation_direction
        )

    decision = "HOLD"
    decision_reason = "No sufficiently developed setup yet; continue monitoring."
    candidate_direction = h1.get("candidate_direction")
    cont_dir = advanced.get("continuation_direction")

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
        if (setup_type == "REVERSAL" and h1.get("choch_confirmed") and h1.get("zone_confirmed")
                and advanced.get("qml_direction") == confirmation_direction):
            decision = "BUY" if confirmation_direction == "BULLISH" else "SELL"
            decision_reason = (
                "Countertrend reversal: sweep + CHOCH + aligned zone + matching QML "
                "+ M30/M5 confirmation. Demo validation is especially important."
            )
        else:
            decision = "WATCHLIST"
            decision_reason = ("Setup conflicts with H4; wait for stronger countertrend "
                               "evidence including matching QML.")
    elif confirmation_direction and h4_direction == confirmation_direction and not confirmed:
        decision = "WATCHLIST"
        decision_reason = "H4 and H1 setup align; wait for a matching M30/M5 engulfing confirmation."
    elif cont_dir is not None and cont_dir == h4_direction and not advanced.get("continuation_confirmed"):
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
    elif not h1["direction"] and not candidate_direction:
        decision_reason = "No recent H1 liquidity sweep candidate; continue monitoring."
    elif not h1["direction"]:
        decision_reason = "H1 has a partial setup, but it does not yet align with H4 or lacks enough confirmation."

    # Data freshness: a stale latest M5 candle means the market is closed (weekend/holiday)
    # or the feed is behind. Never emit a trade or watchlist signal from stale data.
    latest_m5 = frames["M5"].iloc[-1]["date"]
    data_age_min = (now - (latest_m5 + pd.Timedelta(minutes=5))).total_seconds() / 60.0
    if data_age_min > STALE_MINUTES:
        stale_note = (f"Market data is stale (latest closed M5 candle is {data_age_min:.0f} min old); "
                      f"the market is probably closed. ")
        decision_reason = stale_note + (f"Underlying reading: {decision} - {decision_reason}"
                                        if decision != "HOLD" else decision_reason)
        decision = "HOLD"

    # D1 score and baseline backtest: background context only.
    d1_score = {"label": "Unavailable", "score": 0, "reasons": [], "stats": {"trades": 0}}
    d1_context = "Unavailable"
    if "D1" in frames and len(frames["D1"]) >= 60:
        d1_indicators = compute_daily_indicators(frames["D1"])
        d1_label, d1_points, d1_reasons = score_daily_row(d1_indicators.iloc[-1])
        d1_score = {
            "label": d1_label, "score": d1_points, "reasons": d1_reasons,
            "stats": backtest_daily_baseline(frames["D1"])
        }
        d1_direction, d1_reason = market_direction(frames["D1"], "D1")
        d1_context = f"{d1_direction} — {d1_reason}"

    # Trade levels use H1 ATR, and only exist when the final decision is BUY/SELL.
    h1_indicators = add_indicators(frames["H1"])
    latest_h1 = h1_indicators.iloc[-1]
    h1_atr = float(latest_h1["ATR14"]) if pd.notna(latest_h1["ATR14"]) else None
    entry = stop = target = None
    stop_mode = "none"
    lots, units, lot_risk = 0.0, 0, None
    if decision in ("BUY", "SELL"):
        if setup_type == "REVERSAL":
            structure_level, buffer_atr = h1.get("sweep_extreme"), 0.25
        else:
            structure_level, buffer_atr = advanced.get("continuation_level"), 0.5
        price_for_entry = (confirmation_entry if confirmation_entry is not None
                           else float(frames["M5"].iloc[-1]["close"]))
        entry, stop, target, stop_mode = trade_levels(
            price_for_entry, h1_atr, decision, structure_level, buffer_atr
        )
        if entry is not None:
            lots = FIXED_LOT
            units = int(round(FIXED_LOT * LOT_SIZE_UNITS))
            if base != "XAU":  # gold contract size varies by broker, so no dollar estimate
                conversion = quote_to_usd_rate(base, quote, frames, rate_fetcher)
                lot_risk = fixed_lot_risk(entry, stop, conversion)
        else:
            decision = "HOLD"
            decision_reason = "Entry signal found, but H1 ATR is unavailable; no trade levels generated."

    return {
        "pair": pair_name,
        "price": float(frames["M5"].iloc[-1]["close"]),
        "as_of": str(frames["M5"].iloc[-1]["date"]),
        "h1_as_of": str(frames["H1"].iloc[-1]["date"]),
        "data_age_min": data_age_min,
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
        "stop_mode": stop_mode,
        "lots": lots,
        "units": units,
        "lot_risk": lot_risk,
        "news_score": news[0],
        "headlines": news[1],
        "h1_atr": h1_atr,
        "d1_score": d1_score,
    }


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
        return None, redact(
            f"{pair_name}: missing/insufficient data for {', '.join(missing_frames)}; API details: {errors}")

    news = aggregate_pair_sentiment(base, quote)
    return analyze_frames(pair_name, base, quote, frames, news=news, rate_fetcher=fetch_timeframe), None


# ---------------- REPORT / LOGGING ----------------
def log_signal(result):
    fields = ["generated_utc", "pair", "decision", "h4_direction", "h1_setup",
              "confirmation", "entry", "stop", "target", "lots", "units"]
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
                "entry": result["entry"] if result["entry"] is not None else "",
                "stop": result["stop"] if result["stop"] is not None else "",
                "target": result["target"] if result["target"] is not None else "",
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
        "WATCHLIST means a developing setup only; it is not an entry signal and has no trade levels.\n",
        "News sentiment is supporting context only and cannot create an entry by itself.\n",
        f"Position size: fixed {FIXED_LOT:.2f} lot per trade (set FIXED_LOT to change)\n",
        "=" * 65 + "\n\n",
    ]
    for pair_name, base, quote in PAIRS:
        try:
            result, error = analyze_pair(pair_name, base, quote)
            if error:
                lines.append(error + "\n\n")
                continue
            lines.append(f"{result['pair']} | price {result['price']:.5f} | latest M5 candle {result['as_of']} "
                         f"({result['data_age_min']:.0f} min ago)\n")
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
                lines.append(f"    Stop loss: {result['stop']:.5f} ({result['stop_mode']})\n")
                lines.append(f"    Take profit: {result['target']:.5f} (RR {TARGET_RR}:1)\n")
                lines.append(f"    Lot size: {result['lots']:.2f} (fixed); base units: {result['units']}\n")
                if result["pair"] == "XAU/USD":
                    lines.append("    Note: estimated loss omitted for gold because contract size varies by broker; check your MT5 symbol specification.\n")
                elif result["lot_risk"] is not None:
                    lines.append(f"    Estimated loss if stop is hit: about ${result['lot_risk']:.2f} (before spread/slippage)\n")
                else:
                    lines.append("    Note: estimated loss unavailable because USD conversion data is missing.\n")
            else:
                lines.append("  Trade plan: None — no entry levels generated for HOLD/WATCHLIST.\n")
            stats = result["d1_score"].get("stats", {})
            if stats and stats.get("trades", 0) > 0:
                lines.append("  D1 baseline backtest (NOT a backtest of the new H4/H1/M30/M5 strategy; "
                             "full-size positions, after assumed costs):\n")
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
                for title, score, url in result["headlines"][:6]:
                    lines.append(f"    - {title} (sentiment {score:+.2f}) {url}\n")
            log_signal(result)
            lines.append("\n")
        except Exception as exc:
            logging.exception("Analysis failed for %s", pair_name)
            lines.append(f"{pair_name}: analysis error — {redact(exc)}\n\n")
    lines.append("\nIMPORTANT: Signals are rule-based research suggestions, not guaranteed predictions. Test on demo and check spreads, slippage, contract size and broker minimum lot before considering any live use.\n")
    return "".join(lines)


# ---------------- EMAIL ----------------
def send_email(body):
    if TEST_MODE:
        logging.info("TEST_MODE enabled — email suppressed.")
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
        logging.error("Gmail SMTP authentication failed: %s", redact(exc))
        raise
    except Exception as exc:
        logging.error("Email delivery failed: %s", redact(exc))
        raise


def main():
    validate_config()
    report = build_report()
    print(report)
    send_email(report)


if __name__ == "__main__":
    main()
