import argparse
import csv
import json
import logging
import os
import smtplib
import sys
import time
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import numpy as np
import pandas as pd
import requests
from newsapi import NewsApiClient
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

TD_API_KEY = os.getenv("TD_API_KEY")
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
FROM_EMAIL = os.getenv("FOREX_FROM_EMAIL")
APP_PASSWORD = os.getenv("FOREX_APP_PASSWORD")
TO_EMAILS = [x.strip() for x in os.getenv("FOREX_TO_EMAILS", "").split(",") if x.strip()]

ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE", "20"))
RISK_PERCENT = float(os.getenv("RISK_PERCENT", "1"))
MIN_RR = float(os.getenv("MIN_RR", "3"))
CONTRACT_SIZE = float(os.getenv("CONTRACT_SIZE", "100000"))
MIN_LOT = float(os.getenv("MIN_LOT", "0.01"))
LOT_STEP = float(os.getenv("LOT_STEP", "0.01"))
MAX_LOT = float(os.getenv("MAX_LOT", "100"))
SIGNAL_EXPIRY_HOURS = float(os.getenv("SIGNAL_EXPIRY_HOURS", "4"))
STALE_MINUTES = float(os.getenv("STALE_MINUTES", "45"))
TD_SLEEP_SECONDS = float(os.getenv("TD_SLEEP_SECONDS", "8.5"))
TD_MAX_RETRIES = int(os.getenv("TD_MAX_RETRIES", "3"))
BACKTEST_YEARS = int(os.getenv("BACKTEST_YEARS", "2"))
BACKTEST_COST_PIPS = float(os.getenv("BACKTEST_COST_PIPS", "1.0"))
DATA_DIR = os.getenv("FOREX_DATA_DIR", "data")
SIGNAL_LOG_FILE = os.getenv("FOREX_SIGNAL_LOG_FILE", "forex_signals_log.csv")
TEST_MODE = os.getenv("TEST_MODE", "false").lower() in ("1", "true", "yes")

PAIRS = [
    ("EUR/USD", "EUR", "USD"),
    ("GBP/USD", "GBP", "USD"),
    ("USD/JPY", "USD", "JPY"),
    ("USD/CHF", "USD", "CHF"),
    ("AUD/USD", "AUD", "USD"),
    ("USD/CAD", "USD", "CAD"),
]

INTERVALS = {"M5": "5min", "M15": "15min", "H1": "1h", "H4": "4h"}
INTERVAL_MINUTES = {"5min": 5, "15min": 15, "1h": 60, "4h": 240}
NEWS_KEYWORDS = {
    "EUR": ["euro", "European Central Bank"],
    "USD": ["US dollar", "Federal Reserve"],
    "GBP": ["British pound", "Bank of England"],
    "JPY": ["Japanese yen", "Bank of Japan"],
    "CHF": ["Swiss franc", "Swiss National Bank"],
    "AUD": ["Australian dollar", "Reserve Bank of Australia"],
    "CAD": ["Canadian dollar", "Bank of Canada"],
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
session = requests.Session()
vader = SentimentIntensityAnalyzer()
news_client = NewsApiClient(api_key=NEWSAPI_KEY) if NEWSAPI_KEY else None
news_cache = {}


def validate_config(require_email=True):
    if not TD_API_KEY:
        raise ValueError("Missing TD_API_KEY.")
    if require_email:
        missing = [k for k, v in {
            "FOREX_FROM_EMAIL": FROM_EMAIL,
            "FOREX_APP_PASSWORD": APP_PASSWORD,
            "FOREX_TO_EMAILS": TO_EMAILS
        }.items() if not v]
        if missing:
            raise ValueError("Missing configuration: " + ", ".join(missing))
    if ACCOUNT_BALANCE <= 0 or not 0 < RISK_PERCENT <= 1:
        raise ValueError("ACCOUNT_BALANCE must be positive and RISK_PERCENT must be between 0 and 1.")
    if MIN_RR < 3:
        raise ValueError("MIN_RR cannot be below 3.")
    if CONTRACT_SIZE <= 0 or MIN_LOT <= 0 or LOT_STEP <= 0:
        raise ValueError("Contract size, minimum lot and lot step must be positive.")


def redact(value):
    text = str(value)
    for secret in (TD_API_KEY, NEWSAPI_KEY, APP_PASSWORD):
        if secret:
            text = text.replace(secret, "***")
    return text


def api_request(endpoint, params):
    headers = {"Authorization": f"apikey {TD_API_KEY}"}
    last_error = None
    for attempt in range(TD_MAX_RETRIES + 1):
        try:
            response = session.get(
                f"https://api.twelvedata.com/{endpoint}",
                params=params,
                headers=headers,
                timeout=35
            )
            payload = response.json()
        except Exception as exc:
            last_error = redact(exc)
            if attempt < TD_MAX_RETRIES:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"Twelve Data request failed: {last_error}") from exc
        if response.status_code == 429 or (isinstance(payload, dict) and payload.get("code") == 429):
            if attempt < TD_MAX_RETRIES:
                time.sleep(60)
                continue
            raise RuntimeError("Twelve Data rate limit reached. Try again after the quota resets.")
        if response.status_code >= 400 or (isinstance(payload, dict) and "values" not in payload and "data" not in payload):
            message = payload.get("message", payload) if isinstance(payload, dict) else payload
            raise RuntimeError("Twelve Data error: " + redact(message))
        return payload
    raise RuntimeError(f"Twelve Data request failed: {last_error}")


def parse_values(values):
    if not values:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close"])
    frame = pd.DataFrame(values)
    if "datetime" not in frame:
        raise ValueError("Twelve Data response did not contain candle timestamps.")
    frame["date"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    for col in ("open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["date", "open", "high", "low", "close"])
    frame = frame[["date", "open", "high", "low", "close"]]
    return frame.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def remove_open_candle(frame, interval):
    if frame.empty:
        return frame
    minutes = INTERVAL_MINUTES[interval]
    now = pd.Timestamp.now(tz="UTC")
    cutoff = frame.iloc[-1]["date"] + pd.Timedelta(minutes=minutes)
    if cutoff > now:
        return frame.iloc[:-1].reset_index(drop=True)
    return frame


def fetch_latest(symbol, interval, outputsize=500):
    payload = api_request("time_series", {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "format": "JSON",
        "timezone": "UTC",
        "order": "ASC"
    })
    time.sleep(TD_SLEEP_SECONDS)
    return remove_open_candle(parse_values(payload.get("values", [])), interval)


def cache_path(pair, timeframe):
    return os.path.join(DATA_DIR, pair.replace("/", "") + "_" + timeframe + ".csv")


def read_cache(pair, timeframe):
    path = cache_path(pair, timeframe)
    if not os.path.exists(path):
        return pd.DataFrame(columns=["date", "open", "high", "low", "close"])
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="coerce")
    for col in ("open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.dropna().drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def save_cache(pair, timeframe, frame):
    os.makedirs(DATA_DIR, exist_ok=True)
    frame.drop_duplicates("date", keep="last").sort_values("date").to_csv(
        cache_path(pair, timeframe), index=False
    )


def update_live_cache(pair):
    output = {}
    for label, interval in INTERVALS.items():
        fresh = fetch_latest(pair, interval, 500)
        cached = read_cache(pair, label)
        combined = pd.concat([cached, fresh], ignore_index=True)
        combined = combined.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        save_cache(pair, label, combined)
        output[label] = combined
    return output


def download_history(pair, years=2):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = cache_path(pair, "M5")
    cached = read_cache(pair, "M5")
    start = pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=years)
    now = pd.Timestamp.now(tz="UTC")
    if not cached.empty and cached["date"].min() <= start and cached["date"].max() >= now - pd.Timedelta(days=2):
        logging.info("%s historical M5 cache already covers the requested period.", pair)
        return cached[cached["date"] >= start].reset_index(drop=True)

    if not cached.empty and cached["date"].min() <= start:
        latest = fetch_latest(pair, "5min", 5000)
        cached = pd.concat([cached, latest], ignore_index=True).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        save_cache(pair, "M5", cached)
        if cached["date"].max() >= now - pd.Timedelta(days=2):
            return cached[cached["date"] >= start].reset_index(drop=True)

    end = pd.Timestamp.now(tz="UTC").floor("5min")
    chunks = [cached] if not cached.empty else []
    if not cached.empty:
        end = min(end, cached["date"].min() - pd.Timedelta(minutes=5))
    while end > start:
        payload = api_request("time_series", {
            "symbol": pair,
            "interval": "5min",
            "end_date": end.strftime("%Y-%m-%d %H:%M:%S"),
            "outputsize": 5000,
            "format": "JSON",
            "timezone": "UTC",
            "order": "DESC"
        })
        batch = parse_values(payload.get("values", []))
        time.sleep(TD_SLEEP_SECONDS)
        if batch.empty:
            break
        chunks.append(batch)
        oldest = batch["date"].min()
        logging.info("%s downloaded through %s", pair, oldest)
        if oldest >= end:
            break
        end = oldest - pd.Timedelta(minutes=5)
        if len(batch) < 5000:
            break
    combined = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    if combined.empty:
        raise RuntimeError(f"No historical candles received for {pair}.")
    combined = combined.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    combined = combined[combined["date"] >= start].reset_index(drop=True)
    save_cache(pair, "M5", combined)
    return combined


def resample_ohlc(m5, rule):
    if m5.empty:
        return m5.copy()
    frame = m5.set_index("date").sort_index()
    result = frame.resample(rule, label="right", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last"
    }).dropna().reset_index()
    return result


def add_atr(frame, period=14):
    d = frame.copy()
    previous = d["close"].shift(1)
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - previous).abs(),
        (d["low"] - previous).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return d


def pivots(frame, left=2, right=2):
    highs, lows = [], []
    if len(frame) < left + right + 3:
        return highs, lows
    high = frame["high"].to_numpy()
    low = frame["low"].to_numpy()
    for i in range(left, len(frame) - right):
        if high[i] > high[i-left:i].max() and high[i] >= high[i+1:i+right+1].max():
            highs.append((i, float(high[i])))
        if low[i] < low[i-left:i].min() and low[i] <= low[i+1:i+right+1].min():
            lows.append((i, float(low[i])))
    return highs, lows


def structure_direction(frame):
    if len(frame) < 30:
        return "UNCLEAR", "Insufficient H4 history"
    high_points, low_points = pivots(frame.tail(120).reset_index(drop=True))
    if len(high_points) < 2 or len(low_points) < 2:
        return "UNCLEAR", "Not enough confirmed swing points"
    hh = high_points[-1][1] > high_points[-2][1]
    hl = low_points[-1][1] > low_points[-2][1]
    lh = high_points[-1][1] < high_points[-2][1]
    ll = low_points[-1][1] < low_points[-2][1]
    if hh and hl:
        return "BULLISH", "H4 structure is making higher highs and higher lows"
    if lh and ll:
        return "BEARISH", "H4 structure is making lower highs and lower lows"
    return "RANGING", "H4 swing structure is mixed"


def detect_fvg(frame, direction=None, lookback=40):
    if len(frame) < 3:
        return None
    start = max(2, len(frame) - lookback)
    for i in range(len(frame) - 1, start - 1, -1):
        atr = frame.iloc[i].get("ATR", np.nan)
        min_gap = float(atr) * 0.08 if pd.notna(atr) else 0
        if direction in (None, "BULLISH") and frame.iloc[i]["low"] > frame.iloc[i-2]["high"]:
            low, high = float(frame.iloc[i-2]["high"]), float(frame.iloc[i]["low"])
            if high - low >= min_gap and frame.iloc[i+1:]["low"].min() > low:
                return {"direction": "BULLISH", "low": low, "high": high, "index": i}
        if direction in (None, "BEARISH") and frame.iloc[i]["high"] < frame.iloc[i-2]["low"]:
            low, high = float(frame.iloc[i]["high"]), float(frame.iloc[i-2]["low"])
            if high - low >= min_gap and frame.iloc[i+1:]["high"].max() < high:
                return {"direction": "BEARISH", "low": low, "high": high, "index": i}
    return None


def detect_qml(h1):
    high_points, low_points = pivots(h1.tail(120).reset_index(drop=True))
    points = [(i, "H", value) for i, value in high_points] + [(i, "L", value) for i, value in low_points]
    points.sort(key=lambda item: item[0])
    compressed = []
    for item in points:
        if compressed and compressed[-1][1] == item[1]:
            previous = compressed[-1]
            more_extreme = item[2] > previous[2] if item[1] == "H" else item[2] < previous[2]
            if more_extreme:
                compressed[-1] = item
        else:
            compressed.append(item)
    if len(compressed) < 5:
        return {"direction": None, "text": "No clear QML structure"}
    recent = compressed[-5:]
    pattern = "".join(item[1] for item in recent)
    values = [item[2] for item in recent]
    if pattern == "HLHLH" and values[2] > values[0] and values[3] < values[1] and values[4] < values[2]:
        return {"direction": "BEARISH", "text": "Potential bearish QML; rejection and CHOCH confirmation required"}
    if pattern == "LHLHL" and values[2] < values[0] and values[3] > values[1] and values[4] > values[2]:
        return {"direction": "BULLISH", "text": "Potential bullish QML; rejection and CHOCH confirmation required"}
    return {"direction": None, "text": "No clear QML structure"}


def detect_supply_demand(h1):
    d = add_atr(h1).reset_index(drop=True)
    demand = None
    supply = None
    start = max(2, len(d) - 30)
    for i in range(len(d) - 1, start - 1, -1):
        row = d.iloc[i]
        atr = row.get("ATR", np.nan)
        if not np.isfinite(atr) or atr <= 0:
            continue
        body = abs(float(row["close"] - row["open"]))
        if body < atr * 1.2:
            continue
        if row["close"] > row["open"] and demand is None:
            prior = d.iloc[max(0, i - 5):i]
            opposite = prior[prior["close"] < prior["open"]]
            if not opposite.empty:
                candle = opposite.iloc[-1]
                demand = {"low": float(candle["low"]), "high": float(max(candle["open"], candle["close"]))}
        if row["close"] < row["open"] and supply is None:
            prior = d.iloc[max(0, i - 5):i]
            opposite = prior[prior["close"] > prior["open"]]
            if not opposite.empty:
                candle = opposite.iloc[-1]
                supply = {"low": float(min(candle["open"], candle["close"])), "high": float(candle["high"])}
        if demand and supply:
            break
    return {"demand": demand, "supply": supply}



def detect_liquidity_pools(h1):
    d = h1.tail(120).reset_index(drop=True)
    highs, lows = pivots(d)
    atr = add_atr(d).iloc[-1].get("ATR", np.nan) if len(d) else np.nan
    tolerance = max(float(atr) * 0.12, 1e-8) if np.isfinite(atr) else 1e-8
    equal_highs = []
    equal_lows = []
    for points, output in ((highs, equal_highs), (lows, equal_lows)):
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                if abs(points[i][1] - points[j][1]) <= tolerance:
                    output.append((points[i][1] + points[j][1]) / 2)
    last = float(d.iloc[-1]["close"])
    above = min((x for x in equal_highs if x > last), default=None)
    below = max((x for x in equal_lows if x < last), default=None)
    daily = d.set_index("date").resample("1D").agg({"high": "max", "low": "min"}).dropna()
    previous_day_high = float(daily.iloc[-2]["high"]) if len(daily) >= 2 else None
    previous_day_low = float(daily.iloc[-2]["low"]) if len(daily) >= 2 else None
    return {
        "equal_high": round(float(above), 6) if above is not None else None,
        "equal_low": round(float(below), 6) if below is not None else None,
        "previous_day_high": previous_day_high,
        "previous_day_low": previous_day_low,
        "text": f"Buy-side pool near {above:.5f}" if above is not None else "No clear equal-high pool above price",
        "sell_text": f"Sell-side pool near {below:.5f}" if below is not None else "No clear equal-low pool below price",
        "previous_day_text": f"Previous day high {previous_day_high:.5f}; low {previous_day_low:.5f}" if previous_day_high is not None else "Previous-day levels unavailable"
    }


def detect_displacement(h1):
    d = add_atr(h1).reset_index(drop=True)
    if len(d) < 20:
        return {"direction": None, "text": "Insufficient candles"}
    row = d.iloc[-1]
    atr = row.get("ATR", np.nan)
    if not np.isfinite(atr) or atr <= 0:
        return {"direction": None, "text": "ATR unavailable"}
    body = abs(float(row["close"] - row["open"]))
    candle_range = max(float(row["high"] - row["low"]), 1e-12)
    if body >= atr * 1.2 and body / candle_range >= 0.65:
        direction = "BULLISH" if row["close"] > row["open"] else "BEARISH"
        return {"direction": direction, "text": f"{direction} displacement candle; body {body / atr:.2f} ATR"}
    return {"direction": None, "text": "No strong displacement on latest H1 candle"}


def detect_order_block_breaker(h1):
    d = add_atr(h1).reset_index(drop=True)
    result = {"order_block": None, "breaker": None, "text": "No fresh order block or breaker identified"}
    if len(d) < 25:
        return result
    start = max(5, len(d) - 18)
    for i in range(len(d) - 1, start - 1, -1):
        row = d.iloc[i]
        atr = row.get("ATR", np.nan)
        if not np.isfinite(atr) or atr <= 0:
            continue
        body = abs(float(row["close"] - row["open"]))
        if body < atr * 1.2:
            continue
        direction = "BULLISH" if row["close"] > row["open"] else "BEARISH"
        prior = d.iloc[max(0, i - 5):i]
        opposite = prior[prior.apply(lambda x: x["close"] < x["open"] if direction == "BULLISH" else x["close"] > x["open"], axis=1)]
        if opposite.empty:
            continue
        candle = opposite.iloc[-1]
        zone = {"low": float(candle["low"]), "high": float(candle["high"]), "direction": direction}
        later = d.iloc[i + 1:]
        invalid = (later["close"] < zone["low"]).any() if direction == "BULLISH" else (later["close"] > zone["high"]).any()
        if invalid:
            result["breaker"] = {**zone, "direction": "BEARISH" if direction == "BULLISH" else "BULLISH"}
            result["text"] = "Former order block invalidated; potential breaker block"
        else:
            result["order_block"] = zone
            result["text"] = f"Potential {direction.lower()} order block identified"
        return result
    return result


def detect_premium_discount(h1):
    d = h1.tail(50)
    if len(d) < 10:
        return {"zone": "UNKNOWN", "position": None, "text": "Insufficient range data"}
    high = float(d["high"].max())
    low = float(d["low"].min())
    current = float(d.iloc[-1]["close"])
    midpoint = (high + low) / 2
    position = (current - low) / max(high - low, 1e-12)
    zone = "DISCOUNT" if current < midpoint else "PREMIUM"
    return {"zone": zone, "position": round(position * 100, 1), "midpoint": midpoint,
            "text": f"Price in {zone.lower()} half of recent H1 range ({position * 100:.1f}% from range low)"}


def detect_session_liquidity(h1):
    if h1.empty:
        return {"session": "UNKNOWN", "text": "No session data"}
    stamp = pd.Timestamp(h1.iloc[-1]["date"])
    hour = stamp.hour
    if 0 <= hour < 7:
        session_name = "ASIAN"
    elif 7 <= hour < 12:
        session_name = "LONDON"
    elif 12 <= hour < 16:
        session_name = "NEW YORK / LONDON OVERLAP"
    elif 16 <= hour < 21:
        session_name = "NEW YORK"
    else:
        session_name = "QUIET / ROLLOVER"
    day = stamp.floor("D")
    asia = h1[(h1["date"] >= day) & (h1["date"] < day + pd.Timedelta(hours=7))]
    current = float(h1.iloc[-1]["close"])
    note = f"Current UTC session: {session_name}"
    if len(asia) >= 3 and hour >= 7:
        ah, al = float(asia["high"].max()), float(asia["low"].min())
        london_ny = h1[(h1["date"] >= day + pd.Timedelta(hours=7)) & (h1["date"] <= stamp)].tail(10)
        swept_high = not london_ny.empty and float(london_ny["high"].max()) > ah and current < ah
        swept_low = not london_ny.empty and float(london_ny["low"].min()) < al and current > al
        if swept_high:
            note += "; possible bearish Judas-style sweep above Asian high and return inside"
        elif swept_low:
            note += "; possible bullish Judas-style sweep below Asian low and return inside"
        elif current > ah:
            note += "; price above today's Asian range"
        elif current < al:
            note += "; price below today's Asian range"
        else:
            note += "; price remains inside today's Asian range"
        return {"session": session_name, "asia_high": ah, "asia_low": al,
                "judas_direction": "BEARISH" if swept_high else "BULLISH" if swept_low else None,
                "text": note}
    return {"session": session_name, "text": note}


def detect_inducement(h1, pools):
    if len(h1) < 25:
        return {"direction": None, "text": "Insufficient data for inducement check"}
    recent = h1.tail(12)
    last = recent.iloc[-1]
    direction = None
    if pools.get("equal_low") is not None and float(last["low"]) < pools["equal_low"] and float(last["close"]) > pools["equal_low"]:
        direction = "BULLISH"
    elif pools.get("equal_high") is not None and float(last["high"]) > pools["equal_high"] and float(last["close"]) < pools["equal_high"]:
        direction = "BEARISH"
    return {"direction": direction, "text": f"Potential {direction.lower()} inducement sweep" if direction else "No fresh inducement sweep confirmed"}

def detect_sweep_choch(h1):
    result = {"direction": None, "sweep": "No recent sweep", "choch": "No CHOCH", "level": None,
              "extreme": None, "fvg": None, "zone": None, "age": None}
    if len(h1) < 45:
        return result
    d = add_atr(h1).reset_index(drop=True)
    n = len(d)
    start = max(20, n - 24)
    candidates = []
    for i in range(start, n):
        prior = d.iloc[max(0, i-20):i]
        if len(prior) < 10:
            continue
        atr = d.iloc[i]["ATR"]
        if not np.isfinite(atr) or atr <= 0:
            continue
        ph, pl = float(prior["high"].max()), float(prior["low"].min())
        row = d.iloc[i]
        bull = pl - row["low"] >= atr * 0.08 and row["close"] > pl
        bear = row["high"] - ph >= atr * 0.08 and row["close"] < ph
        if bull and not bear:
            candidates.append(("BULLISH", i, pl, float(row["low"])))
        elif bear and not bull:
            candidates.append(("BEARISH", i, ph, float(row["high"])))
    for direction, idx, level, extreme in reversed(candidates):
        if n - 1 - idx > max(1, int(SIGNAL_EXPIRY_HOURS)):
            continue
        post = d.iloc[idx+1:]
        if post.empty:
            continue
        before = d.iloc[:idx]
        phs, pls = pivots(before)
        if direction == "BULLISH" and phs:
            choch_level = phs[-1][1]
            broken = np.where(post["close"].to_numpy() > choch_level)[0]
            invalid = post["low"].min() < extreme
        elif direction == "BEARISH" and pls:
            choch_level = pls[-1][1]
            broken = np.where(post["close"].to_numpy() < choch_level)[0]
            invalid = post["high"].max() > extreme
        else:
            continue
        if len(broken) == 0 or invalid:
            continue
        age = len(post) - 1 - int(broken[0])
        if age > 12:
            continue
        fvg = detect_fvg(d, direction, lookback=50)
        recent = d.iloc[:-2].tail(80).reset_index(drop=True)
        sh, sl = pivots(recent)
        reference = extreme
        if direction == "BULLISH" and sl:
            reference = min(reference, sl[-1][1])
        if direction == "BEARISH" and sh:
            reference = max(reference, sh[-1][1])
        result.update({
            "direction": direction,
            "sweep": f"{direction} liquidity sweep of {level:.5f}",
            "choch": f"Confirmed {direction.lower()} CHOCH at {choch_level:.5f}, {age} H1 candle(s) ago",
            "level": float(level),
            "extreme": float(extreme),
            "fvg": fvg,
            "zone": float(reference),
            "age": age
        })
        return result
    return result


def detect_continuation(h1):
    result = {"direction": None, "bos": "No recent BOS", "retest": "No SBR/RBS retest",
              "level": None, "fakeout": "No recent fakeout", "liquidity_run": "No confirmed run"}
    if len(h1) < 45:
        return result
    d = add_atr(h1).reset_index(drop=True)
    n = len(d)
    events = []
    for i in range(max(20, n-36), n):
        prior = d.iloc[max(0, i-20):i]
        if len(prior) < 15:
            continue
        ph, pl = float(prior["high"].max()), float(prior["low"].min())
        if d.iloc[i]["close"] > ph and d.iloc[i-1]["close"] <= ph:
            events.append(("BULLISH", i, ph))
        elif d.iloc[i]["close"] < pl and d.iloc[i-1]["close"] >= pl:
            events.append(("BEARISH", i, pl))
    for direction, idx, level in reversed(events):
        if n - 1 - idx > max(1, int(SIGNAL_EXPIRY_HOURS)):
            continue
        later = d.iloc[idx+1:]
        if later.empty:
            continue
        if direction == "BULLISH":
            failed = (later["close"] <= level).any()
            touched = ((later["low"] <= level + d.iloc[idx]["ATR"] * 0.25) & (later["close"] > level)).any()
            fake = ((d.iloc[max(0, idx-10):idx+1]["high"] > level) &
                    (d.iloc[max(0, idx-10):idx+1]["close"] < level)).any()
            label = "RBS"
        else:
            failed = (later["close"] >= level).any()
            touched = ((later["high"] >= level - d.iloc[idx]["ATR"] * 0.25) & (later["close"] < level)).any()
            fake = ((d.iloc[max(0, idx-10):idx+1]["low"] < level) &
                    (d.iloc[max(0, idx-10):idx+1]["close"] > level)).any()
            label = "SBR"
        if failed:
            continue
        result.update({
            "direction": direction if touched else None,
            "bos": f"{direction} BOS close beyond {level:.5f}",
            "retest": f"{label} retest confirmed" if touched else f"Waiting for {label} retest",
            "level": float(level),
            "liquidity_run": "Breakout held beyond structure" if len(later) else "Awaiting follow-through",
            "fakeout": "Potential failed breakout detected" if fake else "No separate fakeout detected"
        })
        return result
    return result


def candle_confirmation(m5, direction):
    if len(m5) < 3:
        return False, "Not enough M5 candles"
    previous, current = m5.iloc[-2], m5.iloc[-1]
    bullish_engulf = (previous["close"] < previous["open"] and current["close"] > current["open"]
                      and current["open"] <= previous["close"] and current["close"] >= previous["open"])
    bearish_engulf = (previous["close"] > previous["open"] and current["close"] < current["open"]
                      and current["open"] >= previous["close"] and current["close"] <= previous["open"])
    if direction == "BULLISH" and bullish_engulf:
        return True, "Bullish M5 engulfing confirmation"
    if direction == "BEARISH" and bearish_engulf:
        return True, "Bearish M5 engulfing confirmation"
    body = abs(current["close"] - current["open"])
    candle_range = max(current["high"] - current["low"], 1e-12)
    if direction == "BULLISH" and current["close"] > current["open"] and body / candle_range >= 0.65:
        return True, "Strong bullish M5 rejection candle"
    if direction == "BEARISH" and current["close"] < current["open"] and body / candle_range >= 0.65:
        return True, "Strong bearish M5 rejection candle"
    return False, "Waiting for M5 candle confirmation"


def analyze_frames(frames, pair):
    h4, h1, m15, m5 = (frames[x] for x in ("H4", "H1", "M15", "M5"))
    h4_dir, h4_text = structure_direction(h4)
    reversal = detect_sweep_choch(h1)
    continuation = detect_continuation(h1)
    candidates = []
    if reversal["direction"]:
        candidates.append(("REVERSAL", reversal["direction"], reversal))
    if continuation["direction"]:
        candidates.append(("CONTINUATION", continuation["direction"], continuation))
    qml = detect_qml(h1)
    zones = detect_supply_demand(h1)
    pools = detect_liquidity_pools(h1)
    displacement = detect_displacement(h1)
    blocks = detect_order_block_breaker(h1)
    premium_discount = detect_premium_discount(h1)
    session = detect_session_liquidity(h1)
    inducement = detect_inducement(h1, pools)
    if not candidates:
        pending_direction = None
        pending_score = 0
        pending_reasons = []
        if continuation.get("level") is not None and "BOS close beyond" in continuation.get("bos", ""):
            pending_direction = "BULLISH" if continuation["bos"].startswith("BULLISH") else "BEARISH"
            pending_score += 30
            pending_reasons.append("H1 BOS identified")
            if "retest confirmed" in continuation.get("retest", ""):
                pending_score += 20
                pending_reasons.append("SBR/RBS retest confirmed")
            else:
                pending_reasons.append("SBR/RBS retest still pending")
            if h4_dir == pending_direction:
                pending_score += 10
                pending_reasons.append("H4 structure aligned")
            elif h4_dir == "RANGING":
                pending_score += 5
                pending_reasons.append("H4 ranging context")
            if qml.get("direction") == pending_direction:
                pending_score += 8
                pending_reasons.append("QML direction agrees")
            if inducement.get("direction") == pending_direction:
                pending_score += 10
                pending_reasons.append("Inducement/liquidity sweep agrees")
            if displacement.get("direction") == pending_direction:
                pending_score += 8
                pending_reasons.append("Directional displacement detected")
            block = blocks.get("order_block") or blocks.get("breaker")
            if block and block.get("direction") == pending_direction:
                pending_score += 5
                pending_reasons.append("Directional order block/breaker zone identified")
            if premium_discount.get("zone") == ("DISCOUNT" if pending_direction == "BULLISH" else "PREMIUM"):
                pending_score += 5
                pending_reasons.append("Premium/discount location supports direction")
            zone = zones.get("demand") if pending_direction == "BULLISH" else zones.get("supply")
            if zone:
                pending_score += 5
                pending_reasons.append("Directional supply/demand zone identified")
            m15_ok, m15_text = candle_confirmation(m15.tail(3).reset_index(drop=True), pending_direction)
            m5_ok, m5_text = candle_confirmation(m5, pending_direction)
            if m15_ok:
                pending_score += 10
                pending_reasons.append("M15 confirmation")
            if m5_ok:
                pending_score += 15
                pending_reasons.append("M5 confirmation")
            pending_score = min(100, pending_score)
            reason = "; ".join(pending_reasons)
            decision = "WATCHLIST"
        elif reversal.get("sweep", "No recent sweep") != "No recent sweep":
            pending_score = 20
            reason = "Liquidity sweep detected, but CHOCH is not confirmed"
            decision = "WATCHLIST"
        else:
            reason = "No active H1 reversal or continuation event"
            decision = "HOLD"
        return {"pair": pair, "decision": decision, "reason": reason,
                "h4_direction": h4_dir, "h4_reason": h4_text, "reversal": reversal,
                "continuation": continuation, "qml": qml, "zones": zones,
                "pools": pools, "displacement": displacement, "blocks": blocks,
                "premium_discount": premium_discount, "session": session, "inducement": inducement,
                "score": pending_score if decision == "WATCHLIST" else None,
                "score_label": "Setup development score; not a probability" if decision == "WATCHLIST" else "Not scored",
                "entry": None, "stop": None, "target": None, "lot": 0, "risk_usd": 0,
                "as_of": str(m5.iloc[-1]["date"])}

    best = None
    highest_candidate_score = 0
    highest_candidate_details = None
    for kind, direction, setup in candidates:
        score = 0
        reasons = []
        if h4_dir == direction:
            score += 15
            reasons.append("H4 structure aligned")
        elif h4_dir == "RANGING":
            score += 8
            reasons.append("H4 ranging context")
        else:
            score += 10
            reasons.append("H4 disagreement retained as context")
        if kind == "REVERSAL":
            score += 25
            reasons.append("Liquidity sweep and CHOCH")
            if setup.get("fvg"):
                score += 8
                reasons.append("Unfilled directional FVG")
        else:
            score += 25
            reasons.append("BOS and SBR/RBS retest")
        if inducement.get("direction") == direction:
            score += 8
            reasons.append("Inducement/liquidity evidence agrees")
        if displacement.get("direction") == direction:
            score += 8
            reasons.append("Directional displacement")
        block = blocks.get("order_block") or blocks.get("breaker")
        if block and block.get("direction") == direction:
            score += 5
            reasons.append("Order block/breaker confluence")
        if premium_discount.get("zone") == ("DISCOUNT" if direction == "BULLISH" else "PREMIUM"):
            score += 5
            reasons.append("Premium/discount location supports direction")
        m15_ok, m15_text = candle_confirmation(m15.tail(3).reset_index(drop=True), direction)
        m5_ok, m5_text = candle_confirmation(m5, direction)
        if m15_ok:
            score += 15
            reasons.append("M15 confirmation")
        if m5_ok:
            score += 25
            reasons.append("M5 confirmation")
        if qml.get("direction") == direction:
            score += 5
            reasons.append("QML structure supports direction")
        zone = zones.get("demand") if direction == "BULLISH" else zones.get("supply")
        if zone:
            reasons.append("Relevant supply/demand zone mapped")
            score += 3
        score = min(100, score)
        candidate = (score, kind, direction, setup, reasons, m15_ok, m15_text, m5_text)
        if score > highest_candidate_score:
            highest_candidate_score = score
            highest_candidate_details = candidate
        if score >= 70 and m5_ok:
            if best is None or candidate[0] > best[0]:
                best = candidate

    if best is None:
        pending = highest_candidate_details
        return {"pair": pair, "decision": "WATCHLIST", "reason": "Setup detected but entry confirmation or minimum quality threshold is not met",
                "h4_direction": h4_dir, "h4_reason": h4_text, "reversal": reversal,
                "continuation": continuation, "qml": qml, "zones": zones,
                "pools": pools, "displacement": displacement, "blocks": blocks,
                "premium_discount": premium_discount, "session": session, "inducement": inducement,
                "score": highest_candidate_score,
                "score_label": "Setup development score; not a probability",
                "pending_setup": pending[1] if pending else None,
                "pending_direction": pending[2] if pending else None,
                "pending_reasons": pending[4] if pending else [],
                "m15_confirmation": pending[6] if pending else "Unavailable",
                "m5_confirmation": pending[7] if pending else "Unavailable",
                "entry": None, "stop": None, "target": None, "lot": 0,
                "risk_usd": 0, "as_of": str(m5.iloc[-1]["date"])}

    score, kind, direction, setup, reasons, m15_ok, m15_text, m5_text = best
    entry = float(m5.iloc[-1]["close"])
    h1_atr = add_atr(h1).iloc[-1]["ATR"]
    if not np.isfinite(h1_atr) or h1_atr <= 0:
        return {"pair": pair, "decision": "HOLD", "reason": "H1 ATR unavailable",
                "h4_direction": h4_dir, "h4_reason": h4_text, "reversal": reversal,
                "continuation": continuation, "score": score, "entry": None, "stop": None,
                "target": None, "lot": 0, "risk_usd": 0, "as_of": str(m5.iloc[-1]["date"])}

    structure_level = setup.get("extreme") if kind == "REVERSAL" else setup.get("level")
    buffer = 0.25 if kind == "REVERSAL" else 0.5
    if structure_level is not None:
        stop = structure_level - h1_atr * buffer if direction == "BULLISH" else structure_level + h1_atr * buffer
        distance = abs(entry - stop)
        if distance < h1_atr * 0.25 or distance > h1_atr * 3.5:
            distance = h1_atr * 1.5
            stop = entry - distance if direction == "BULLISH" else entry + distance
    else:
        distance = h1_atr * 1.5
        stop = entry - distance if direction == "BULLISH" else entry + distance
    target = entry + distance * MIN_RR if direction == "BULLISH" else entry - distance * MIN_RR
    pip = 0.01 if "JPY" in pair else 0.0001
    stop_pips = distance / pip
    risk_budget = ACCOUNT_BALANCE * RISK_PERCENT / 100
    pip_value_per_lot = CONTRACT_SIZE * pip
    quote = pair.split("/")[1]
    conversion = 1.0 if quote == "USD" else None
    if quote != "USD":
        conversion = 1.0 / entry if pair.startswith("USD/") else None
    if conversion is None:
        lot = 0.0
        estimated_risk = None
    else:
        raw_lot = risk_budget / (stop_pips * pip_value_per_lot * conversion)
        lot = np.floor(raw_lot / LOT_STEP) * LOT_STEP
        lot = min(float(lot), MAX_LOT)
        if lot < MIN_LOT:
            lot = 0.0
        estimated_risk = stop_pips * pip_value_per_lot * conversion * lot if lot else 0.0
    decision = "BUY" if direction == "BULLISH" else "SELL"
    reason = f"{kind}; " + "; ".join(reasons) + f"; {m5_text}"
    if lot == 0:
        decision = "WATCHLIST"
        reason += "; minimum broker lot would exceed the 1% risk budget or quote conversion is unavailable"
    return {
        "pair": pair, "decision": decision, "reason": reason, "h4_direction": h4_dir,
        "h4_reason": h4_text, "reversal": reversal, "continuation": continuation,
        "qml": qml, "zones": zones, "pools": pools, "displacement": displacement,
        "blocks": blocks, "premium_discount": premium_discount, "session": session,
        "inducement": inducement, "setup_type": kind, "direction": direction, "score": score, "entry": entry,
        "stop": float(stop), "target": float(target), "rr": MIN_RR, "lot": float(lot),
        "risk_usd": estimated_risk, "risk_budget": risk_budget, "as_of": str(m5.iloc[-1]["date"]),
        "m15_confirmation": m15_text, "m5_confirmation": m5_text
    }


def fetch_news(currency):
    if currency in news_cache:
        return news_cache[currency]
    if news_client is None:
        return None, []
    scores, headlines = [], []
    for keyword in NEWS_KEYWORDS.get(currency, [currency])[:2]:
        try:
            response = news_client.get_everything(
                q=keyword,
                language="en",
                from_param=(datetime.now(timezone.utc) - timedelta(hours=72)).strftime("%Y-%m-%dT%H:%M:%S"),
                sort_by="publishedAt",
                page_size=5
            )
            for article in response.get("articles", []):
                title = (article.get("title") or "").strip()
                description = (article.get("description") or "").strip()
                text = f"{title} {description}".strip()
                if text:
                    value = vader.polarity_scores(text)["compound"]
                    scores.append(value)
                    headlines.append((title, value, article.get("url", "")))
            time.sleep(1)
        except Exception as exc:
            logging.warning("NewsAPI error for %s: %s", currency, redact(exc))
    result = (float(np.mean(scores)) if scores else None, headlines[:5])
    news_cache[currency] = result
    return result


def pair_news(base, quote):
    a, ah = fetch_news(base)
    b, bh = fetch_news(quote)
    if a is None and b is None:
        return None, []
    return (a or 0) - (b or 0), ah[:3] + bh[:3]


def news_text(score):
    if score is None:
        return "No relevant news data"
    if score >= 0.2:
        return f"Positive for pair ({score:+.2f})"
    if score <= -0.2:
        return f"Negative for pair ({score:+.2f})"
    return f"Neutral ({score:+.2f})"


def log_signal(result):
    fields = ["generated_utc", "pair", "decision", "setup_type", "score", "entry", "stop", "target", "lot", "risk_usd"]
    exists = os.path.exists(SIGNAL_LOG_FILE)
    with open(SIGNAL_LOG_FILE, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "pair": result.get("pair"),
            "decision": result.get("decision"),
            "setup_type": result.get("setup_type", ""),
            "score": result.get("score", 0),
            "entry": result.get("entry", ""),
            "stop": result.get("stop", ""),
            "target": result.get("target", ""),
            "lot": result.get("lot", 0),
            "risk_usd": result.get("risk_usd", 0)
        })


def live_report():
    validate_config(True)
    lines = [
        f"FOREX PRICE ACTION REPORT — {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
        "Pairs: EUR/USD, GBP/USD, USD/JPY, USD/CHF, AUD/USD, USD/CAD",
        "Timeframes: H4, H1, M15, M5",
        "Approach: reversal and continuation are assessed independently; H4 disagreement is context, not an automatic rejection.",
        f"Reference balance: ${ACCOUNT_BALANCE:.2f} | Risk: {RISK_PERCENT:.2f}% | Minimum RR: {MIN_RR:.1f}:1",
        f"Signals expire after {SIGNAL_EXPIRY_HOURS:.1f} hours. Suggestions only; no trades are placed.",
        "=" * 72
    ]
    for pair, base, quote in PAIRS:
        try:
            frames = update_live_cache(pair)
            missing = [tf for tf in INTERVALS if len(frames.get(tf, [])) < 60]
            if missing:
                lines.append(f"\n{pair}: insufficient data for {', '.join(missing)}")
                continue
            latest = frames["M5"].iloc[-1]["date"]
            age = (pd.Timestamp.now(tz="UTC") - (latest + pd.Timedelta(minutes=5))).total_seconds() / 60
            if age > STALE_MINUTES:
                lines.append(f"\n{pair}: HOLD — feed stale by {age:.0f} minutes.")
                continue
            result = analyze_frames(frames, pair)
            sentiment, headlines = pair_news(base, quote)
            lines.extend([
                "",
                f"{pair} | Price: {frames['M5'].iloc[-1]['close']:.5f} | {result['as_of']}",
                f"H4: {result['h4_direction']} — {result['h4_reason']}",
                f"H1 QML: {result.get('qml', {}).get('text', 'Unavailable')}",
                f"H1 demand zone: {result.get('zones', {}).get('demand') or 'Not identified'}",
                f"H1 supply zone: {result.get('zones', {}).get('supply') or 'Not identified'}",
                f"Liquidity pools: {result.get('pools', {}).get('text', 'Unavailable')} | {result.get('pools', {}).get('sell_text', '')} | {result.get('pools', {}).get('previous_day_text', '')}",
                f"Inducement: {result.get('inducement', {}).get('text', 'Unavailable')}",
                f"Displacement: {result.get('displacement', {}).get('text', 'Unavailable')}",
                f"Order block / breaker: {result.get('blocks', {}).get('text', 'Unavailable')}",
                f"Premium / discount: {result.get('premium_discount', {}).get('text', 'Unavailable')}",
                f"Session liquidity: {result.get('session', {}).get('text', 'Unavailable')}",
                f"Reversal: {result['reversal']['sweep']} | {result['reversal']['choch']}",
                f"Reversal zone/FVG: {result['reversal'].get('fvg') or 'No aligned unfilled FVG'}",
                f"Continuation: {result['continuation']['bos']} | {result['continuation']['retest']}",
                f"Liquidity run: {result['continuation']['liquidity_run']}",
                f"Fakeout: {result['continuation']['fakeout']}",
                f"News: {news_text(sentiment)}",
                f"DECISION: {result['decision']} | {result.get('score_label', 'Setup development score; not a probability')}: {str(result.get('score')) + '/100' if result.get('score') is not None else 'Not scored'}",
                f"Reason: {result['reason']}"
            ])
            if result.get("entry") is not None and result["decision"] in ("BUY", "SELL"):
                generated = pd.Timestamp.now(tz="UTC")
                expires = generated + pd.Timedelta(hours=SIGNAL_EXPIRY_HOURS)
                lines.extend([
                    f"Signal generated: {generated.isoformat()}",
                    f"Signal expires: {expires.isoformat()}",
                    f"Entry: {result['entry']:.5f}",
                    f"Stop: {result['stop']:.5f}",
                    f"Target: {result['target']:.5f} | RR: {result['rr']:.1f}:1",
                    f"Position: {result['lot']:.2f} lots",
                    f"Estimated stop risk: ${result['risk_usd']:.2f} | Risk budget: ${result['risk_budget']:.2f}"
                ])
            else:
                lines.append("Trade plan: None. No executable levels issued.")
            if headlines:
                lines.append("Recent headlines:")
                lines.extend([f"- {title} ({score:+.2f}) {url}" for title, score, url in headlines[:5]])
            log_signal(result)
        except Exception as exc:
            logging.exception("Analysis failed for %s", pair)
            lines.append(f"\n{pair}: analysis error — {redact(exc)}")
    lines.append("\nSignals are research suggestions, not guaranteed predictions. Verify MT5 symbol specifications, spread, commission, slippage and minimum lot. Demo-test before live use.")
    return "\n".join(lines)


def send_email(body, subject="Forex Price Action Analysis Report"):
    if TEST_MODE:
        logging.info("TEST_MODE enabled. Email suppressed.")
        return
    message = MIMEMultipart()
    message["From"] = FROM_EMAIL
    message["To"] = ", ".join(TO_EMAILS)
    message["Subject"] = subject
    message.attach(MIMEText(body, "plain", "utf-8"))
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
        server.ehlo()
        server.starttls()
        server.ehlo()
        server.login(FROM_EMAIL, APP_PASSWORD)
        server.send_message(message)


def evaluate_historical_trade(m5, index, direction, entry, stop, target, max_bars=48):
    end = min(len(m5), index + max_bars + 1)
    future = m5.iloc[index:end]
    if future.empty:
        return None
    for _, candle in future.iterrows():
        if direction == "BULLISH":
            sl_hit = candle["low"] <= stop
            tp_hit = candle["high"] >= target
        else:
            sl_hit = candle["high"] >= stop
            tp_hit = candle["low"] <= target
        if sl_hit:
            return -1.0, "SL"
        if tp_hit:
            return MIN_RR, "TP"
    last = float(future.iloc[-1]["close"])
    risk = abs(entry - stop)
    pnl_r = ((last - entry) / risk) if direction == "BULLISH" else ((entry - last) / risk)
    return float(pnl_r), "TIME_EXIT"


def backtest_pair(pair, m5):
    m5 = m5.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    m15 = resample_ohlc(m5, "15min")
    h1 = resample_ohlc(m5, "1h")
    h4 = resample_ohlc(m5, "4h")
    if min(len(m15), len(h1), len(h4), len(m5)) < 60:
        return []
    trades = []
    start = max(500, int(len(m5) * 0.15))
    for i in range(start, len(m5) - 50, 12):
        stamp = m5.iloc[i]["date"]
        frames = {
            "M5": m5.iloc[:i+1].tail(500).reset_index(drop=True),
            "M15": m15[m15["date"] <= stamp].tail(250).reset_index(drop=True),
            "H1": h1[h1["date"] <= stamp].tail(250).reset_index(drop=True),
            "H4": h4[h4["date"] <= stamp].tail(250).reset_index(drop=True)
        }
        if min(len(frames[x]) for x in frames) < 40:
            continue
        result = analyze_frames(frames, pair)
        if result["decision"] not in ("BUY", "SELL") or result.get("entry") is None:
            continue
        direction = result["direction"]
        entry = float(m5.iloc[i+1]["open"])
        offset = entry - float(result["entry"])
        stop = float(result["stop"]) + offset
        target = float(result["target"]) + offset
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        cost = BACKTEST_COST_PIPS * (0.01 if "JPY" in pair else 0.0001)
        if direction == "BULLISH":
            stop -= cost
            target -= cost
        else:
            stop += cost
            target += cost
        outcome = evaluate_historical_trade(m5, i+1, direction, entry, stop, target)
        if outcome is None:
            continue
        pnl_r, exit_reason = outcome
        trades.append({
            "date": str(m5.iloc[i+1]["date"]),
            "pair": pair,
            "setup": result.get("setup_type", ""),
            "direction": direction,
            "r": pnl_r,
            "exit": exit_reason
        })
    return trades


def summarize_trades(trades):
    if not trades:
        return {"trades": 0, "win_rate": 0, "profit_factor": 0, "net_r": 0, "max_drawdown_r": 0}
    values = np.array([x["r"] for x in trades], dtype=float)
    wins = values[values > 0]
    losses = values[values < 0]
    equity = np.cumsum(values)
    peaks = np.maximum.accumulate(np.maximum(equity, 0))
    drawdown = peaks - equity
    gross_loss = abs(losses.sum())
    return {
        "trades": int(len(values)),
        "wins": int((values > 0).sum()),
        "losses": int((values < 0).sum()),
        "win_rate": round(float((values > 0).mean() * 100), 2),
        "profit_factor": round(float(wins.sum() / gross_loss), 2) if gross_loss else None,
        "net_r": round(float(values.sum()), 2),
        "average_r": round(float(values.mean()), 3),
        "max_drawdown_r": round(float(drawdown.max()), 2)
    }


def run_backtest():
    validate_config(False)
    all_trades = []
    errors = []
    for pair, _, _ in PAIRS:
        try:
            history = download_history(pair, BACKTEST_YEARS)
            trades = backtest_pair(pair, history)
            all_trades.extend(trades)
            logging.info("%s: %d historical trades evaluated.", pair, len(trades))
        except Exception as exc:
            errors.append(f"{pair}: {redact(exc)}")
            logging.exception("Backtest failed for %s", pair)

    if not all_trades:
        raise RuntimeError("No backtest trades were generated. " + " | ".join(errors))
    frame = pd.DataFrame(all_trades).sort_values("date").reset_index(drop=True)
    split = int(len(frame) * 0.70)
    development = frame.iloc[:split]
    out_sample = frame.iloc[split:]
    lines = [
        f"TWO-YEAR PRICE ACTION BACKTEST — {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
        f"Historical period requested: {BACKTEST_YEARS} years",
        "Method: chronological 70% development / 30% out-of-sample split; no future candles are used for signal decisions.",
        f"Assumed transaction cost: {BACKTEST_COST_PIPS:.1f} pip(s) per completed trade.",
        "",
        "DEVELOPMENT PERIOD",
        json.dumps(summarize_trades(development.to_dict("records")), indent=2),
        "",
        "OUT-OF-SAMPLE PERIOD",
        json.dumps(summarize_trades(out_sample.to_dict("records")), indent=2),
        "",
        "BY PAIR"
    ]
    for pair in [x[0] for x in PAIRS]:
        subset = frame[frame["pair"] == pair]
        lines.append(f"{pair}: {json.dumps(summarize_trades(subset.to_dict('records')))}")
    lines.append("\nWALK-FORWARD SEQUENTIAL TEST WINDOWS")
    for number, fold in enumerate(np.array_split(frame, 4), start=1):
        lines.append(f"Window {number}: {json.dumps(summarize_trades(fold.to_dict('records')))}")
    lines.append("\nBY SETUP TYPE")
    for setup in ("REVERSAL", "CONTINUATION"):
        subset = frame[frame["setup"] == setup]
        lines.append(f"{setup}: {json.dumps(summarize_trades(subset.to_dict('records')))}")
    lines.append("\nThis is a rule-based historical simulation, not proof of future profitability. Candle-based fills, spreads, commissions, swaps, broker execution and market-data quality can materially change results.")
    report = "\n".join(lines)
    with open("backtest_report.txt", "w", encoding="utf-8") as handle:
        handle.write(report)
    frame.to_csv("backtest_trades.csv", index=False)
    print(report)
    if FROM_EMAIL and APP_PASSWORD and TO_EMAILS and not TEST_MODE:
        send_email(report, "Forex Two-Year Backtesting Report")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backtest", action="store_true")
    args = parser.parse_args()
    validate_config(not args.backtest)
    if args.backtest:
        run_backtest()
    else:
        report = live_report()
        print(report)
        send_email(report)


if __name__ == "__main__":
    main()
