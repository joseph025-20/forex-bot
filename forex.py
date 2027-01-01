#!/usr/bin/env python3
import argparse
import csv
import json
import logging
import math
import os
import smtplib
import sys
import time
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import numpy as np
import pandas as pd
import requests
BULL, BEAR = ('BULLISH', 'BEARISH')
MIN_RR = 3.0
MIN_SCORE = 70
WATCH_SCORE = 50
SIGNAL_VALID_HOURS = 4
STALE_MINUTES = 45
SWING_LEFT = 2
SWING_RIGHT = 2
RANGE_LOOKBACK = 20
SWEEP_MIN_ATR = 0.1
FAIL_WINDOW = 3
RUN_HOLD = 2
DISP_ATR = 1.5
FVG_MIN_ATR = 0.1
STOP_BUFFER_ATR = 0.25
MIN_STOP_ATR = 0.5
MAX_STOP_ATR = 3.5
REV_LOOKBACK = 24
RUN_LOOKBACK = 36
MAX_BREAK_AGE = 12
ZONE_LOOKBACK = 150
H4_ZONE_LOOKBACK = 60
MAX_ZONE_DIST_ATR = 3.0
LTF_WINDOW_M15 = 16
LTF_WINDOW_M5 = 48
ROOM_LOOKBACK = 300
MIN_BARS = {'H4': 60, 'H1': 80, 'M15': 40, 'M5': 60}

def to_np_time(ts):
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return np.datetime64(ts.to_datetime64(), 'ns')

def wilder_atr(h, l, c, period=14):
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    return pd.Series(tr).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().to_numpy()

def ema(x, span):
    return pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()

def _first(mask):
    if mask.size == 0:
        return -1
    k = int(np.argmax(mask))
    return k if mask[k] else -1

def structure_events(h, l, c, left=SWING_LEFT, right=SWING_RIGHT):
    n = len(c)
    events = []
    trend = 0
    sh = None
    sl = None
    for j in range(n):
        p = j - right
        if p >= left:
            if h[p] > h[p - left:p].max() and h[p] >= h[p + 1:j + 1].max():
                sh = [p, float(h[p]), False]
            if l[p] < l[p - left:p].min() and l[p] <= l[p + 1:j + 1].min():
                sl = [p, float(l[p]), False]
        if sh is not None and (not sh[2]) and (c[j] > sh[1]):
            events.append({'i': j, 'kind': 'CHOCH' if trend == -1 else 'BOS', 'dir': BULL, 'level': sh[1], 'swing_i': sh[0]})
            trend = 1
            sh[2] = True
        elif sl is not None and (not sl[2]) and (c[j] < sl[1]):
            events.append({'i': j, 'kind': 'CHOCH' if trend == 1 else 'BOS', 'dir': BEAR, 'level': sl[1], 'swing_i': sl[0]})
            trend = -1
            sl[2] = True
    return events

def trend_array(n, events):
    t = np.zeros(n, dtype=np.int8)
    cur, k = (0, 0)
    for j in range(n):
        while k < len(events) and events[k]['i'] == j:
            cur = 1 if events[k]['dir'] == BULL else -1
            k += 1
        t[j] = cur
    return t

def swing_lists(h, l, left=SWING_LEFT, right=SWING_RIGHT):
    hi, lo = ([], [])
    for p in range(left, len(h) - right):
        if h[p] > h[p - left:p].max() and h[p] >= h[p + 1:p + right + 1].max():
            hi.append((p + right, float(h[p])))
        if l[p] < l[p - left:p].min() and l[p] <= l[p + 1:p + right + 1].min():
            lo.append((p + right, float(l[p])))
    hi_a = np.array(hi, dtype=float).reshape(-1, 2)
    lo_a = np.array(lo, dtype=float).reshape(-1, 2)
    return (hi_a, lo_a)

def liquidity_events(o, h, l, c, atr):
    n = len(c)
    R = RANGE_LOOKBACK
    ph = pd.Series(h).shift(1).rolling(R).max().to_numpy()
    pl = pd.Series(l).shift(1).rolling(R).min().to_numpy()
    ev = []
    for i in range(R + 1, n):
        a = atr[i]
        if not a > 0 or np.isnan(ph[i]):
            continue
        bull_sw = l[i] < pl[i] - SWEEP_MIN_ATR * a and c[i] > pl[i]
        bear_sw = h[i] > ph[i] + SWEEP_MIN_ATR * a and c[i] < ph[i]
        if bull_sw and bear_sw:
            continue
        if bull_sw:
            ev.append({'type': 'SWEEP', 'dir': BULL, 'i0': i, 'conf_i': i, 'level': float(pl[i]), 'extreme': float(l[i]), 'pen': float((pl[i] - l[i]) / a)})
            continue
        if bear_sw:
            ev.append({'type': 'SWEEP', 'dir': BEAR, 'i0': i, 'conf_i': i, 'level': float(ph[i]), 'extreme': float(h[i]), 'pen': float((h[i] - ph[i]) / a)})
            continue
        if c[i] > ph[i] and c[i - 1] <= ph[i]:
            lvl = float(ph[i])
            for k in range(1, FAIL_WINDOW + 1):
                if i + k >= n:
                    break
                if c[i + k] < lvl:
                    ext = float(h[i:i + k + 1].max())
                    ev.append({'type': 'FAILED_BREAKOUT', 'dir': BEAR, 'i0': i, 'conf_i': i + k, 'level': lvl, 'extreme': ext, 'pen': float((ext - lvl) / a)})
                    break
            if i + RUN_HOLD < n and (c[i + 1:i + RUN_HOLD + 1] >= lvl).all():
                ev.append({'type': 'RUN', 'dir': BULL, 'i0': i, 'conf_i': i + RUN_HOLD, 'level': lvl, 'extreme': lvl, 'pen': float((c[i] - lvl) / a)})
        elif c[i] < pl[i] and c[i - 1] >= pl[i]:
            lvl = float(pl[i])
            for k in range(1, FAIL_WINDOW + 1):
                if i + k >= n:
                    break
                if c[i + k] > lvl:
                    ext = float(l[i:i + k + 1].min())
                    ev.append({'type': 'FAILED_BREAKOUT', 'dir': BULL, 'i0': i, 'conf_i': i + k, 'level': lvl, 'extreme': ext, 'pen': float((lvl - ext) / a)})
                    break
            if i + RUN_HOLD < n and (c[i + 1:i + RUN_HOLD + 1] <= lvl).all():
                ev.append({'type': 'RUN', 'dir': BEAR, 'i0': i, 'conf_i': i + RUN_HOLD, 'level': lvl, 'extreme': lvl, 'pen': float((lvl - c[i]) / a)})
    ev.sort(key=lambda e: e['conf_i'])
    return ev

def _mk_zone(kind, lo, hi, base_i, created, c, l, h):
    off = created + 1
    if kind == 'DEMAND':
        mit = _first(c[off:] < lo)
        tch = _first(l[off:] <= hi)
    else:
        mit = _first(c[off:] > hi)
        tch = _first(h[off:] >= lo)
    return {'kind': kind, 'lo': float(lo), 'hi': float(hi), 'base_i': base_i, 'created_i': created, 'mit_i': None if mit < 0 else mit + off, 'touch_i': None if tch < 0 else tch + off}

def find_zones(o, h, l, c, atr):
    n = len(c)
    zones = []
    for b in range(15, n - 1):
        a = atr[b]
        if not a > 0:
            continue
        if c[b] < o[b]:
            for k in (1, 2, 3):
                j = b + k
                if j >= n:
                    break
                if c[j] - c[b] >= DISP_ATR * a:
                    zones.append(_mk_zone('DEMAND', l[b], o[b], b, j, c, l, h))
                    break
        elif c[b] > o[b]:
            for k in (1, 2, 3):
                j = b + k
                if j >= n:
                    break
                if c[b] - c[j] >= DISP_ATR * a:
                    zones.append(_mk_zone('SUPPLY', o[b], h[b], b, j, c, l, h))
                    break
    zones.sort(key=lambda z: z['created_i'])
    return zones

def find_fvgs(h, l, atr):
    n = len(h)
    out = []
    for i in range(2, n):
        a = atr[i]
        if not a > 0:
            continue
        if l[i] > h[i - 2]:
            lo, hi = (float(h[i - 2]), float(l[i]))
            if hi - lo >= FVG_MIN_ATR * a:
                fl = _first(l[i + 1:] <= lo)
                tc = _first(l[i + 1:] <= hi)
                out.append({'kind': BULL, 'lo': lo, 'hi': hi, 'created_i': i, 'mit_i': None if fl < 0 else fl + i + 1, 'touch_i': None if tc < 0 else tc + i + 1})
        elif h[i] < l[i - 2]:
            lo, hi = (float(h[i]), float(l[i - 2]))
            if hi - lo >= FVG_MIN_ATR * a:
                fl = _first(h[i + 1:] >= hi)
                tc = _first(h[i + 1:] >= lo)
                out.append({'kind': BEAR, 'lo': lo, 'hi': hi, 'created_i': i, 'mit_i': None if fl < 0 else fl + i + 1, 'touch_i': None if tc < 0 else tc + i + 1})
    return out

class TF:

    def __init__(self, df, name, minutes, full=False):
        d = df.reset_index(drop=True)
        self.name, self.minutes = (name, minutes)
        idx = pd.DatetimeIndex(d['date'])
        if idx.tz is not None:
            idx = idx.tz_convert('UTC').tz_localize(None)
        self.t_open = idx.values.astype('datetime64[ns]')
        self.t_close = self.t_open + np.timedelta64(minutes, 'm')
        self.o = d['open'].to_numpy(float)
        self.h = d['high'].to_numpy(float)
        self.l = d['low'].to_numpy(float)
        self.c = d['close'].to_numpy(float)
        self.n = len(d)
        self.atr = wilder_atr(self.h, self.l, self.c)
        self.ema20 = ema(self.c, 20)
        self.ema50 = ema(self.c, 50)
        self.events = structure_events(self.h, self.l, self.c)
        self.ev_keys = [e['i'] for e in self.events]
        self.trend = trend_array(self.n, self.events)
        self.zones, self.fvgs, self.liq = ([], [], [])
        self.zone_keys, self.fvg_keys, self.liq_keys = ([], [], [])
        self.piv_hi = np.zeros((0, 2))
        self.piv_lo = np.zeros((0, 2))
        if full:
            self.zones = find_zones(self.o, self.h, self.l, self.c, self.atr)
            self.zone_keys = [z['created_i'] for z in self.zones]
            self.fvgs = find_fvgs(self.h, self.l, self.atr)
            self.fvg_keys = [f['created_i'] for f in self.fvgs]
            self.liq = liquidity_events(self.o, self.h, self.l, self.c, self.atr)
            self.liq_keys = [e['conf_i'] for e in self.liq]
            self.piv_hi, self.piv_lo = swing_lists(self.h, self.l)

    def idx_at(self, t):
        return int(np.searchsorted(self.t_close, t, side='right')) - 1

    def events_between(self, lo, hi):
        return self.events[bisect_left(self.ev_keys, lo):bisect_right(self.ev_keys, hi)]

    def liq_between(self, lo, hi):
        return self.liq[bisect_left(self.liq_keys, lo):bisect_right(self.liq_keys, hi)]

    def active_zones(self, i, lookback):
        a, b = (bisect_left(self.zone_keys, i - lookback), bisect_right(self.zone_keys, i))
        return [z for z in self.zones[a:b] if z['mit_i'] is None or z['mit_i'] > i]

    def active_fvgs(self, i, lookback):
        a, b = (bisect_left(self.fvg_keys, i - lookback), bisect_right(self.fvg_keys, i))
        return [f for f in self.fvgs[a:b] if f['mit_i'] is None or f['mit_i'] > i]

class Ctx:

    def __init__(self, frames):
        self.h4 = TF(frames['H4'], 'H4', 240, full=True)
        self.h1 = TF(frames['H1'], 'H1', 60, full=True)
        self.m15 = TF(frames['M15'], 'M15', 15)
        self.m5 = TF(frames['M5'], 'M5', 5)

def _overlap(lo1, hi1, lo2, hi2):
    return lo1 <= hi2 and lo2 <= hi1

def h4_confluence(h4, i4, d, lo, hi, a1):
    for z in h4.active_zones(i4, H4_ZONE_LOOKBACK):
        if (z['kind'] == 'DEMAND') == (d == BULL) and _overlap(lo - 0.25 * a1, hi + 0.25 * a1, z['lo'], z['hi']):
            return 'H4 ' + z['kind'].lower() + ' zone'
    for f in h4.active_fvgs(i4, H4_ZONE_LOOKBACK):
        if f['kind'] == d and _overlap(lo - 0.25 * a1, hi + 0.25 * a1, f['lo'], f['hi']):
            return 'H4 FVG'
    return None

def pick_zone(ctx, i1, i4, d, a1, price, anchor_i, extreme):
    h1, h4 = (ctx.h1, ctx.h4)
    bull = d == BULL
    cands = []
    for z in h1.active_zones(i1, ZONE_LOOKBACK):
        if (z['kind'] == 'DEMAND') != bull:
            continue
        if extreme is None and z['created_i'] < anchor_i - 5:
            continue
        cands.append(('OB', z))
    for f in h1.active_fvgs(i1, ZONE_LOOKBACK):
        if f['kind'] != d or f['created_i'] < anchor_i - 3:
            continue
        cands.append(('FVG', f))
    best = None
    for src, z in cands:
        lo, hi = (z['lo'], z['hi'])
        if bull:
            if lo > price + 0.3 * a1:
                continue
            if extreme is not None and hi < extreme - 0.25 * a1:
                continue
            dist = max(0.0, price - hi)
        else:
            if hi < price - 0.3 * a1:
                continue
            if extreme is not None and lo > extreme + 0.25 * a1:
                continue
            dist = max(0.0, lo - price)
        if dist > MAX_ZONE_DIST_ATR * a1:
            continue
        fresh = z['touch_i'] is None or z['touch_i'] > i1
        rank = dist - (0.5 * a1 if fresh else 0.0) - (0.25 * a1 if src == 'OB' else 0.0)
        if best is None or rank < best[0]:
            best = (rank, src, z, dist, fresh)
    if best is None:
        return None
    _, src, z, dist, fresh = best
    lo, hi = (z['lo'], z['hi'])
    overlap = False
    other = ctx.h1.active_fvgs(i1, ZONE_LOOKBACK) if src == 'OB' else ctx.h1.active_zones(i1, ZONE_LOOKBACK)
    for o in other:
        same_dir = o['kind'] == d if src == 'OB' else (o['kind'] == 'DEMAND') == bull
        if same_dir and _overlap(lo, hi, o['lo'], o['hi']):
            overlap = True
            break
    return {'src': src, 'kind': z['kind'], 'lo': lo, 'hi': hi, 'fresh': bool(fresh), 'dist': float(dist), 'overlap': overlap, 'h4': h4_confluence(h4, i4, d, lo, hi, a1)}

def score_h4(h4, i4, d, zone):
    sign = 1 if d == BULL else -1
    s, notes = (0, [])
    tr = int(h4.trend[i4])
    if tr == sign:
        s += 8
        notes.append(f'H4 structure {d.lower()}')
    elif tr == 0:
        s += 2
    if (h4.ema20[i4] - h4.ema50[i4]) * sign > 0:
        s += 4
        notes.append('H4 EMA20/50 aligned')
    if (h4.c[i4] - h4.ema50[i4]) * sign > 0:
        s += 3
    if zone and zone.get('h4'):
        s += 5
        notes.append(f"H1 zone sits in {zone['h4']}")
    return (min(20, s), notes)

def score_liquidity(ev, i1):
    base = {'SWEEP': 12, 'FAILED_BREAKOUT': 14, 'RUN': 12}[ev['type']]
    s = base + (4 if ev['pen'] >= 0.3 else 2 if ev['pen'] >= 0.15 else 0)
    age = i1 - ev['conf_i']
    s += 2 if age <= 6 else 1 if age <= 12 else 0
    return min(20, s)

def score_structure(h1, brk, i1):
    if brk is None:
        return 0
    s = 14 if brk['kind'] == 'CHOCH' else 12
    age = i1 - brk['i']
    s += 3 if age <= 6 else 1 if age <= 12 else 0
    a = h1.atr[brk['i']]
    if a > 0 and abs(h1.c[brk['i']] - h1.o[brk['i']]) >= 0.6 * a:
        s += 3
    return min(20, s)

def score_zone(zone):
    if zone is None:
        return 0
    s = 8 if zone['src'] == 'OB' else 6
    if zone['fresh']:
        s += 3
    if zone['overlap']:
        s += 4
    return min(15, s)

def dealing_range_position(tf, i, lookback=40):
    lo = max(0, i - lookback + 1)
    high = float(np.max(tf.h[lo:i + 1]))
    low = float(np.min(tf.l[lo:i + 1]))
    mid = (high + low) / 2.0
    price = float(tf.c[i])
    if high <= low:
        return None
    return {'high': high, 'low': low, 'mid': mid, 'position': 'DISCOUNT' if price < mid else 'PREMIUM', 'equilibrium': mid}

def structure_confluences(tf, i, d, lookback=80):
    bull = d == BULL
    lo = max(0, i - lookback)
    recent = tf.events_between(lo, i)
    tags = []
    same = [e for e in recent if e['dir'] == d]
    opposite = [e for e in recent if e['dir'] != d]
    if same and same[-1]['kind'] == 'BOS':
        tags.append('BOS continuation structure')
    if same and same[-1]['kind'] == 'CHOCH':
        tags.append('CHOCH reversal structure')
    highs = tf.piv_hi[(tf.piv_hi[:, 0] <= i) & (tf.piv_hi[:, 0] >= lo)] if tf.piv_hi.size else np.zeros((0, 2))
    lows = tf.piv_lo[(tf.piv_lo[:, 0] <= i) & (tf.piv_lo[:, 0] >= lo)] if tf.piv_lo.size else np.zeros((0, 2))
    if len(highs) >= 2 and len(lows) >= 2:
        h1, h2 = highs[-2:, 1]
        l1, l2 = lows[-2:, 1]
        tol = max(float(tf.atr[i]) * 0.25, 1e-9)
        if abs(h1 - h2) <= tol:
            tags.append('equal highs / buy-side liquidity')
        if abs(l1 - l2) <= tol:
            tags.append('equal lows / sell-side liquidity')
        if bull and h1 > h2 and abs(l1 - l2) <= tol:
            tags.append('possible bullish QML structure; needs neckline validation')
        if not bull and l1 < l2 and abs(h1 - h2) <= tol:
            tags.append('possible bearish QML structure; needs neckline validation')
    if same:
        last_break = same[-1]
        level = float(last_break['level'])
        tol = max(float(tf.atr[i]) * 0.2, 1e-9)
        after = range(last_break['i'] + 1, i + 1)
        if bull and last_break['kind'] == 'BOS' and any(tf.l[j] <= level + tol and tf.c[j] > level for j in after):
            tags.append('RBS: broken resistance retested as support')
        if not bull and last_break['kind'] == 'BOS' and any(tf.h[j] >= level - tol and tf.c[j] < level for j in after):
            tags.append('SBR: broken support retested as resistance')
    for zone in tf.zones:
        if zone['created_i'] > i or zone['mit_i'] is None or zone['mit_i'] > i or i - zone['mit_i'] > lookback:
            continue
        if zone['kind'] == 'DEMAND' and not bull and tf.c[i] < zone['lo'] and tf.h[i] >= zone['lo'] and tf.c[i] < zone['lo']:
            tags.append('possible bearish demand breaker now acting as resistance')
            break
        if zone['kind'] == 'SUPPLY' and bull and tf.c[i] > zone['hi'] and tf.l[i] <= zone['hi'] and tf.c[i] > zone['hi']:
            tags.append('possible bullish supply breaker now acting as support')
            break
    if opposite and same:
        last_op = opposite[-1]
        last_same = same[-1]
        if last_same['i'] > last_op['i']:
            tags.append('structure reversal after opposing break')
    return tags

def session_liquidity_context(tf, i, d):
    if i < 0:
        return []
    ts = pd.Timestamp(tf.t_open[i]).tz_localize('UTC')
    day = ts.normalize()
    asian = (tf.t_open >= np.datetime64(day.to_datetime64())) & (tf.t_open < np.datetime64((day + pd.Timedelta(hours=7)).to_datetime64()))
    current = (tf.t_open >= np.datetime64(day.to_datetime64())) & (np.arange(tf.n) <= i)
    ix = np.where(asian & current)[0]
    if ix.size == 0 or ts.hour < 7:
        return []
    ah = float(tf.h[ix].max())
    al = float(tf.l[ix].min())
    price = float(tf.c[i])
    if d == BULL and tf.l[i] < al and price > al:
        return ['possible Asian-range sell-side sweep']
    if d == BEAR and tf.h[i] > ah and price < ah:
        return ['possible Asian-range buy-side sweep']
    if d == BULL and price > ah:
        return ['above Asian range; possible session continuation']
    if d == BEAR and price < al:
        return ['below Asian range; possible session continuation']
    return []

def _build_candidate(ctx, i1, i4, d, a1, strategy, ev, brk, zone):
    h1, h4 = (ctx.h1, ctx.h4)
    bull = d == BULL
    missing, notes = ([], [])
    s_h4, n_h4 = score_h4(h4, i4, d, zone)
    s_liq = score_liquidity(ev, i1)
    s_str = score_structure(h1, brk, i1)
    s_zone = score_zone(zone)
    notes += n_h4
    dr = dealing_range_position(h1, i1)
    context_tags = structure_confluences(h1, i1, d) + session_liquidity_context(h1, i1, d)
    if dr:
        aligned_range = dr['position'] == ('DISCOUNT' if bull else 'PREMIUM')
        if aligned_range:
            s_h4 = min(20, s_h4 + 2)
            notes.append(f"H1 dealing range in {dr['position'].lower()} (premium/discount alignment)")
        else:
            notes.append(f"H1 dealing range in {dr['position'].lower()} (not ideal for this direction)")
    for tag in context_tags:
        notes.append(tag)
    lbl = {'SWEEP': 'liquidity sweep', 'FAILED_BREAKOUT': 'failed breakout', 'RUN': 'liquidity run'}[ev['type']]
    notes.append(f"H1 {d.lower()} {lbl} at {ev['level']:.5f} ({i1 - ev['conf_i']} candles ago)")
    if brk is None:
        missing.append('H1 CHOCH' if strategy == 'REVERSAL' else 'H1 BOS')
    else:
        notes.append(f"H1 {brk['kind']} {brk['dir'].lower()} through {brk['level']:.5f} ({i1 - brk['i']} candles ago)")
    stop0 = None
    if zone is None:
        missing.append('supply/demand zone or FVG to trade from')
    else:
        zt = f"{zone['src']} {zone['kind'].lower()}" if zone['src'] == 'OB' else 'FVG'
        notes.append(f"{zt} {zone['lo']:.5f}-{zone['hi']:.5f}" + (' (fresh)' if zone['fresh'] else ' (retested)') + (' + FVG/OB overlap' if zone['overlap'] else ''))
        buf = STOP_BUFFER_ATR * a1
        if ev['type'] == 'RUN':
            stop0 = zone['lo'] - buf if bull else zone['hi'] + buf
        elif bull:
            stop0 = min(zone['lo'], ev['extreme']) - buf
        else:
            stop0 = max(zone['hi'], ev['extreme']) + buf
    return {'dir': d, 'strategy': strategy, 'ev': ev, 'brk': brk, 'zone': zone, 'a1': float(a1), 'stop0': None if stop0 is None else float(stop0), 'i1': i1, 'i4': i4, 'scores': {'h4': s_h4, 'liquidity': s_liq, 'structure': s_str, 'zone': s_zone}, 'notes': notes, 'missing': missing, 'anchor': str(h1.t_open[ev['conf_i']])}

def h1_candidates(ctx, i1, i4):
    h1, h4 = (ctx.h1, ctx.h4)
    if i1 < MIN_BARS['H1'] or i4 < MIN_BARS['H4']:
        return []
    a1 = h1.atr[i1]
    if not a1 > 0:
        return []
    price = float(h1.c[i1])
    out = []
    for d in (BULL, BEAR):
        bull = d == BULL
        sign = 1 if bull else -1
        evs = [e for e in h1.liq_between(i1 - max(REV_LOOKBACK, RUN_LOOKBACK) + 1, i1) if e['dir'] == d]
        for ev in evs[::-1][:4]:
            c0 = ev['conf_i']
            age = i1 - c0
            if ev['type'] == 'RUN':
                if age > RUN_LOOKBACK or int(h4.trend[i4]) != sign:
                    continue
                since = h1.c[ev['i0'] + 1:i1 + 1]
                if since.size and (bull and since.min() < ev['level'] - 0.1 * a1 or (not bull and since.max() > ev['level'] + 0.1 * a1)):
                    continue
                bos = [e for e in h1.events_between(ev['i0'] - 3, min(i1, c0 + 2)) if e['dir'] == d and e['kind'] == 'BOS']
                brk = bos[0] if bos else None
                strategy = 'CONTINUATION'
                zone = pick_zone(ctx, i1, i4, d, a1, price, anchor_i=ev['i0'], extreme=None)
            else:
                if age > REV_LOOKBACK:
                    continue
                seg = h1.l[c0 + 1:i1 + 1] if bull else h1.h[c0 + 1:i1 + 1]
                if seg.size and (bull and seg.min() < ev['extreme'] or (not bull and seg.max() > ev['extreme'])):
                    continue
                after = [e for e in h1.events_between(max(c0 + 1, i1 - MAX_BREAK_AGE), i1) if e['dir'] == d]
                chochs = [e for e in after if e['kind'] == 'CHOCH']
                brk = chochs[-1] if chochs else after[-1] if after else None
                if brk is not None and brk['kind'] == 'BOS' and (int(h4.trend[i4]) == sign):
                    strategy = 'CONTINUATION'
                else:
                    strategy = 'REVERSAL'
                zone = pick_zone(ctx, i1, i4, d, a1, price, anchor_i=c0, extreme=ev['extreme'])
            out.append(_build_candidate(ctx, i1, i4, d, a1, strategy, ev, brk, zone))
    return out

def _engulf(tf, i, bull):
    if i < 1 or i >= tf.n:
        return False
    po, pc, co, cc = (tf.o[i - 1], tf.c[i - 1], tf.o[i], tf.c[i])
    if bull:
        return bool(pc < po and cc > co and (co <= pc) and (cc >= po))
    return bool(pc > po and cc < co and (co >= pc) and (cc <= po))

def _ltf_break(tf, i, window, d, zone, a1):
    bull = d == BULL
    lo = max(0, i - window + 1)
    if bull:
        k = lo + int(np.argmin(tf.l[lo:i + 1]))
        tap = float(tf.l[k])
        tapped = tap <= zone['hi'] + 0.25 * a1
    else:
        k = lo + int(np.argmax(tf.h[lo:i + 1]))
        tap = float(tf.h[k])
        tapped = tap >= zone['lo'] - 0.25 * a1
    if not tapped:
        return None
    evs = [e for e in tf.events_between(k + 1, i) if e['dir'] == d]
    engulf = any((_engulf(tf, j, bull) for j in range(max(k + 1, i - 2), i + 1)))
    return {'k': k, 'tap': tap, 'ev': evs[-1] if evs else None, 'engulf': engulf}

def _finish(c):
    sc = c['scores']
    total = int(sum(sc.values()))
    c['score'] = total
    if c.get('invalid'):
        c['status'] = 'NONE'
    elif not c['missing'] and total >= MIN_SCORE:
        c['status'] = 'SIGNAL'
    elif total >= WATCH_SCORE:
        c['status'] = 'WATCHLIST'
    else:
        c['status'] = 'NONE'
    c['side'] = 'BUY' if c['dir'] == BULL else 'SELL'
    return c

def ltf_stage(ctx, cand, i15, i5):
    m15, m5, h1 = (ctx.m15, ctx.m5, ctx.h1)
    c = dict(cand)
    c['missing'] = list(cand['missing'])
    c['notes'] = list(cand['notes'])
    c['scores'] = dict(cand['scores'], ltf=0, room=0)
    c.update(entry=None, stop=None, tp=None, rr=None, entry_mode=None, room_r=None, room_note=None, invalid=None)
    z, d = (cand['zone'], cand['dir'])
    bull = d == BULL
    a1 = cand['a1']
    if i15 < MIN_BARS['M15'] or i5 < MIN_BARS['M5']:
        c['missing'].append('not enough M15/M5 data')
        return _finish(c)
    if z is None:
        return _finish(c)
    p5 = float(m5.c[i5])
    r15 = _ltf_break(m15, i15, LTF_WINDOW_M15, d, z, a1)
    r5 = _ltf_break(m5, i5, LTF_WINDOW_M5, d, z, a1)
    if r15 is None and r5 is None:
        c['missing'].append('price has not tapped the zone in the last 4h')
        return _finish(c)
    ltf, src_tf, src = (0, None, None)
    if r15 and r15['ev']:
        ltf += 8 if r15['ev']['kind'] == 'CHOCH' else 6
        c['notes'].append(f"M15 {r15['ev']['kind']} after zone tap")
        src_tf, src = (m15, r15)
    if r5 and r5['ev']:
        ltf += 4 if r5['ev']['kind'] == 'CHOCH' else 3
        c['notes'].append(f"M5 {r5['ev']['kind']} after zone tap")
        if src is None:
            src_tf, src = (m5, r5)
    confirmed = src is not None
    if r15 and r15['engulf'] or (r5 and r5['engulf']):
        if confirmed:
            ltf += 3
        c['notes'].append('engulfing candle on M15/M5')
    c['scores']['ltf'] = min(15, ltf)
    if not confirmed:
        c['missing'].append('M15/M5 structure shift (CHOCH/BOS) after the zone tap')
        return _finish(c)
    k, tap = (src['k'], src['tap'])
    i_src = i15 if src_tf is m15 else i5
    if bull:
        leg_hi = float(src_tf.h[k:i_src + 1].max())
        limit = leg_hi - 0.5 * (leg_hi - tap)
        mode, entry = ('MARKET', p5) if p5 <= limit else ('LIMIT', limit)
        stop = min(cand['stop0'], tap - 0.1 * a1)
        risk = entry - stop
    else:
        leg_lo = float(src_tf.l[k:i_src + 1].min())
        limit = leg_lo + 0.5 * (tap - leg_lo)
        mode, entry = ('MARKET', p5) if p5 >= limit else ('LIMIT', limit)
        stop = max(cand['stop0'], tap + 0.1 * a1)
        risk = stop - entry
    if risk <= 0:
        c['invalid'] = 'entry is beyond the stop'
        return _finish(c)
    if risk < MIN_STOP_ATR * a1:
        stop = entry - MIN_STOP_ATR * a1 if bull else entry + MIN_STOP_ATR * a1
        risk = MIN_STOP_ATR * a1
    if risk > MAX_STOP_ATR * a1:
        c['missing'].append(f'stop too wide ({risk / a1:.1f} H1 ATR)')
    tp = entry + MIN_RR * risk if bull else entry - MIN_RR * risk
    if bull and p5 >= tp or (not bull and p5 <= tp):
        c['invalid'] = 'target already reached'
    if bull and p5 <= stop or (not bull and p5 >= stop):
        c['invalid'] = 'price already beyond the stop'
    i1 = cand['i1']
    piv = h1.piv_hi if bull else h1.piv_lo
    room_r = None
    if piv.shape[0]:
        conf, px = (piv[:, 0], piv[:, 1])
        m = (conf <= i1) & (conf >= i1 - ROOM_LOOKBACK) & (px > entry if bull else px < entry)
        if m.any():
            tgt = float(px[m].min() if bull else px[m].max())
            room_r = abs(tgt - entry) / risk
    if room_r is None:
        c['scores']['room'] = 5
        c['room_note'] = 'No opposing swing level found in the lookback; available room is unverified.'
    elif room_r >= MIN_RR:
        c['scores']['room'] = 10
        c['room_note'] = f'Nearest opposing swing leaves approximately {room_r:.1f}R of room.'
    elif room_r >= 2.0:
        c['scores']['room'] = 5
        c['room_note'] = f'Nearest opposing swing leaves approximately {room_r:.1f}R; below the 3R target.'
    else:
        c['scores']['room'] = 0
        c['room_note'] = f'Nearest opposing swing leaves only {room_r:.1f}R; insufficient room for the 3R target.'
    c['room_r'] = room_r
    c.update(entry=float(entry), stop=float(stop), tp=float(tp), rr=MIN_RR, entry_mode=mode)
    return _finish(c)
_RANK = {'SIGNAL': 2, 'WATCHLIST': 1, 'NONE': 0}

def best_of(results):
    if not results:
        return None
    return max(results, key=lambda r: (_RANK[r['status']], r['score']))

def evaluate(ctx, now, h1_cache=None):
    t = now if isinstance(now, np.datetime64) else to_np_time(now)
    i4, i1 = (ctx.h4.idx_at(t), ctx.h1.idx_at(t))
    i15, i5 = (ctx.m15.idx_at(t), ctx.m5.idx_at(t))
    key = (i1, i4)
    if h1_cache is not None and h1_cache.get('key') == key:
        cands = h1_cache['cands']
    else:
        cands = h1_candidates(ctx, i1, i4)
        if h1_cache is not None:
            h1_cache['key'], h1_cache['cands'] = (key, cands)
    age_min = None
    stale = True
    if i5 >= 0:
        age_min = float((t - ctx.m5.t_close[i5]) / np.timedelta64(1, 'm'))
        stale = age_min > STALE_MINUTES
    results = [ltf_stage(ctx, c, i15, i5) for c in cands] if cands and (not stale) else []
    best = best_of(results)
    trend = int(ctx.h4.trend[i4]) if i4 >= 0 else 0
    return {'best': best, 'all': results, 'stale': stale, 'age_min': age_min, 'h4_trend': {1: BULL, -1: BEAR, 0: 'UNCLEAR'}[trend], 'idx': {'H4': i4, 'H1': i1, 'M15': i15, 'M5': i5}, 'price': float(ctx.m5.c[i5]) if i5 >= 0 else None, 'n_candidates': len(cands)}
TD_API_KEY = os.environ.get('TD_API_KEY')
NEWSAPI_KEY = os.environ.get('NEWSAPI_KEY')
FROM_EMAIL = os.environ.get('FOREX_FROM_EMAIL')
APP_PASSWORD = os.environ.get('FOREX_APP_PASSWORD')
TO_EMAILS = [x.strip() for x in os.environ.get('FOREX_TO_EMAILS', '').split(',') if x.strip()]
ACCOUNT_BALANCE = float(os.environ.get('ACCOUNT_BALANCE', '20.0'))
RISK_PER_TRADE_PCT = float(os.environ.get('RISK_PER_TRADE_PCT', '0.01'))
CONTRACT_SIZE = int(os.environ.get('CONTRACT_SIZE', '100000'))
MIN_LOT = 0.01
LOT_STEP = 0.01
PAIRS = [('EUR/USD', 'EUR', 'USD'), ('GBP/USD', 'GBP', 'USD'), ('USD/JPY', 'USD', 'JPY'), ('USD/CHF', 'USD', 'CHF'), ('AUD/USD', 'AUD', 'USD'), ('USD/CAD', 'USD', 'CAD')]
SIGNAL_LOG_FILE = os.environ.get('FOREX_SIGNAL_LOG_FILE', 'forex_signals_log.csv')
STATE_FILE = os.environ.get('FOREX_STATE_FILE', 'forex_signal_state.json')
STATE_KEEP_HOURS = 24
TD_SLEEP_SECONDS = float(os.environ.get('TD_SLEEP_SECONDS', '8.0'))
TD_MAX_RETRIES = int(os.environ.get('TD_MAX_RETRIES', '2'))
TD_RATE_LIMIT_WAIT = float(os.environ.get('TD_RATE_LIMIT_WAIT', '30.0'))
NEWS_SLEEP_SECONDS = float(os.environ.get('NEWS_SLEEP_SECONDS', '1.0'))
NEWS_LOOKBACK_HOURS = int(os.environ.get('NEWS_LOOKBACK_HOURS', '72'))
NEWS_MAX_KEYWORDS_PER_CCY = int(os.environ.get('NEWS_MAX_KEYWORDS', '2'))
TEST_MODE = os.environ.get('TEST_MODE', 'False').lower() in ('1', 'true', 'yes')
MIN_SCORE = int(os.environ.get('MIN_SCORE', MIN_SCORE))
MIN_RR = float(os.environ.get('MIN_RR', MIN_RR))
SIGNAL_VALID_HOURS = float(os.environ.get('SIGNAL_VALID_HOURS', SIGNAL_VALID_HOURS))
STALE_MINUTES = float(os.environ.get('STALE_MINUTES', STALE_MINUTES))
TIMEFRAMES = {'H4': ('4h', 300, 240), 'H1': ('1h', 500, 60), 'M15': ('15min', 400, 15), 'M5': ('5min', 600, 5)}
INTERVAL_MINUTES = {'5min': 5, '15min': 15, '30min': 30, '1h': 60, '4h': 240, '1day': 1440}
CURRENCY_NEWS_KEYWORDS = {'EUR': ['euro', 'European Central Bank'], 'USD': ['US dollar', 'Federal Reserve'], 'GBP': ['British pound', 'Bank of England'], 'JPY': ['Japanese yen', 'Bank of Japan'], 'CHF': ['Swiss franc', 'Swiss National Bank'], 'AUD': ['Australian dollar', 'Reserve Bank of Australia'], 'CAD': ['Canadian dollar', 'Bank of Canada']}
CURRENCY_NEWS_ANCHORS = {
    'EUR': ('euro', 'eurozone', 'euro area', 'european central bank', 'ecb'),
    'USD': ('us dollar', 'u.s. dollar', 'united states dollar', 'federal reserve', 'fed', 'usd', 'us treasury'),
    'GBP': ('british pound', 'pound sterling', 'sterling', 'bank of england', 'gbp'),
    'JPY': ('japanese yen', 'yen', 'bank of japan', 'boj', 'jpy'),
    'CHF': ('swiss franc', 'franc', 'swiss national bank', 'snb', 'chf'),
    'AUD': ('australian dollar', 'aussie dollar', 'reserve bank of australia', 'rba', 'aud'),
    'CAD': ('canadian dollar', 'loonie', 'bank of canada', 'boc', 'cad')
}
NEWS_MACRO_TERMS = (
    'inflation', 'interest rate', 'interest rates', 'rate cut', 'rate hike', 'central bank',
    'monetary policy', 'economic', 'economy', 'gdp', 'employment', 'unemployment', 'jobs report',
    'payroll', 'pmi', 'bond yield', 'bond yields', 'yield', 'forex', 'foreign exchange',
    'exchange rate', 'currency', 'currencies', 'trade balance', 'exports', 'imports',
    'growth', 'recession', 'policy decision', 'rate decision', 'strengthens', 'weakens',
    'rallies', 'slides', 'surges', 'falls', 'gains', 'currency market'
)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
_news_client = None
_vader = None
_currency_news_cache = {}

def validate_config():
    missing = [name for name, value in {'TD_API_KEY': TD_API_KEY, 'FOREX_FROM_EMAIL': FROM_EMAIL, 'FOREX_APP_PASSWORD': APP_PASSWORD, 'FOREX_TO_EMAILS': TO_EMAILS}.items() if not value]
    if missing and (not TEST_MODE):
        raise ValueError('Missing required GitHub Secrets/environment variables: ' + ', '.join(missing))
    if TEST_MODE and (not TD_API_KEY):
        raise ValueError('Missing required environment variable: TD_API_KEY')
    if ACCOUNT_BALANCE <= 0 or not 0 < RISK_PER_TRADE_PCT < 1:
        raise ValueError('ACCOUNT_BALANCE must be positive and RISK_PER_TRADE_PCT must be between 0 and 1.')
    if CONTRACT_SIZE <= 0:
        raise ValueError('CONTRACT_SIZE must be positive.')
    if MIN_RR < 3.0:
        raise ValueError('MIN_RR cannot be below 3.0:1.')

def redact(value):
    text = str(value)
    for secret in (TD_API_KEY, NEWSAPI_KEY, APP_PASSWORD):
        if secret:
            text = text.replace(secret, '***')
    return text

def td_time_series(symbol, interval, outputsize, extra_params=None):
    url = 'https://api.twelvedata.com/time_series'
    params = {'symbol': symbol, 'interval': interval, 'outputsize': outputsize, 'format': 'JSON', 'timezone': 'UTC'}
    if extra_params:
        params.update(extra_params)
    headers = {'Authorization': f'apikey {TD_API_KEY}'}
    last_error = {'kind': 'other', 'error': 'no attempt made'}
    for attempt in range(TD_MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=25)
        except Exception as exc:
            return (None, {'kind': 'network', 'error': redact(exc)})
        try:
            payload = response.json()
        except ValueError:
            payload = {'body': response.text[:300]}
        code = payload.get('code') if isinstance(payload, dict) else None
        if response.status_code == 429 or code == 429:
            last_error = {'kind': 'rate_limit', 'http_status': response.status_code, 'response': redact(payload)}
            if attempt < TD_MAX_RETRIES:
                wait = TD_RATE_LIMIT_WAIT * (attempt + 1)
                logging.warning('Twelve Data rate limit for %s %s; waiting %.0fs', symbol, interval, wait)
                time.sleep(wait)
                continue
            return (None, last_error)
        if isinstance(payload, dict) and isinstance(payload.get('values'), list):
            return (payload['values'], None)
        message = str(payload.get('message', '')).lower() if isinstance(payload, dict) else ''
        kind = 'symbol' if 'symbol' in message or code == 404 else 'other'
        return (None, {'kind': kind, 'http_status': response.status_code, 'response': redact(payload)})
    return (None, last_error)

def values_to_df(values):
    rows, skipped = ([], 0)
    for item in values or []:
        try:
            stamp = item.get('datetime')
            if stamp is None:
                skipped += 1
                continue
            date = pd.to_datetime(stamp, utc=True, errors='coerce')
            if pd.isna(date):
                skipped += 1
                continue
            o, h, l, c = (float(item['open']), float(item['high']), float(item['low']), float(item['close']))
            if not all((np.isfinite(v) for v in (o, h, l, c))):
                skipped += 1
                continue
            rows.append({'date': date, 'open': o, 'high': h, 'low': l, 'close': c})
        except (TypeError, ValueError, KeyError, AttributeError):
            skipped += 1
    if skipped:
        logging.warning('Skipped %d unusable candle rows', skipped)
    if not rows:
        return pd.DataFrame(columns=['date', 'open', 'high', 'low', 'close'])
    return pd.DataFrame(rows).sort_values('date').drop_duplicates('date', keep='last').reset_index(drop=True)

def drop_incomplete_latest_candle(df, interval):
    minutes = INTERVAL_MINUTES.get(interval)
    if minutes is None:
        logging.warning('Unknown interval %s: cannot check for an incomplete latest candle', interval)
        return df
    if len(df) < 3:
        return df
    latest = df.iloc[-1]['date']
    if pd.isna(latest):
        return df
    if latest + pd.Timedelta(minutes=minutes) > pd.Timestamp.now(tz='UTC'):
        return df.iloc[:-1].reset_index(drop=True)
    return df

def fetch_timeframe(base, quote, interval, outputsize):
    symbol = f'{base}/{quote}'
    values, error = td_time_series(symbol, interval, outputsize)
    time.sleep(TD_SLEEP_SECONDS)
    if values is None and error and (error.get('kind') == 'symbol'):
        retry_values, _ = td_time_series(f'{base}{quote}', interval, outputsize)
        time.sleep(TD_SLEEP_SECONDS)
        if retry_values is not None:
            values = retry_values
    if values is None:
        return (None, error)
    df = values_to_df(values)
    if df.empty:
        return (None, {'error': 'API returned no usable OHLC candles', 'symbol': symbol, 'interval': interval})
    return (drop_incomplete_latest_candle(df, interval), None)

def quote_to_usd(base, quote, price):
    if quote == 'USD':
        return 1.0
    if base == 'USD' and price and (price > 0):
        return 1.0 / price
    return None

def position_size(entry, stop, conversion, balance=None, risk_pct=None):
    balance = ACCOUNT_BALANCE if balance is None else float(balance)
    risk_pct = RISK_PER_TRADE_PCT if risk_pct is None else float(risk_pct)
    risk_cash = balance * risk_pct
    dist = abs(entry - stop)
    if dist <= 0 or conversion is None or conversion <= 0:
        return None
    loss_per_lot = dist * CONTRACT_SIZE * conversion
    raw = risk_cash / loss_per_lot
    lots = math.floor(raw / LOT_STEP + 1e-09) * LOT_STEP
    lots = round(lots, 2) if lots >= MIN_LOT - 1e-12 else 0.0
    min_loss = MIN_LOT * loss_per_lot
    return {'risk_cash': risk_cash, 'loss_per_lot': loss_per_lot, 'raw_lots': raw, 'lots': lots, 'units': int(round(lots * CONTRACT_SIZE)), 'min_lot_loss': min_loss, 'min_lot_pct': min_loss / balance * 100.0}

def load_state():
    try:
        with open(STATE_FILE, 'r', encoding='utf-8') as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def save_state(state):
    try:
        with open(STATE_FILE, 'w', encoding='utf-8') as handle:
            json.dump(state, handle, indent=1)
    except OSError as exc:
        logging.warning('Could not write signal state: %s', exc)

def signal_key(pair, best):
    return f"{pair}|{best['dir']}|{best['strategy']}|{best['anchor']}"

def outcome_since(frames, rec):
    m5 = frames['M5'].copy()
    issued = pd.Timestamp(rec['issued'])
    expires = pd.Timestamp(rec['expires'])
    m5 = m5[(m5['date'] >= issued) & (m5['date'] < expires)].sort_values('date')
    if m5.empty:
        return 'expired (no valid candles)' if pd.Timestamp.now(tz='UTC') >= expires else 'pending'
    bull = rec['dir'] == BULL
    filled = False
    for row in m5.itertuples(index=False):
        op, hi, lo = float(row.open), float(row.high), float(row.low)
        if not filled:
            if rec['entry_mode'] == 'MARKET':
                filled = True
            elif (lo <= rec['entry']) if bull else (hi >= rec['entry']):
                filled = True
            else:
                if (hi >= rec['tp']) if bull else (lo <= rec['tp']):
                    return 'cancelled (target reached before entry)'
                continue
        stop_hit = lo <= rec['stop'] if bull else hi >= rec['stop']
        target_hit = hi >= rec['tp'] if bull else lo <= rec['tp']
        if stop_hit:
            return 'stop level reached'
        if target_hit:
            return 'target reached'
    if filled:
        return 'entry filled; neither stop nor target reached yet'
    return 'waiting for limit fill' if pd.Timestamp.now(tz='UTC') < expires else 'expired (limit not filled)'

def apply_state(pair, best, frames, state, now):
    key = signal_key(pair, best)
    valid = timedelta(hours=SIGNAL_VALID_HOURS)
    rec = state.get(key)
    if rec is None:
        state[key] = {'pair': pair, 'dir': best['dir'], 'side': best['side'], 'strategy': best['strategy'], 'issued': now.isoformat(), 'expires': (now + valid).isoformat(), 'entry': best['entry'], 'stop': best['stop'], 'tp': best['tp'], 'entry_mode': best['entry_mode'], 'score': best['score']}
        return ('NEW', state[key])
    issued = pd.Timestamp(rec['issued'])
    expires = pd.Timestamp(rec['expires'])
    if now < expires:
        return ('ACTIVE', rec)
    return ('EXPIRED', rec)

def prune_state(state, now):
    keep = timedelta(hours=STATE_KEEP_HOURS)
    for key in [k for k, v in state.items() if now - pd.Timestamp(v['issued']) > keep]:
        del state[key]

def _get_news():
    global _news_client, _vader
    if _news_client is None and NEWSAPI_KEY:
        try:
            from newsapi import NewsApiClient
            _news_client = NewsApiClient(api_key=NEWSAPI_KEY)
        except ImportError:
            logging.warning('newsapi-python is not installed; news sentiment disabled')
    if _vader is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _vader = SentimentIntensityAnalyzer()
        except ImportError:
            logging.warning('vaderSentiment is not installed; news sentiment disabled')
    return (_news_client, _vader)

def relevant_currency_article(currency, title, description):
    combined = f'{title} {description}'.lower()
    anchors = CURRENCY_NEWS_ANCHORS.get(currency, ())
    has_currency_reference = any(term in combined for term in anchors)
    has_macro_context = any(term in combined for term in NEWS_MACRO_TERMS)
    return has_currency_reference and has_macro_context


def fetch_news_for_keyword(keyword, currency, hours=72, page_size=6):
    client, vader = _get_news()
    if client is None or vader is None:
        return (None, [])
    try:
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        start = end - timedelta(hours=hours)
        response = client.get_everything(q=keyword, language='en', from_param=start.isoformat(timespec='seconds'), to=end.isoformat(timespec='seconds'), sort_by='publishedAt', page_size=page_size)
        scores, heads = ([], [])
        for art in response.get('articles', []):
            title = (art.get('title') or '').strip()
            description = (art.get('description') or '').strip()
            text = f'{title} {description}'.strip()
            if not text or not relevant_currency_article(currency, title, description):
                continue
            comp = vader.polarity_scores(text)['compound']
            scores.append(comp)
            heads.append((title, comp, art.get('url', '')))
        return (sum(scores) / len(scores) if scores else None, heads)
    except Exception as exc:
        logging.warning('NewsAPI issue for %s: %s', keyword, redact(exc))
        return (None, [])

def currency_sentiment(ccy):
    if ccy in _currency_news_cache:
        return _currency_news_cache[ccy]
    scores, heads, seen = ([], [], set())
    for kw in CURRENCY_NEWS_KEYWORDS.get(ccy, [ccy])[:NEWS_MAX_KEYWORDS_PER_CCY]:
        _, arts = fetch_news_for_keyword(kw, ccy, hours=NEWS_LOOKBACK_HOURS)
        if _news_client is not None:
            time.sleep(NEWS_SLEEP_SECONDS)
        for title, comp, url in arts:
            key = url or title.casefold()
            if key in seen:
                continue
            seen.add(key)
            scores.append(comp)
            heads.append((f'[{ccy}] {title}', comp, url))
    res = (float(np.mean(scores)) if scores else None, heads[:4])
    _currency_news_cache[ccy] = res
    return res

def pair_sentiment(base, quote):
    if not NEWSAPI_KEY:
        return (None, [])
    b, bh = currency_sentiment(base)
    q, qh = currency_sentiment(quote)
    if b is None and q is None:
        return (None, [])
    return ((b or 0.0) - (q or 0.0), bh[:3] + qh[:3])

def sentiment_label(score):
    if score is None:
        return 'no news data'
    word = 'bullish for the pair' if score >= 0.2 else 'bearish for the pair' if score <= -0.2 else 'neutral'
    return f'{word} ({score:+.2f})'

def analyze_pair(pair_name, base, quote):
    frames, errors = ({}, {})
    for label, (interval, size, _) in TIMEFRAMES.items():
        df, err = fetch_timeframe(base, quote, interval, size)
        if df is None:
            errors[label] = err
        else:
            frames[label] = df
    need = {k: MIN_BARS[k] for k in TIMEFRAMES}
    short = [k for k in TIMEFRAMES if k not in frames or len(frames[k]) < need[k]]
    if short:
        return (None, frames, redact(f"{pair_name}: missing/insufficient data for {', '.join(short)}; API details: {errors}"))
    ctx = Ctx(frames)
    now = pd.Timestamp.now(tz='UTC')
    res = evaluate(ctx, now)
    res['pair'] = pair_name
    res['news'] = pair_sentiment(base, quote)
    res['conversion'] = quote_to_usd(base, quote, res['price'])
    return (res, frames, None)

def log_signal(row):
    fields = ['generated_utc', 'pair', 'status', 'side', 'strategy', 'score', 'entry_mode', 'entry', 'stop', 'target', 'lots', 'expires_utc', 'state']
    new_file = not os.path.exists(SIGNAL_LOG_FILE)
    try:
        with open(SIGNAL_LOG_FILE, 'a', newline='', encoding='utf-8') as handle:
            w = csv.DictWriter(handle, fieldnames=fields)
            if new_file:
                w.writeheader()
            w.writerow({k: row.get(k, '') for k in fields})
    except OSError as exc:
        logging.warning('Could not write signal log: %s', exc)

def fmt_px(x):
    return f'{x:.3f}' if x is not None and x > 20 else f'{x:.5f}'

def pair_block(res, frames, state, now):
    lines = []
    best = res['best']
    age = f"{res['age_min']:.0f} min ago" if res['age_min'] is not None else 'n/a'
    lines.append(f"{res['pair']} | price {fmt_px(res['price'])} | latest closed M5 candle {age}")
    lines.append(f"  H4 trend: {res['h4_trend']}")
    log = {'generated_utc': now.isoformat(timespec='seconds'), 'pair': res['pair']}
    if res['stale']:
        lines.append('  Decision: HOLD (market data is stale; the market is probably closed)')
        log.update(status='HOLD')
    elif best is None or best['status'] == 'NONE':
        lines.append('  Decision: HOLD (no developing setup)')
        log.update(status='HOLD')
    else:
        sc = best['scores']
        sig_state = None
        size = position_size(best['entry'], best['stop'], res['conversion']) if best.get('entry') is not None and best.get('stop') is not None else None
        executable = best['status'] == 'SIGNAL' and size is not None and size['lots'] >= MIN_LOT
        if executable:
            sig_state, rec = apply_state(res['pair'], best, frames, state, now)
        label = best['status']
        if best['status'] == 'SIGNAL' and not executable:
            label = 'WATCHLIST (valid setup; below minimum-lot risk limit)'
        elif executable:
            label = f"{best['side']} SIGNAL" + (' (already reported, still valid)' if sig_state == 'ACTIVE' else ' (issued earlier, validity window over)' if sig_state == 'EXPIRED' else '')
        lines.append(f"  Decision: {label} | {best['strategy']} | score {best['score']}/100")
        lines.append(f"  Score: H4 {sc['h4']}/20 | liquidity {sc['liquidity']}/20 | structure {sc['structure']}/20 | zone {sc['zone']}/15 | LTF confirmation {sc.get('ltf', 0)}/15 | room {sc.get('room', 0)}/10")
        if best.get('room_note'):
            lines.append(f"  Room assessment: {best['room_note']}")
        for n in best['notes']:
            lines.append(f'    - {n}')
        if best['status'] != 'SIGNAL' and best['missing']:
            lines.append('  Still missing: ' + '; '.join(best['missing']))
        log.update(status='SIGNAL' if executable else ('WATCHLIST' if best['status'] == 'SIGNAL' else best['status']), side=best['side'], strategy=best['strategy'], score=best['score'], state=sig_state or '')
        if executable and sig_state in ('NEW', 'ACTIVE'):
            rec = state[signal_key(res['pair'], best)]
            lines.append('  Trade plan (approximate; verify spread, contract size and minimum lot with your broker):')
            lines.append(f"    Side: {best['side']} | order: {best['entry_mode']}")
            lines.append(f"    Entry: {fmt_px(best['entry'])}")
            lines.append(f"    Stop loss: {fmt_px(best['stop'])}")
            lines.append(f"    Take profit: {fmt_px(best['tp'])} (RR {best['rr']:.1f}:1)")
            lines.append(f"    Issued: {rec['issued'][:16].replace('T', ' ')} UTC | EXPIRES: {rec['expires'][:16].replace('T', ' ')} UTC ({SIGNAL_VALID_HOURS:g}h validity; cancel if not filled by then)")
            lines.append(f'    Status since issue: {outcome_since(frames, rec)}')
            if size is None:
                lines.append('    Size: unavailable (USD conversion missing)')
            elif size['lots'] > 0:
                lines.append(f"    Size for {RISK_PER_TRADE_PCT * 100:.1f}% risk of ${ACCOUNT_BALANCE:.2f} (${size['risk_cash']:.2f}): {size['lots']:.2f} lots ({size['units']} units)")
            else:
                lines.append(f"    Size: {RISK_PER_TRADE_PCT * 100:.1f}% of ${ACCOUNT_BALANCE:.2f} is ${size['risk_cash']:.2f}, which is below what the minimum {MIN_LOT:.2f} lot would risk here (about ${size['min_lot_loss']:.2f}, {size['min_lot_pct']:.0f}% of the balance). Skip it, or use an account/contract size where {MIN_LOT:.2f} lot risks no more than the budget.")
            log.update(entry_mode=best['entry_mode'], entry=best['entry'], stop=best['stop'], target=best['tp'], lots=(size or {}).get('lots', ''), expires_utc=rec['expires'])
        elif best['status'] == 'SIGNAL' and not executable:
            if size is None:
                lines.append('  No trade plan: USD conversion or valid position sizing is unavailable.')
            else:
                lines.append(f"  No trade plan: minimum {MIN_LOT:.2f} lot would risk about ${size['min_lot_loss']:.2f} ({size['min_lot_pct']:.1f}% of balance), above the {RISK_PER_TRADE_PCT * 100:.1f}% risk cap.")
        elif executable and best['status'] == 'SIGNAL':
            lines.append(f'  This setup was already issued and its {SIGNAL_VALID_HOURS:g}h validity window has ended; no new trade plan is given for it.')
    score, heads = res['news']
    if NEWSAPI_KEY:
        lines.append(f'  News sentiment (context only): {sentiment_label(score)}')
        for title, comp, url in heads[:3]:
            lines.append(f'    - {title} ({comp:+.2f}) {url}')
    log_signal(log)
    return lines

def build_report():
    now = pd.Timestamp.now(tz='UTC')
    state = load_state()
    prune_state(state, now)
    out = [f"MULTI-TIMEFRAME FOREX REPORT — {now.strftime('%Y-%m-%d %H:%M UTC')}", 'Strategy: liquidity-led H4/H1 context -> sweeps/runs/fakeouts, BOS/CHOCH, supply/demand, FVG, premium/discount, session liquidity and structure retests -> M15/M5 confirmation', f'Setups: reversal and continuation, scored out of 100 (signal needs {MIN_SCORE}+ plus every required element).', f'Risk: {RISK_PER_TRADE_PCT * 100:.1f}% of a ${ACCOUNT_BALANCE:.2f} reference balance; minimum {MIN_RR:g}:1 reward:risk.', f'Every signal is valid for {SIGNAL_VALID_HOURS:g} hours from issue. This report does not place trades.', '=' * 65, '']
    for pair_name, base, quote in PAIRS:
        try:
            res, frames, error = analyze_pair(pair_name, base, quote)
            if error:
                out += [error, '']
                continue
            out += pair_block(res, frames, state, now)
            out.append('')
        except Exception as exc:
            logging.exception('Analysis failed for %s', pair_name)
            out += [f'{pair_name}: analysis error — {redact(exc)}', '']
    active = [(k, v) for k, v in state.items() if pd.Timestamp(v['expires']) > now]
    if active:
        out.append('Signals currently inside their validity window:')
        for k, v in active:
            out.append(f"  {v['pair']} {v['side']} ({v['strategy']}, score {v['score']}) entry {fmt_px(v['entry'])} stop {fmt_px(v['stop'])} target {fmt_px(v['tp'])} — expires {v['expires'][:16].replace('T', ' ')} UTC")
        out.append('')
    save_state(state)
    out.append('IMPORTANT: Signals are rule-based research suggestions, not predictions. Test on a demo account and check spreads, slippage, contract size and minimum lot before any live use. Past backtest results do not guarantee future results.')
    return '\n'.join(out) + '\n'

def send_email(body):
    if TEST_MODE:
        logging.info('TEST_MODE enabled — email suppressed.')
        return
    message = MIMEMultipart()
    message['From'] = FROM_EMAIL
    message['To'] = ', '.join(TO_EMAILS)
    message['Subject'] = 'Multi-Timeframe Forex Analysis Report'
    message.attach(MIMEText(body, 'plain', 'utf-8'))
    try:
        with smtplib.SMTP('smtp.gmail.com', 587, timeout=30) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(FROM_EMAIL, APP_PASSWORD)
            server.send_message(message)
        logging.info('Email sent successfully.')
    except Exception as exc:
        logging.error('Email delivery failed: %s', redact(exc))
        raise

def main():
    validate_config()
    report = build_report()
    print(report)
    send_email(report)
SPREAD = {'EUR/USD': 0.0001, 'GBP/USD': 0.00012, 'USD/JPY': 0.01, 'USD/CHF': 0.00015, 'AUD/USD': 0.00012, 'USD/CAD': 0.00015}
PIP = {'USD/JPY': 0.01}
MAX_HOLD_M5 = 5 * 288
INTERVALS = {'H4': '4h', 'H1': '1h', 'M15': '15min', 'M5': '5min'}
WARMUP_DAYS = 30

def load_cache(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'], utc=True)
    return df.sort_values('date').drop_duplicates('date', keep='last').reset_index(drop=True)

def download(symbol, interval, start_ts, path, offline):
    cached = load_cache(path)
    if offline:
        return cached
    bound = start_ts
    if cached is not None and len(cached) and (cached['date'].iloc[0] <= start_ts + pd.Timedelta(days=10)):
        bound = cached['date'].iloc[-1]
    end, parts, calls = (None, [], 0)
    while True:
        extra = {'end_date': end.strftime('%Y-%m-%d %H:%M:%S')} if end is not None else None
        values, err = td_time_series(symbol, interval, 5000, extra)
        calls += 1
        time.sleep(TD_SLEEP_SECONDS)
        if values is None:
            print(f'    ! {symbol} {interval}: {redact(err)}')
            break
        df = values_to_df(values)
        if df.empty:
            break
        parts.append(df)
        oldest = df['date'].iloc[0]
        if oldest <= bound or len(df) < 4900:
            break
        end = oldest - pd.Timedelta(seconds=1)
    frames = ([cached] if cached is not None else []) + parts
    if not frames:
        return None
    merged = pd.concat(frames).sort_values('date').drop_duplicates('date', keep='last').reset_index(drop=True)
    merged = drop_incomplete_latest_candle(merged, interval)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    merged.to_csv(path, index=False)
    print(f"    {symbol} {interval}: {len(merged)} candles ({calls} API calls) {merged['date'].iloc[0].date()} -> {merged['date'].iloc[-1].date()}")
    return merged

def simulate(m5, sig, t_signal):
    start = int(np.searchsorted(m5.t_open, t_signal, side='left'))
    expiry = t_signal + np.timedelta64(int(SIGNAL_VALID_HOURS * 60), 'm')
    bull = sig['dir'] == BULL
    planned, stop, target = (float(sig['entry']), float(sig['stop']), float(sig['tp']))
    filled, fill_k, fill_entry = (False, None, None)
    exit_px, reason, exit_k = (None, None, None)
    for k in range(start, m5.n):
        if not filled and m5.t_open[k] >= expiry:
            return {'result': 'EXPIRED', 'end': m5.t_open[k]}
        if not filled:
            if sig['entry_mode'] == 'MARKET':
                fill_entry = float(m5.o[k])
                if (fill_entry <= stop if bull else fill_entry >= stop) or (fill_entry >= target if bull else fill_entry <= target):
                    return {'result': 'CANCELLED', 'end': m5.t_open[k]}
                actual_risk = abs(fill_entry - stop)
                actual_reward = target - fill_entry if bull else fill_entry - target
                if actual_risk <= 0 or actual_reward / actual_risk < MIN_RR:
                    return {'result': 'CANCELLED', 'end': m5.t_open[k]}
                filled, fill_k = (True, k)
            else:
                touched = m5.l[k] <= planned if bull else m5.h[k] >= planned
                if not touched:
                    target_before_fill = m5.h[k] >= target if bull else m5.l[k] <= target
                    if target_before_fill:
                        return {'result': 'CANCELLED', 'end': m5.t_open[k]}
                    continue
                fill_entry = planned
                filled, fill_k = (True, k)
        risk = abs(fill_entry - stop)
        if risk <= 0:
            return {'result': 'CANCELLED', 'end': m5.t_open[k]}
        sl_hit = m5.l[k] <= stop if bull else m5.h[k] >= stop
        tp_hit = m5.h[k] >= target if bull else m5.l[k] <= target
        if sl_hit:
            exit_px, reason, exit_k = (stop, 'SL', k)
            break
        if tp_hit:
            exit_px, reason, exit_k = (target, 'TP', k)
            break
        if k - fill_k >= MAX_HOLD_M5:
            exit_px, reason, exit_k = (float(m5.c[k]), 'TIMEOUT', k)
            break
    if not filled:
        return {'result': 'EXPIRED', 'end': m5.t_open[-1] if m5.n else t_signal}
    if exit_k is None:
        exit_k, exit_px, reason = (m5.n - 1, float(m5.c[-1]), 'DATA_END')
    risk = abs(fill_entry - stop)
    gross_r = (exit_px - fill_entry if bull else fill_entry - exit_px) / risk
    return {'result': 'FILLED', 'reason': reason, 'fill_time': m5.t_open[fill_k], 'end': m5.t_close[exit_k], 'gross_r': gross_r, 'risk': risk, 'fill_entry': fill_entry}

def run_pair(pair, frames, eval_start, extra_cost, balance=ACCOUNT_BALANCE, risk_pct=RISK_PER_TRADE_PCT):
    ctx = Ctx(frames)
    m15 = ctx.m15
    pos = int(np.searchsorted(m15.t_close, to_np_time(eval_start), side='left'))
    cache, used, trades = ({}, set(), [])
    counts = {'signals': 0, 'expired': 0, 'cancelled': 0, 'untradeable': 0}
    spread = SPREAD.get(pair, 0.0002) + extra_cost
    while pos < m15.n:
        t = m15.t_close[pos]
        res = evaluate(ctx, t, cache)
        best = res['best']
        if best is None or best['status'] != 'SIGNAL':
            pos += 1
            continue
        key = f"{best['dir']}|{best['strategy']}|{best['anchor']}"
        if key in used:
            pos += 1
            continue
        used.add(key)
        counts['signals'] += 1
        sim = simulate(ctx.m5, best, t)
        if sim['result'] != 'FILLED':
            counts['expired' if sim['result'] == 'EXPIRED' else 'cancelled'] += 1
            pos = max(pos + 1, int(np.searchsorted(m15.t_close, sim['end'], side='left')))
            continue
        conversion = quote_to_usd(pair.split('/')[0], pair.split('/')[1], sim['fill_entry'])
        size = position_size(sim['fill_entry'], best['stop'], conversion, balance, risk_pct)
        if size is None or size['lots'] < MIN_LOT:
            counts['untradeable'] += 1
            pos = max(pos + 1, int(np.searchsorted(m15.t_close, sim['end'], side='left')))
            continue
        net_r = sim['gross_r'] - spread / sim['risk']
        trades.append({'pair': pair, 'side': best['side'], 'strategy': best['strategy'], 'score': best['score'], 'signal_time': str(pd.Timestamp(t)), 'fill_time': str(pd.Timestamp(sim['fill_time'])), 'exit_time': str(pd.Timestamp(sim['end'])), 'entry_mode': best['entry_mode'], 'entry': sim['fill_entry'], 'planned_entry': best['entry'], 'stop': best['stop'], 'target': best['tp'], 'lots': size['lots'], 'exit_reason': sim['reason'], 'gross_r': round(sim['gross_r'], 3), 'cost_r': round(spread / sim['risk'], 3), 'r': round(net_r, 3), 'risk_in_pips': round(sim['risk'] / PIP.get(pair, 0.0001), 1)})
        pos = max(pos + 1, int(np.searchsorted(m15.t_close, sim['end'], side='left')))
    return (trades, counts)

def stats(rs):
    rs = np.asarray(rs, dtype=float)
    if rs.size == 0:
        return None
    cum = np.cumsum(rs)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    gains, losses = (rs[rs > 0].sum(), -rs[rs < 0].sum())
    return {'n': int(rs.size), 'win%': float((rs > 0).mean() * 100), 'avgR': float(rs.mean()), 'totalR': float(cum[-1]), 'PF': float(gains / losses) if losses > 0 else float('inf'), 'maxDD_R': float((peak - cum).max())}

def fmt_stats(label, s):
    if s is None:
        return f'  {label:<24} no trades'
    pf = 'inf' if math.isinf(s['PF']) else f"{s['PF']:.2f}"
    return f"  {label:<24} n={s['n']:<4} win {s['win%']:5.1f}%  avgR {s['avgR']:+.2f}  totalR {s['totalR']:+7.1f}  PF {pf:>5}  maxDD {s['maxDD_R']:.1f}R"

def dollar_curve(df, balance, risk_pct):
    eq, peak, max_dd = (balance, balance, 0.0)
    for r in df.sort_values('exit_time')['r']:
        eq *= max(0.0, 1 + risk_pct * r)
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak)
    return (eq, max_dd * 100)

def backtest_report(trades_df, counts, args, data_info):
    L = []
    L.append('=' * 70)
    L.append(f'BACKTEST  {args.years:g} years | MIN_SCORE {MIN_SCORE} | RR {MIN_RR:g}:1 | signal valid {SIGNAL_VALID_HOURS:g}h | spread costs included')
    L.append('=' * 70)
    for line in data_info:
        L.append(line)
    sig = sum((c['signals'] for c in counts.values()))
    exp = sum((c['expired'] for c in counts.values()))
    can = sum((c['cancelled'] for c in counts.values()))
    untradeable = sum((c.get('untradeable', 0) for c in counts.values()))
    L.append(f'Signals issued: {sig} | filled: {len(trades_df)} | expired unfilled: {exp} | cancelled before fill: {can} | excluded by minimum-lot risk cap: {untradeable}')
    if trades_df.empty:
        L.append('No filled trades in the tested period.')
        return '\n'.join(L)
    df = trades_df.copy()
    df['exit_time'] = pd.to_datetime(df['exit_time'])
    df['year_month'] = df['exit_time'].dt.to_period('M').astype(str)
    L.append('')
    L.append(fmt_stats('ALL TRADES', stats(df['r'])))
    L.append('')
    L.append('By pair:')
    for k, g in df.groupby('pair'):
        L.append(fmt_stats(k, stats(g['r'])))
    L.append('By strategy:')
    for k, g in df.groupby('strategy'):
        L.append(fmt_stats(k, stats(g['r'])))
    L.append('By side:')
    for k, g in df.groupby('side'):
        L.append(fmt_stats(k, stats(g['r'])))
    L.append('By score bucket:')
    for lo, hi in ((70, 79), (80, 89), (90, 100)):
        g = df[(df['score'] >= lo) & (df['score'] <= hi)]
        L.append(fmt_stats(f'score {lo}-{hi}', stats(g['r'])))
    L.append('By period (stability check):')
    mid = df['exit_time'].min() + (df['exit_time'].max() - df['exit_time'].min()) / 2
    L.append(fmt_stats('first half', stats(df[df['exit_time'] <= mid]['r'])))
    L.append(fmt_stats('second half', stats(df[df['exit_time'] > mid]['r'])))
    for y, g in df.groupby(df['exit_time'].dt.year):
        L.append(fmt_stats(f'year {y}', stats(g['r'])))
    L.append('Exit reasons: ' + ', '.join((f'{k}={v}' for k, v in df['exit_reason'].value_counts().items())))
    end_eq, dd = dollar_curve(df, args.balance, args.risk)
    L.append('')
    L.append(f'Theoretical compounded equity at {args.risk * 100:.1f}% risk per trade: ${args.balance:.2f} -> ${end_eq:.2f}, max drawdown {dd:.1f}%')
    L.append('This compounded curve is an R-based illustration, not a broker-executable result; actual lot rounding, minimum volume, margin and contract specifications can change it.')
    L.append('')
    L.append('Read this carefully:')
    L.append('  * Thresholds were not optimised on this data, but you are still seeing one historical path.')
    L.append('  * Compare the first and second half. A strategy that only works in one half is fragile.')
    L.append('  * Signals below the configured minimum-lot risk budget are excluded from executable backtest trades.')
    L.append('  * Real fills are worse than the spread model (slippage, news spikes, rejected orders).')
    L.append('  * Fewer than ~100 trades means the averages above are statistically weak.')
    return '\n'.join(L)

def backtest_main():
    ap = argparse.ArgumentParser(description='Forex scanner and backtester. Use --backtest for the backtest.', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--years', type=float, default=2.0)
    ap.add_argument('--pairs', default='', help='comma list, e.g. "EUR/USD,GBP/USD" (default: all)')
    ap.add_argument('--cache-dir', default='backtest_cache')
    ap.add_argument('--out-dir', default='backtest_output')
    ap.add_argument('--offline', action='store_true', help='use cached candles only')
    ap.add_argument('--balance', type=float, default=ACCOUNT_BALANCE)
    ap.add_argument('--risk', type=float, default=RISK_PER_TRADE_PCT)
    ap.add_argument('--extra-cost-pips', type=float, default=0.0, help='extra slippage per trade, in pips')
    args = ap.parse_args()
    if not args.offline and (not TD_API_KEY):
        sys.exit('TD_API_KEY is not set (or use --offline with a populated --cache-dir).')
    wanted = {p.strip().upper() for p in args.pairs.split(',') if p.strip()}
    pairs = [p for p in PAIRS if not wanted or p[0] in wanted]
    end_ts = pd.Timestamp.now(tz='UTC')
    eval_start = end_ts - pd.Timedelta(days=round(365.25 * args.years))
    data_start = eval_start - pd.Timedelta(days=WARMUP_DAYS)
    all_trades, counts, info = ([], {}, [])
    for pair, base, quote in pairs:
        print(f'{pair}:')
        frames, ok = ({}, True)
        for tf, interval in INTERVALS.items():
            path = os.path.join(args.cache_dir, f'{base}{quote}_{interval}.csv')
            df = download(pair, interval, data_start, path, args.offline)
            if df is None or df.empty:
                print(f'    no data for {pair} {interval}; skipping pair')
                ok = False
                break
            frames[tf] = df[df['date'] >= data_start].reset_index(drop=True)
        if not ok:
            continue
        span_start = frames['M5']['date'].iloc[0]
        gap = (span_start - data_start).days
        info.append(f"{pair}: M5 data from {span_start.date()} to {frames['M5']['date'].iloc[-1].date()}" + (f'  (WARNING: {gap} days shorter than requested)' if gap > 10 else ''))
        t0 = time.time()
        pip = PIP.get(pair, 0.0001)
        trades, cnt = run_pair(pair, frames, max(eval_start, span_start + pd.Timedelta(days=WARMUP_DAYS)), args.extra_cost_pips * pip, args.balance, args.risk)
        counts[pair] = cnt
        all_trades += trades
        print(f"    {len(trades)} trades, {cnt['signals']} signals ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(all_trades)
    os.makedirs(args.out_dir, exist_ok=True)
    text = backtest_report(df, counts, args, info)
    print('\n' + text)
    if not df.empty:
        df.sort_values('signal_time').to_csv(os.path.join(args.out_dir, 'backtest_trades.csv'), index=False)
    with open(os.path.join(args.out_dir, 'backtest_summary.txt'), 'w', encoding='utf-8') as handle:
        handle.write(text + '\n')
    print(f'\nSaved to {args.out_dir}/')
if __name__ == '__main__':
    if '--backtest' in sys.argv:
        sys.argv.remove('--backtest')
        backtest_main()
    else:
        main()
