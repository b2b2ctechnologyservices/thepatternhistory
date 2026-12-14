"""
Wolfe Wave, from Bill Wolfe's book "Wolfe Waves" and the Forex Factory thread
"Wolfe Waves - Get in the Zone".

Bullish wave (the book, "Rules for Bullish Wolfe Wave Structure"):
    2 is a top, 3 is the bottom of the first decline, 1 is the bottom before 2
    that 3 went below, 4 is the top of the rally after 3, 5 is the bottom after
    4 and is likely to go past the extended 1-3 line. The 1-3 and 2-4 lines must
    converge. As in the book's diagrams, 4 rallies back into the price range
    between 1 and 2. Target (EPA) is the 1-4 line; ETA is where the 1-3 and 2-4 lines meet.
    Point 4 must end between the 1-3 line and its parallel through 2, or the
    lines could not converge ("How to approximate Wave 4").
Bearish wave: the mirror image.

When the pattern "shows up": the first bar after 4 is known that reaches the
price of point 3 ("once you pass (or equal) point 3 you have a completed
Wave"). The wave is skipped if that bar already ran past the 261.8% extension
of the 3-4 leg (the thread: even very steep waves turn by 200-261%) or past
the meeting point of the lines (ETA). To keep to clear waves, points 1 to 4
must span at least MIN_SPAN bars, and the lines must meet within MAX_APEX
times that span (nearly parallel lines give no sensible target).

Turning points come from a zigzag that only marks a top or bottom once price
has moved ZIGZAG_ATR x ATR away from it, so every point is something that
was known on that day. No look-ahead.

Supporting signs (each adds 1 to the confidence, like the other patterns):
    sweet_zone      bar reached the book's sweet zone: between the price of 3
                    and the 2-4 line moved over to point 3
    past_13_line    price went past the extended 1-3 line (book: point 5 "is
                    likely to exceed" it)
    fib_127_161     the 4-5 leg is 127%-161.8% of the 3-4 leg (the thread's
                    usual reversal area)
    heavy_volume    volume at least 1.5x its 20-bar average (book: heavy
                    stopping volume at 5)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import rules

ZIGZAG_ATR = 2.0      # a swing needs a move of this many ATRs to count as a turn
MAX_EXT = 2.618       # skip waves whose first bar in the zone is already past 261.8%
FIB_ZONE = (1.27, 1.618)
HEAVY_VOL = 1.5
MIN_SPAN = 10         # points 1 to 4 span at least this many bars (no tiny ripples)
MAX_APEX = 2.0        # the lines must meet within 2x the 1-4 span after point 4
RULE = "wolfe_wave"
BULL, BEAR = "WOLFE_WAVE_BULL", "WOLFE_WAVE_BEAR"

SIGN_TEXT = {
    "wolfe_structure": "1-5 wave structure",
    "sweet_zone": "in the sweet zone",
    "past_13_line": "past the 1-3 line",
    "fib_127_161": "4-5 leg is 127-162% of 3-4 leg",
    "heavy_volume": "heavy volume at point 5",
}


@dataclass
class Wave:
    pattern: str            # BULL or BEAR
    direction: str          # LONG or SHORT
    i: int                  # bar where it showed up
    idx: list[int]          # bar positions of points 1-5 (5 = the bar it showed up)
    price: list[float]      # prices of points 1-5
    apex: float             # bar position (can be fractional) where the 1-3 and 2-4 lines meet (ETA)
    signs: list[str] = field(default_factory=list)

    def line(self, a: int, b: int, x: float) -> float:
        """Value of the line through points a and b (1-based) at bar position x."""
        x0, x1 = self.idx[a - 1], self.idx[b - 1]
        y0, y1 = self.price[a - 1], self.price[b - 1]
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    def target_at(self, x: float) -> float:
        """The 1-4 target line (EPA line) at bar position x."""
        return self.line(1, 4, x)


def zigzag(high: np.ndarray, low: np.ndarray, atr: np.ndarray, mult: float = ZIGZAG_ATR):
    """
    Causal zigzag. Returns [(pivot bar, price, +1 top / -1 bottom, bar it became known)],
    alternating tops and bottoms.
    """
    n = len(high)
    piv = []
    start = next((k for k in range(n) if not np.isnan(atr[k])), None)
    if start is None:
        return piv
    trend = 0                      # 0 = not started, 1 = rising (looking for a top), -1 = falling
    hi_i = lo_i = start
    for k in range(start + 1, n):
        a = atr[k] * mult
        if trend != -1 and high[k] >= high[hi_i]:
            hi_i = k
        if trend != 1 and low[k] <= low[lo_i]:
            lo_i = k
        if trend != -1 and hi_i < k and high[hi_i] - low[k] >= a:
            piv.append((hi_i, float(high[hi_i]), 1, k))
            trend = -1
            lo_i = hi_i + 1 + int(np.argmin(low[hi_i + 1:k + 1]))
        elif trend != 1 and lo_i < k and high[k] - low[lo_i] >= a:
            piv.append((lo_i, float(low[lo_i]), -1, k))
            trend = 1
            hi_i = lo_i + 1 + int(np.argmax(high[lo_i + 1:k + 1]))
    return piv
    trend = 0
    hi_i = lo_i = start
    for k in range(start + 1, n):
        a = atr[k] * mult
        if high[k] >= high[hi_i]:
            hi_i = k
        if low[k] <= low[lo_i]:
            lo_i = k
        if trend >= 0 and high[hi_i] - low[k] >= a and hi_i < k and (trend == 1 or hi_i > lo_i):
            piv.append((hi_i, float(high[hi_i]), 1, k))
            trend, lo_i = -1, k
            for j in range(hi_i + 1, k + 1):
                if low[j] <= low[lo_i]:
                    lo_i = j
        elif trend <= 0 and high[k] - low[lo_i] >= a and lo_i < k and (trend == -1 or lo_i > hi_i):
            piv.append((lo_i, float(low[lo_i]), -1, k))
            trend, hi_i = 1, k
            for j in range(lo_i + 1, k + 1):
                if high[j] >= high[hi_i]:
                    hi_i = j
    return piv


def _find_bullish(h, l, c, v, atr, avg_vol) -> list[Wave]:
    """Bullish waves on these arrays. Bearish ones are found by flipping the prices."""
    piv = zigzag(h, l, atr)
    n, out = len(c), []
    for j in range(3, len(piv)):
        (i1, p1, s1, _), (i2, p2, _, _), (i3, p3, _, _), (i4, p4, s4, k4) = piv[j - 3:j + 1]
        if s1 != -1 or s4 != 1:
            continue
        if not (p3 < p1 and p1 < p4 < p2):    # 3 below 1; 4 rallies back into the 1-2 range
            continue
        if i4 - i1 < MIN_SPAN or min(i2 - i1, i3 - i2, i4 - i3) < 2:
            continue
        s13 = (p3 - p1) / (i3 - i1)
        s24 = (p4 - p2) / (i4 - i2)
        if s24 >= s13:                      # 1-3 and 2-4 must converge
            continue
        if p4 > p2 + s13 * (i4 - i2):       # 4 must end inside the 1-3 channel through 2
            continue
        apex = i2 + ((p1 + s13 * (i2 - i1)) - p2) / (s24 - s13)
        if apex - i4 > MAX_APEX * (i4 - i1):  # lines nearly parallel: no sensible ETA/EPA
            continue
        leg34 = p4 - p3
        end = piv[j + 1][3] if j + 1 < len(piv) else n   # the 4-5 leg ends when the next turn is known
        for i in range(max(k4, i4 + 1), min(end, n)):
            if i >= apex:
                break
            if l[i] > p3:
                continue
            if (p4 - l[i]) / leg34 > MAX_EXT:   # blew through the zone in one go
                break
            five = int(i4 + 1 + np.argmin(l[i4 + 1:i + 1]))
            w = Wave(BULL, "LONG", i, [i1, i2, i3, i4, five], [p1, p2, p3, p4, float(l[five])], apex)
            if w.target_at(i) <= c[i]:          # 1-4 line must be above the price
                break
            w.signs = ["wolfe_structure"]
            zone_floor = p3 + s24 * (i - i3)    # the 2-4 line moved to point 3
            if l[i] >= zone_floor or c[i] >= zone_floor:
                w.signs.append("sweet_zone")
            if l[i] <= p1 + s13 * (i - i1):
                w.signs.append("past_13_line")
            if FIB_ZONE[0] <= (p4 - l[i]) / leg34 <= FIB_ZONE[1]:
                w.signs.append("fib_127_161")
            if not np.isnan(avg_vol[i]) and avg_vol[i] > 0 and v[i] >= HEAVY_VOL * avg_vol[i]:
                w.signs.append("heavy_volume")
            out.append(w)
            break
    return out


def find_waves(df: pd.DataFrame) -> list[Wave]:
    """Every bullish and bearish Wolfe Wave in an OHLCV frame, in date order."""
    if len(df) < 40:
        return []
    d = rules._add_indicators(df)
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    v = d["volume"].to_numpy(float)
    atr = d["atr14"].to_numpy(float)
    avg_vol = d["volume"].rolling(20).mean().shift(1).to_numpy(float)
    bull = _find_bullish(h, l, c, v, atr, avg_vol)
    bear = []
    for w in _find_bullish(-l, -h, -c, v, atr, avg_vol):   # mirror image
        w.pattern, w.direction, w.price = BEAR, "SHORT", [-p for p in w.price]
        bear.append(w)
    return sorted(bull + bear, key=lambda w: w.i)


def replay_wolfe(df: pd.DataFrame, horizons, suffix: str, start: int = 40) -> pd.DataFrame:
    """Same output columns as history.replay(): one row per wave, on the bar it showed up."""
    cols = ["date", "rule", "pattern", "direction", "confidence", "close", "factors"] + [f"ret_{h}{suffix}" for h in horizons]
    waves = [w for w in find_waves(df) if w.i >= start - 1]
    c = df["close"].to_numpy(float)
    n = len(c)
    rows = []
    for w in waves:
        row = {"date": df.index[w.i], "rule": RULE, "pattern": w.pattern, "direction": w.direction,
               "confidence": min(len(w.signs), 5), "close": c[w.i], "factors": ", ".join(w.signs)}
        for hz in horizons:
            j = w.i + hz
            row[f"ret_{hz}{suffix}"] = c[j] / c[w.i] - 1.0 if j < n else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def reached_target(df: pd.DataFrame, w: Wave, bars: int) -> bool | None:
    """
    Did the price touch the 1-4 target line within `bars` bars after the wave showed up?
    None if fewer than `bars` bars have passed and it hasn't touched yet.
    """
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    for k in range(w.i + 1, min(w.i + bars + 1, len(h))):
        t = w.target_at(k)
        if (w.direction == "LONG" and h[k] >= t) or (w.direction == "SHORT" and l[k] <= t):
            return True
    return False if w.i + bars < len(h) else None
