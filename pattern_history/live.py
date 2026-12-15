"""
Live prices: today's candles minute by minute, and the newest daily bars.

- India (.NS): Upstox (api.upstox.com). Sends the token in UPSTOX_ACCESS_TOKEN
  when it is set (an Upstox "Analytics Token": free, read-only, valid 1 year).
- US: Upstox has no US stocks, so Yahoo Finance's 1-minute data is used.

Long daily history still comes from Yahoo (adjusted for splits and dividends,
which the pattern rules need). Upstox only fills in the newest days and
today's bar, so a late Yahoo update never leaves the site a day behind.
Every function here fails soft: on any error it returns nothing and the site
falls back to Yahoo alone.
"""

from __future__ import annotations

import gzip
import json
import os
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from pattern_history.data import CACHE_DIR, market_of

IST = ZoneInfo("Asia/Kolkata")
NY = ZoneInfo("America/New_York")
API = "https://api.upstox.com/v3/historical-candle"
INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
COLS = ["open", "high", "low", "close", "volume"]


def _get(url: str, timeout: int = 15) -> bytes:
    headers = {"Accept": "application/json", "User-Agent": "ThePatternHistory"}
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
        return r.read()


# ── Upstox instrument keys (NSE symbol -> "NSE_EQ|<ISIN>") ───────────────────

_KEYS: dict[str, str] = {}
_KEYS_DAY: date | None = None


def _instrument_keys() -> dict[str, str]:
    """Symbol -> Upstox instrument key for every NSE stock. Saved to disk and refreshed daily."""
    global _KEYS, _KEYS_DAY
    today = datetime.now(IST).date()
    if _KEYS and _KEYS_DAY == today:
        return _KEYS
    path = CACHE_DIR / "upstox_nse_keys.json"
    keys = None
    if path.exists() and datetime.fromtimestamp(path.stat().st_mtime, IST).date() == today:
        try:
            keys = json.loads(path.read_text())
        except Exception:
            keys = None
    if keys is None:
        rows = json.loads(gzip.decompress(_get(INSTRUMENTS_URL, timeout=60)))
        keys = {r["trading_symbol"]: r["instrument_key"] for r in rows
                if r.get("segment") == "NSE_EQ" and r.get("trading_symbol") and r.get("instrument_key")}
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(keys))
        except Exception:
            pass
    _KEYS, _KEYS_DAY = keys, today
    return keys


def upstox_key(ticker: str) -> str | None:
    if not ticker.upper().endswith(".NS"):
        return None
    return _instrument_keys().get(ticker.upper()[:-3])


def _candles(path: str) -> pd.DataFrame:
    """Call an Upstox candle endpoint; return OHLCV indexed by exchange-local time (no tz)."""
    data = json.loads(_get(f"{API}/{path}"))
    rows = (data.get("data") or {}).get("candles") or []
    if not rows:
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], name="ts"), dtype=float)
    df = pd.DataFrame([r[:6] for r in rows], columns=["ts"] + COLS)
    df["ts"] = pd.to_datetime(df["ts"]).dt.tz_localize(None)
    return df.set_index("ts").sort_index().astype(float)


def _upstox_minutes(key: str) -> pd.DataFrame:
    """Today's 1-minute candles; before today's open, the last session's."""
    k = urllib.parse.quote(key, safe="")
    df = _candles(f"intraday/{k}/minutes/1")
    if not df.empty:
        return df
    today = datetime.now(IST).date()
    df = _candles(f"{k}/minutes/1/{today - timedelta(days=1):%Y-%m-%d}/{today - timedelta(days=7):%Y-%m-%d}")
    return df[df.index.normalize() == df.index.normalize().max()] if not df.empty else df


def _yahoo_minutes(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.Ticker(ticker).history(period="5d", interval="1m", auto_adjust=False)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLS)
    df = raw.rename(columns=str.lower)[COLS].dropna(subset=["open", "high", "low", "close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "ts"
    return df[df.index.normalize() == df.index.normalize().max()].astype(float)


def minute_candles(ticker: str) -> tuple[pd.DataFrame, str]:
    """(1-minute candles for the latest session, source name). Empty frame if unavailable."""
    if market_of(ticker) == "India":
        try:
            key = upstox_key(ticker)
            df = _upstox_minutes(key) if key else None
            if df is not None and not df.empty:
                return df, "Upstox"
        except Exception:
            pass  # fall back to Yahoo below
    try:
        return _yahoo_minutes(ticker), "Yahoo Finance"
    except Exception:
        return pd.DataFrame(columns=COLS), ""


def day_bar(minutes: pd.DataFrame) -> pd.DataFrame:
    """Collapse one session's minute candles into a single daily bar."""
    if minutes.empty:
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], name="ts"), dtype=float)
    day = minutes.index[-1].normalize()
    return pd.DataFrame({"open": [minutes["open"].iloc[0]], "high": [minutes["high"].max()],
                         "low": [minutes["low"].min()], "close": [minutes["close"].iloc[-1]],
                         "volume": [minutes["volume"].sum()]}, index=pd.DatetimeIndex([day], name="ts"))


def overlay_india(ticker: str, daily: pd.DataFrame) -> pd.DataFrame:
    """
    Add any newer NSE days that Yahoo hasn't published yet, plus today's
    bar so far, from Upstox. Days Yahoo already has (adjusted) are kept,
    except the last one, which may be a half-finished day.
    """
    try:
        key = upstox_key(ticker)
        if not key or daily.empty:
            return daily
        last = daily.index[-1]
        k = urllib.parse.quote(key, safe="")
        today = datetime.now(IST).date()
        newer = _candles(f"{k}/days/1/{today:%Y-%m-%d}/{last:%Y-%m-%d}")
        newer.index = newer.index.normalize()
        live = day_bar(_upstox_minutes(key))
        if not live.empty:
            newer = pd.concat([newer[newer.index != live.index[0]], live])
        newer = newer[newer.index >= last]
        if newer.empty:
            return daily
        out = pd.concat([daily[daily.index < newer.index[0]], newer[COLS]])
        out.index.name = "ts"
        return out[~out.index.duplicated(keep="last")].sort_index().astype(float)
    except Exception:
        return daily


def now_local(ticker: str) -> datetime:
    return datetime.now(timezone.utc).astimezone(IST if market_of(ticker) == "India" else NY)
