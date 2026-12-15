import pandas as pd

import pattern_history.live as live


def _bars(dates, close):
    idx = pd.DatetimeIndex(pd.to_datetime(dates), name="ts")
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=idx)


def test_day_bar_from_minutes():
    m = pd.DataFrame({"open": [10, 11, 12], "high": [11, 14, 12], "low": [9, 10, 8], "close": [11, 12, 9],
                      "volume": [5, 5, 5]}, index=pd.to_datetime(["2026-12-15 09:15", "2026-12-15 09:16", "2026-12-15 09:17"]))
    b = live.day_bar(m).iloc[0]
    assert (b["open"], b["high"], b["low"], b["close"], b["volume"]) == (10, 14, 8, 9, 15)


def test_overlay_fills_missing_days_and_today(monkeypatch):
    yahoo = _bars(["2026-12-09", "2026-12-10"], [100.0, 101.0])
    monkeypatch.setattr(live, "upstox_key", lambda t: "NSE_EQ|X")
    monkeypatch.setattr(live, "_candles", lambda path: _bars(["2026-12-10", "2026-12-11", "2026-12-14"], [101.5, 102.0, 103.0]))
    minutes = _bars(["2026-12-15 09:15", "2026-12-15 09:16"], [104.0, 105.0])
    monkeypatch.setattr(live, "_upstox_minutes", lambda key: minutes)
    out = live.overlay_india("SBIN.NS", yahoo)
    assert list(out.index.strftime("%m-%d")) == ["12-09", "12-10", "12-11", "12-14", "12-15"]
    assert out.loc["2026-12-09", "close"] == 100.0  # older Yahoo (adjusted) days kept
    assert out.loc["2026-12-15", "close"] == 105.0


def test_overlay_falls_back_on_error(monkeypatch):
    yahoo = _bars(["2026-12-10"], [101.0])
    monkeypatch.setattr(live, "upstox_key", lambda t: (_ for _ in ()).throw(OSError("down")))
    assert live.overlay_india("SBIN.NS", yahoo).equals(yahoo)


def test_minutes_fall_back_to_yahoo(monkeypatch):
    monkeypatch.setattr(live, "upstox_key", lambda t: "NSE_EQ|X")
    monkeypatch.setattr(live, "_upstox_minutes", lambda key: (_ for _ in ()).throw(OSError("down")))
    yahoo = _bars(["2026-12-15 09:15"], [10.0])
    monkeypatch.setattr(live, "_yahoo_minutes", lambda t: yahoo)
    df, src = live.minute_candles("SBIN.NS")
    assert src == "Yahoo Finance" and df.equals(yahoo)
