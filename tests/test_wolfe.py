import numpy as np
import pandas as pd

from pattern_history import wolfe
from tests.test_timeframes import _daily


def _path(points: list[tuple[int, float]], tail: list[float]) -> pd.DataFrame:
    """Daily bars whose closes walk straight between the given (bar, price) points, then follow `tail`."""
    xs, ys = zip(*points)
    close = list(np.interp(np.arange(xs[-1] + 1), xs, ys)) + tail
    close = np.array(close)
    idx = pd.bdate_range("2020-01-01", periods=len(close))
    return pd.DataFrame({"open": close, "high": close + 0.2, "low": close - 0.2, "close": close,
                         "volume": 1e6}, index=idx)


# 30 quiet bars, then 1=100 (bar 30), 2=120 (bar 40), 3=95 (bar 50), 4=106 (bar 58), down to 3's price and below.
BULL = [(0, 105), (29, 105.5), (30, 100), (40, 120), (50, 95), (58, 106), (66, 93)]


def test_finds_a_bullish_wave_on_a_textbook_shape():
    df = _path(BULL, tail=list(np.linspace(94, 110, 15)))
    waves = [w for w in wolfe.find_waves(df) if w.pattern == wolfe.BULL]
    assert len(waves) == 1
    w = waves[0]
    assert [round(p) for p in w.price[:4]] == [100, 120, 95, 106]
    assert w.direction == "LONG"
    assert df["low"].iloc[w.i] <= w.price[2]            # showed up when price reached point 3
    assert w.i < w.apex                                  # before the lines meet
    assert w.target_at(w.i) > df["close"].iloc[w.i]       # 1-4 line is above the price


def test_bearish_is_the_mirror_image():
    flip = [(x, 200 - y) for x, y in BULL]
    df = _path(flip, tail=list(np.linspace(106, 90, 15)))
    waves = [w for w in wolfe.find_waves(df) if w.pattern == wolfe.BEAR]
    assert len(waves) == 1
    assert [round(p) for p in waves[0].price[:4]] == [100, 80, 105, 94]
    assert waves[0].direction == "SHORT"


def test_no_wave_when_lines_do_not_converge():
    # 4 rallies above point 2: the 2-4 line rises, so it can't meet the falling 1-3 line.
    df = _path([(0, 105), (29, 105.5), (30, 100), (40, 120), (50, 95), (58, 125), (66, 93)], tail=[94] * 5)
    assert not [w for w in wolfe.find_waves(df) if w.pattern == wolfe.BULL]


def test_no_look_ahead():
    """A wave found on the full history is found the same way using only the prices up to its day."""
    full = _daily(periods=2500, seed=7)
    waves = wolfe.find_waves(full)
    assert waves
    for w in waves[-8:]:
        cut = wolfe.find_waves(full.iloc[: w.i + 1])
        same = [x for x in cut if x.i == w.i and x.pattern == w.pattern]
        assert same and same[0].idx == w.idx and same[0].signs == w.signs


def test_replay_columns_match_other_patterns():
    full = _daily(periods=2500, seed=7)
    r = wolfe.replay_wolfe(full, (1, 5, 20, 60), "d")
    assert list(r.columns) == ["date", "rule", "pattern", "direction", "confidence", "close", "factors",
                               "ret_1d", "ret_5d", "ret_20d", "ret_60d"]
    assert set(r["rule"]) == {"wolfe_wave"}
    assert r["confidence"].between(1, 5).all()
