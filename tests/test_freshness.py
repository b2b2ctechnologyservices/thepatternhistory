from datetime import datetime, timezone

from pattern_history.data import fresh_since


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def test_us_after_close_wants_todays_bar():
    # Mon 14 Dec 2026, 5:30 PM New York (22:30 UTC): today's close must be included.
    assert fresh_since("AAPL", utc(2026, 12, 14, 22, 30)) == utc(2026, 12, 14, 21, 30)


def test_us_evening_chicago_after_utc_midnight_keeps_same_close():
    # 8 PM Chicago = 02:00 UTC Tuesday; still Monday's close in New York.
    assert fresh_since("AAPL", utc(2026, 12, 15, 2, 0)) == utc(2026, 12, 14, 21, 30)


def test_us_open_refreshes_every_15_minutes():
    assert fresh_since("AAPL", utc(2026, 12, 14, 15, 7)) == utc(2026, 12, 14, 15, 0)


def test_us_monday_morning_uses_friday_close():
    assert fresh_since("AAPL", utc(2026, 12, 14, 12, 0)) == utc(2026, 12, 11, 21, 30)


def test_india_close_in_ist():
    # NSE closes 15:30 IST = 10:00 UTC; settled 10:30 UTC.
    assert fresh_since("TCS.NS", utc(2026, 12, 14, 11, 0)) == utc(2026, 12, 14, 10, 30)
    assert fresh_since("TCS.NS", utc(2026, 12, 13, 12, 0)) == utc(2026, 12, 11, 10, 30)  # Sunday
