"""TARGET2 schedules: calendar, swap dates, and the regular grid left untouched when no valuation date is given."""
from datetime import date

import numpy as np
import pytest

from xva.dates import is_business_day, schedule, target_holidays, year_grid
from xva.hw1f import swap_coupons, swap_legs, swap_rate
from xva.market import sample_market
from xva.products import swap

DAY = date(2026, 1, 15)


def test_target_holidays_2027():
    h = target_holidays(2027)
    assert {date(2027, 3, 26), date(2027, 3, 29), date(2027, 5, 1), date(2027, 12, 25), date(2027, 1, 1)} <= h
    assert not is_business_day(date(2027, 3, 26)) and is_business_day(date(2027, 3, 30))


def test_swap_dates_are_adjusted_business_days():
    # 15 Jan 2028 is a Saturday: the last payment moves to Monday 17, the others stay on the 15th
    t = swap("A", "irs", 1, 1e6, 0.02, 0.0, 2, today=DAY)
    assert t.start == 0.0
    assert np.allclose(t.fixed * 365, [365, 732])
    assert np.allclose(t.floating * 365, [181, 365, 546, 732])
    o = swap("B", "ois", 1, 1e6, 0.02, 0.0, 2, today=DAY)
    assert np.allclose(o.floating, o.fixed)


def test_forward_and_seasoned_starts():
    s, tk = year_grid(DAY, 1.0, 5, 12)  # starts 15 Jan 2027, a Friday
    assert s == 1.0 and len(tk) == 5
    s, tk = year_grid(DAY, -0.5, 2, 6)  # started 15 Jul 2025
    assert s == pytest.approx(-184 / 365) and len(tk) == 4 and tk[0] == 0.0


def test_without_a_date_the_regular_grid_is_unchanged():
    t = swap("A", "irs", 1, 1e6, 0.02, 0.0, 2)
    assert np.array_equal(t.fixed, [1.0, 2.0]) and np.array_equal(t.floating, [0.5, 1.0, 1.5, 2.0])
    assert np.array_equal(swap_legs(1.0, 2)[3], [1.0, 1.0])


def test_dated_swap_rate_uses_the_accruals_and_stays_close():
    m = sample_market()
    S0, A0 = swap_rate(5.0, 10, m.estr, m.euribor6m)
    S1, A1 = swap_rate(5.0, 10, m.estr, m.euribor6m, today=DAY)
    assert S1 != S0 and abs(S1 - S0) < 2e-4 and abs(A1 / A0 - 1) < 2e-3
    nominal, times, coupons = swap_coupons(5.0, 10, S1, m.estr, m.euribor6m, today=DAY)
    start = swap_legs(5.0, 10, today=DAY)[0]
    # at the par rate the forward swap is worth zero
    assert nominal * m.estr(start) - np.sum(coupons * m.estr(times)) == pytest.approx(0, abs=1e-12)


def test_same_day_swap_is_refused():
    with pytest.raises(ValueError):
        year_grid(date(2026, 1, 17), 0.0, 1 / 365, 12)  # Saturday to Sunday: both roll to Monday


def test_matches_quantlib():
    ql = pytest.importorskip("QuantLib")
    for d0, years, months in [(date(2026, 1, 15), 10, 6), (date(2026, 8, 31), 7, 12), (date(2027, 3, 26), 5, 6)]:
        d1 = date(d0.year + years, d0.month, d0.day)
        ours = schedule(d0, d1, months)
        q = ql.Schedule(ql.Date(d0.day, d0.month, d0.year), ql.Date(d1.day, d1.month, d1.year), ql.Period(months, ql.Months),
                        ql.TARGET(), ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
        assert ours == [date(x.year(), x.month(), x.dayOfMonth()) for x in q]
