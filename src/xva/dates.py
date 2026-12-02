"""TARGET2 calendar and swap schedules, copied from project 09 (ratecurves/dates.py, matched there to QuantLib's
ql.TARGET and ql.Schedule to the day over 2000-2060) so the online demo runs without that package.
Kept: holidays, modified following, backward schedule generation. Left out: end-of-month rule, day counts.
"""
import calendar as _cal
from datetime import date, timedelta
from functools import lru_cache

import numpy as np

ONE_DAY = timedelta(days=1)


def easter_sunday(y: int) -> date:
    """Gregorian Easter Sunday (Meeus/Jones/Butcher algorithm)."""
    a = y % 19
    b, c = divmod(y, 100)
    d, e = divmod(b, 4)
    g = (b - (b + 8) // 25 + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(y, month, day + 1)


@lru_cache(maxsize=None)
def target_holidays(y: int) -> frozenset:
    """TARGET2 holidays of year y (weekends excluded)."""
    easter_monday = easter_sunday(y) + ONE_DAY
    h = {date(y, 1, 1), date(y, 12, 25)}
    if y >= 2000:
        h |= {easter_monday - 3 * ONE_DAY, easter_monday, date(y, 5, 1), date(y, 12, 26)}
    if y in (1998, 1999, 2001):  # exceptional 31 December closures, as in QuantLib
        h.add(date(y, 12, 31))
    return frozenset(h)


def is_business_day(d: date) -> bool:
    return d.weekday() < 5 and d not in target_holidays(d.year)


def adjust(d: date, conv: str = "MF") -> date:
    """"F" following, "MF" modified following, "P" preceding."""
    step = -ONE_DAY if conv == "P" else ONE_DAY
    a = d
    while not is_business_day(a):
        a += step
    if conv == "MF" and a.month != d.month:
        return adjust(d, "P")
    return a


def add_months(d: date, n: int) -> date:
    """Calendar addition of n months, day capped at the last day of the month (31/01 + 1M = 28 or 29/02)."""
    y, m = divmod(d.month - 1 + n, 12)
    y, m = d.year + y, m + 1
    return date(y, m, min(d.day, _cal.monthrange(y, m)[1]))


def schedule(effective: date, termination: date, months: int) -> list[date]:
    """Dates rolled backward from maturity (short front stub), modified following, like ql.Schedule with
    DateGeneration.Backward and no end-of-month rule."""
    dates = [termination]
    i = 1
    while True:
        temp = add_months(termination, -i * months)
        if temp < effective:
            break
        if temp != dates[-1]:
            dates.append(temp)
        i += 1
    if adjust(dates[-1]) != adjust(effective):
        dates.append(effective)
    dates.reverse()
    dates = [adjust(x) for x in dates]
    # an intermediate date can land on an end date after adjustment: drop it
    if len(dates) >= 2 and dates[-2] >= dates[-1]:
        dates[-2] = dates[-1]
        dates.pop()
    if len(dates) >= 2 and dates[1] <= dates[0]:
        dates[1] = dates[0]
        dates.pop(0)
    return dates


def to_date(day: date, years: float) -> date:
    """day + years: whole months are calendar months (10 means ten calendar years), anything else is days / 365,
    which gives back a date typed as a date.
    shortcut: a date exactly n × 365 days away over a leap day reads as n years, 1 to 3 days off, give dates to swap()."""
    m = years * 12
    return add_months(day, round(m)) if abs(m - round(m)) < 1e-9 else day + timedelta(days=round(years * 365))


def year_grid(today: date, start: float, tenor: float, months: int) -> tuple[float, np.ndarray]:
    """(start, payment dates) in ACT/365F years from today, on TARGET2 business days."""
    d0 = to_date(today, start)
    ds = schedule(d0, to_date(d0, tenor), months)
    if len(ds) < 2:
        raise ValueError("the swap starts and ends on the same business day")
    y = [round((d - today).days / 365, 12) for d in ds]
    return y[0], np.array(y[1:])
