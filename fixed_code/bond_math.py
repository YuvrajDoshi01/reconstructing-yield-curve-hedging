"""Exact US Treasury bond math (Actual/Actual ICMA, semiannual coupon).

Fixes every bond-math bug identified in the project audit:
- Anchor-based coupon schedule (no cumulative end-of-month clamping drift)
- Consistent Act/Act ICMA time fractions for BOTH pricing and duration/convexity
- Explicit NaN/maturity guards in yield solver
- Dynamic bracketing supporting zero/negative yields and convergence reporting
- Closed-form dirty price, accrued interest, clean price, Macaulay/Modified duration,
  convexity, and DV01 per $100 par
"""

from __future__ import annotations

import calendar
import math
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np


# Minimal US federal bond-market holidays (SIFMA-style approximation for T+1 settlement)
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    offset = (weekday - d.weekday()) % 7
    return d + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    offset = (d.weekday() - weekday) % 7
    return d - timedelta(days=offset)


def _observed(d: date) -> date:
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _us_holidays(year: int) -> set:
    h = {
        _observed(date(year, 1, 1)),
        _nth_weekday(year, 1, 0, 3),     # MLK Day
        _nth_weekday(year, 2, 0, 3),     # Presidents Day
        _last_weekday(year, 5, 0),       # Memorial Day
        _observed(date(year, 7, 4)),     # Independence Day
        _nth_weekday(year, 9, 0, 1),     # Labor Day
        _nth_weekday(year, 10, 0, 2),    # Columbus Day
        _observed(date(year, 11, 11)),   # Veterans Day
        _nth_weekday(year, 11, 3, 4),    # Thanksgiving
        _observed(date(year, 12, 25)),   # Christmas
    }
    if year >= 2021:
        h.add(_observed(date(year, 6, 19)))  # Juneteenth
    return h


_HOLIDAY_CACHE: Dict[int, set] = {}


def is_business_day(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    hols = _HOLIDAY_CACHE.get(d.year)
    if hols is None:
        hols = _us_holidays(d.year)
        _HOLIDAY_CACHE[d.year] = hols
    return d not in hols


def next_business_day(d: date, n: int = 1) -> date:
    cur = d
    for _ in range(n):
        cur += timedelta(days=1)
        while not is_business_day(cur):
            cur += timedelta(days=1)
    return cur


def add_months(d: date, months: int) -> date:
    """Shift a calendar date by `months`, clamping day only against target month length."""
    total = (d.month - 1) + months
    y = d.year + total // 12
    m = total % 12 + 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return date(y, m, day)


def coupon_schedule_anchored(maturity: date, settle: date, freq: int = 2) -> Tuple[date, List[date]]:
    """Build exact semiannual coupon schedule anchored strictly to `maturity`.

    Always computes `add_months(maturity, -k * step)` rather than mutating the
    previous date, eliminating February/30-day end-of-month clamping drift.
    Returns (prev_coupon_date, future_coupon_dates_including_maturity).
    """
    if maturity <= settle:
        raise ValueError(f"Bond matured on {maturity} <= settle {settle}")
    step = 12 // freq
    dates_desc: List[date] = []
    k = 0
    while True:
        cd = add_months(maturity, -k * step)
        dates_desc.append(cd)
        if cd <= settle:
            break
        k += 1
    dates_desc.reverse()
    return dates_desc[0], dates_desc[1:]


def bond_analytics_from_yield(
    coupon_pct: float,
    maturity: date,
    settle: date,
    yield_pct: float,
    face: float = 100.0,
    freq: int = 2,
) -> Dict[str, float]:
    """Compute exact Act/Act ICMA bond pricing & risk metrics from yield (%).

    Returns dict with keys:
      clean_price, accrued, dirty_price, mac_dur, mod_dur, convexity,
      dv01_per_100, ttm_actact_years, next_coupon_frac, e_days, dsc_days, a_days.
    """
    if any(x is None or (isinstance(x, float) and math.isnan(x)) for x in (coupon_pct, yield_pct)):
        return {k: float("nan") for k in (
            "clean_price", "accrued", "dirty_price", "mac_dur", "mod_dur",
            "convexity", "dv01_per_100", "ttm_actact_years", "next_coupon_frac",
            "e_days", "dsc_days", "a_days",
        )}
    if maturity <= settle:
        return {k: float("nan") for k in (
            "clean_price", "accrued", "dirty_price", "mac_dur", "mod_dur",
            "convexity", "dv01_per_100", "ttm_actact_years", "next_coupon_frac",
            "e_days", "dsc_days", "a_days",
        )}

    prev_cpn, future = coupon_schedule_anchored(maturity, settle, freq=freq)
    next_cpn = future[0]
    e_days = (next_cpn - prev_cpn).days
    dsc_days = (next_cpn - settle).days
    a_days = e_days - dsc_days
    w = dsc_days / e_days  # fraction of coupon period remaining

    c_per = (coupon_pct / 100.0) * face / freq
    y = yield_pct / 100.0
    base = 1.0 + y / freq
    if base <= 0.0:
        raise ValueError(f"Invalid compounding factor 1 + y/{freq} = {base} for y={yield_pct}%")

    dirty = 0.0
    mac_num = 0.0
    conv_num = 0.0
    for i, _cd in enumerate(future):
        cf = c_per + (face if i == len(future) - 1 else 0.0)
        t_per = w + i  # exact Act/Act ICMA coupon periods
        pv = cf / (base ** t_per)
        dirty += pv
        t_yr = t_per / freq
        mac_num += t_yr * pv
        conv_num += (t_per * (t_per + 1.0) / (freq * freq)) * pv

    accrued = c_per * (a_days / e_days)
    clean = dirty - accrued
    mac_dur = mac_num / dirty
    mod_dur = mac_dur / base
    convexity = conv_num / (dirty * base * base)
    dv01 = dirty * mod_dur * 0.0001
    ttm_actact = (w + (len(future) - 1)) / freq

    return {
        "clean_price": clean,
        "accrued": accrued,
        "dirty_price": dirty,
        "mac_dur": mac_dur,
        "mod_dur": mod_dur,
        "convexity": convexity,
        "dv01_per_100": dv01,
        "ttm_actact_years": ttm_actact,
        "next_coupon_frac": w,
        "e_days": float(e_days),
        "dsc_days": float(dsc_days),
        "a_days": float(a_days),
    }


def price_and_duration_from_clean(
    coupon_pct: float,
    maturity: date,
    settle: date,
    clean_price: float,
    face: float = 100.0,
    freq: int = 2,
    y_min: float = -0.20,
    y_max: float = 1.00,
    tol: float = 1e-12,
    max_iter: int = 120,
) -> Tuple[Optional[float], Optional[float], Optional[float], bool]:
    """Solve YTM (%), MacDur (yr), ModDur (yr) from clean price using guarded bisection.

    Fixes:
    - Explicit NaN / non-positive / matured-bond guard (never silently returns 0.001%!)
    - Supports negative yields down to `y_min`
    - Checks bracketing before iterating and returns `converged` flag
    - Consistent Act/Act ICMA duration derivative (`t_per / freq`)
    """
    if (
        clean_price is None
        or coupon_pct is None
        or (isinstance(clean_price, float) and math.isnan(clean_price))
        or (isinstance(coupon_pct, float) and math.isnan(coupon_pct))
        or clean_price <= 0.0
        or maturity <= settle
    ):
        return (None, None, None, False)

    prev_cpn, future = coupon_schedule_anchored(maturity, settle, freq=freq)
    next_cpn = future[0]
    e_days = (next_cpn - prev_cpn).days
    dsc_days = (next_cpn - settle).days
    a_days = e_days - dsc_days
    w = dsc_days / e_days
    c_per = (coupon_pct / 100.0) * face / freq
    accrued = c_per * (a_days / e_days)
    dirty_target = clean_price + accrued

    def dirty_at(y: float) -> float:
        b = 1.0 + y / freq
        total = 0.0
        for i in range(len(future)):
            cf = c_per + (face if i == len(future) - 1 else 0.0)
            total += cf / (b ** (w + i))
        return total

    # Ensure strictly bracketed root (dirty_at is strictly decreasing in y)
    lo, hi = max(y_min, -freq + 1e-4), y_max
    f_lo = dirty_at(lo) - dirty_target
    f_hi = dirty_at(hi) - dirty_target
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo < 0.0 or f_hi > 0.0:
        return (None, None, None, False)

    converged = False
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = dirty_at(mid) - dirty_target
        if abs(f_mid) < tol or (hi - lo) < tol:
            lo = hi = mid
            converged = True
            break
        if f_mid > 0.0:
            lo = mid
        else:
            hi = mid

    y_pct = 0.5 * (lo + hi) * 100.0
    stats = bond_analytics_from_yield(coupon_pct, maturity, settle, y_pct, face=face, freq=freq)
    return (y_pct, stats["mac_dur"], stats["mod_dur"], converged)


def reprice_dirty_change_pct(
    coupon_pct: float,
    maturity: date,
    settle_t: date,
    yield_t_pct: float,
    settle_tp1: date,
    yield_tp1_pct: float,
    face: float = 100.0,
) -> Dict[str, float]:
    """Exact total return components from t to t+1 including coupon carry & dirty repricing."""
    st_t = bond_analytics_from_yield(coupon_pct, maturity, settle_t, yield_t_pct, face=face)
    if maturity <= settle_tp1:
        # Matured during holding period -> redeemed at par + final coupon
        cpn_paid = (coupon_pct / 100.0) * face / 2.0
        pnl = (face + cpn_paid) - st_t["dirty_price"]
        return {"dirty_t": st_t["dirty_price"], "dirty_tp1": face, "coupons_paid": cpn_paid, "pnl_per_100": pnl, "ret_pct": 100.0 * pnl / st_t["dirty_price"]}
    st_tp1 = bond_analytics_from_yield(coupon_pct, maturity, settle_tp1, yield_tp1_pct, face=face)
    # Count any coupon payment dates cd with settle_t < cd <= settle_tp1
    _, future_t = coupon_schedule_anchored(maturity, settle_t)
    n_cpn = sum(1 for cd in future_t if cd <= settle_tp1)
    cpn_paid = n_cpn * (coupon_pct / 100.0) * face / 2.0
    pnl = (st_tp1["dirty_price"] + cpn_paid) - st_t["dirty_price"]
    return {
        "dirty_t": st_t["dirty_price"],
        "dirty_tp1": st_tp1["dirty_price"],
        "coupons_paid": cpn_paid,
        "pnl_per_100": pnl,
        "ret_pct": 100.0 * pnl / st_t["dirty_price"],
    }
