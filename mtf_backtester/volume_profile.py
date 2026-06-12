"""Rolling volume profile — POC, value area (VAH/VAL). No lookahead."""
from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np
import pandas as pd


def _typical_price(bars: pd.DataFrame) -> np.ndarray:
    return ((bars["high"] + bars["low"] + bars["close"]) / 3.0).values


def _value_area_bounds(
    hist: np.ndarray,
    bin_centers: np.ndarray,
    poc_idx: int,
    value_area_pct: float,
) -> Tuple[float, float]:
    total = hist.sum()
    if total <= 0:
        c = bin_centers[poc_idx]
        return c, c

    target = total * value_area_pct
    included = {poc_idx}
    cum = hist[poc_idx]
    lo = hi = poc_idx

    while cum < target and (lo > 0 or hi < len(hist) - 1):
        vol_below = hist[lo - 1] if lo > 0 else -1.0
        vol_above = hist[hi + 1] if hi < len(hist) - 1 else -1.0
        if vol_below >= vol_above and lo > 0:
            lo -= 1
            included.add(lo)
            cum += hist[lo]
        elif hi < len(hist) - 1:
            hi += 1
            included.add(hi)
            cum += hist[hi]
        else:
            break

    return bin_centers[lo], bin_centers[hi]


def rolling_volume_profile(
    bars: pd.DataFrame,
    lookback: int,
    bins: int = 30,
    value_area_pct: float = 0.70,
) -> pd.DataFrame:
    """Compute POC / VAH / VAL using only completed bars before each row."""
    n = len(bars)
    typ = _typical_price(bars)
    vol = bars["volume"].fillna(0).values

    poc = np.full(n, np.nan)
    vah = np.full(n, np.nan)
    val = np.full(n, np.nan)

    for i in range(lookback, n):
        start = i - lookback
        w_typ = typ[start:i]
        w_vol = vol[start:i]
        w_hi = typ[start:i].max() if len(w_typ) else np.nan
        w_lo = typ[start:i].min() if len(w_typ) else np.nan
        if w_vol.sum() <= 0 or w_hi <= w_lo:
            continue

        edges = np.linspace(w_lo, w_hi, bins + 1)
        hist, _ = np.histogram(w_typ, bins=edges, weights=w_vol)
        if hist.sum() <= 0:
            continue

        centers = (edges[:-1] + edges[1:]) / 2.0
        poc_idx = int(hist.argmax())
        poc[i] = centers[poc_idx]
        lo, hi = _value_area_bounds(hist, centers, poc_idx, value_area_pct)
        val[i] = lo
        vah[i] = hi

    return pd.DataFrame({"poc": poc, "vah": vah, "val": val}, index=bars.index)


def profile_cache_key(bars: pd.DataFrame) -> Tuple:
    idx = bars.index
    return (len(bars), idx[0], idx[-1])


_VP_CACHE: dict = {}


def get_volume_profile(
    bars: pd.DataFrame,
    lookback: int,
    bins: int = 30,
    value_area_pct: float = 0.70,
) -> pd.DataFrame:
    key = (profile_cache_key(bars), lookback, bins, value_area_pct)
    if key not in _VP_CACHE:
        _VP_CACHE[key] = rolling_volume_profile(bars, lookback, bins, value_area_pct)
    return _VP_CACHE[key]


def clear_vp_cache() -> None:
    _VP_CACHE.clear()