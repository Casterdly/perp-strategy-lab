"""Composable technical indicators — building blocks for rule-based strategies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class IndicatorSpec:
    id: str
    tf: str
    kind: str
    length: Optional[int] = None
    fast: Optional[int] = None
    slow: Optional[int] = None
    signal: Optional[int] = None
    source: str = "close"
    bins: Optional[int] = None
    value_area_pct: Optional[float] = None
    mult: Optional[float] = None


def _native_bars(view: pd.DataFrame) -> pd.DataFrame:
    return view.drop_duplicates(subset=["open", "high", "low", "close"])


def _align(series: pd.Series, target_index: pd.Index) -> pd.Series:
    return series.reindex(target_index, method="ffill")


def _rsi(close: pd.Series, length: int) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    roll_up = up.ewm(alpha=1.0 / length, adjust=False).mean()
    roll_dn = down.ewm(alpha=1.0 / length, adjust=False).mean()
    rs = roll_up / roll_dn.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def _sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length).mean()


def _atr(bars: pd.DataFrame, length: int) -> pd.Series:
    prev_close = bars["close"].shift(1)
    tr = pd.concat([
        bars["high"] - bars["low"],
        (bars["high"] - prev_close).abs(),
        (bars["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=length, adjust=False).mean()


def _macd(close: pd.Series, fast: int, slow: int, signal: int):
    line = _ema(close, fast) - _ema(close, slow)
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def compute_indicator(
    spec: IndicatorSpec,
    views: Dict[str, pd.DataFrame],
    computed: Dict[str, pd.Series],
    base_index: pd.Index,
) -> pd.Series:
    if spec.kind == "dist_pct":
        if spec.source not in computed:
            raise ValueError(f"dist_pct source '{spec.source}' must be computed first")
        view = views[spec.tf]
        bars = _native_bars(view)
        aligned_ref = computed[spec.source].reindex(bars.index, method="ffill")
        out = (bars["close"] - aligned_ref) / bars["close"].replace(0, np.nan)
        return _align(out, base_index)

    if spec.source in computed:
        src = computed[spec.source]
        native = src[~src.index.duplicated(keep="first")]
        if spec.kind == "sma":
            out = _sma(native, spec.length or 14)
        elif spec.kind == "ema":
            out = _ema(native, spec.length or 14)
        else:
            raise ValueError(f"Cannot apply {spec.kind} to indicator source '{spec.source}'")
        return _align(out, base_index)

    view = views[spec.tf]
    bars = _native_bars(view)
    col = spec.source if spec.source in bars.columns else "close"

    if spec.kind in ("close", "open", "high", "low", "volume"):
        return _align(bars[spec.kind], base_index)

    if spec.kind == "rsi":
        out = _rsi(bars[col], spec.length or 14)
    elif spec.kind == "ema":
        out = _ema(bars[col], spec.length or 14)
    elif spec.kind == "sma":
        out = _sma(bars[col], spec.length or 14)
    elif spec.kind == "atr":
        out = _atr(bars, spec.length or 14)
    elif spec.kind == "highest":
        out = bars["high"].rolling(spec.length or 20).max()
    elif spec.kind == "lowest":
        out = bars["low"].rolling(spec.length or 20).min()
    elif spec.kind == "macd_line":
        line, _, _ = _macd(bars[col], spec.fast or 12, spec.slow or 26, spec.signal or 9)
        out = line
    elif spec.kind == "macd_signal":
        _, sig, _ = _macd(bars[col], spec.fast or 12, spec.slow or 26, spec.signal or 9)
        out = sig
    elif spec.kind == "macd_hist":
        _, _, hist = _macd(bars[col], spec.fast or 12, spec.slow or 26, spec.signal or 9)
        out = hist
    elif spec.kind == "volume_sma":
        if "volume" not in bars.columns:
            raise ValueError("volume_sma requires volume column in data")
        out = _sma(bars["volume"].fillna(0), spec.length or 20)
    elif spec.kind == "rel_volume":
        if "volume" not in bars.columns:
            raise ValueError("rel_volume requires volume column in data")
        vma = _sma(bars["volume"].fillna(0), spec.length or 20)
        out = bars["volume"].fillna(0) / vma.replace(0, np.nan)
    elif spec.kind in ("vp_poc", "vp_vah", "vp_val"):
        from .volume_profile import get_volume_profile
        vp = get_volume_profile(
            bars,
            lookback=spec.length or 96,
            bins=spec.bins or 30,
            value_area_pct=spec.value_area_pct or 0.70,
        )
        key = {"vp_poc": "poc", "vp_vah": "vah", "vp_val": "val"}[spec.kind]
        out = vp[key]
    else:
        raise ValueError(f"Unknown indicator kind '{spec.kind}'")

    return _align(out, base_index)


def build_indicator_series(
    specs: List[IndicatorSpec],
    views: Dict[str, pd.DataFrame],
    base_index: pd.Index,
) -> Dict[str, pd.Series]:
    """Compute indicators in declaration order (supports chaining via source)."""
    out: Dict[str, pd.Series] = {}
    for spec in specs:
        out[spec.id] = compute_indicator(spec, views, out, base_index)
    return out