"""RSI multi-timeframe strategy (registered wrapper)."""
from __future__ import annotations

from ..registry import register_strategy
from ..strategy import RsiMtfStrategy as _RsiMtfStrategy


@register_strategy(
    "rsi_mtf",
    description="1H RSI regime filter + 5m RSI oversold cross entry. Long-only.",
    default_params={
        "regime_tf": "1h",
        "trigger_tf": "5m",
        "regime_rsi_len": 14,
        "regime_threshold": 50.0,
        "trigger_rsi_len": 14,
        "trigger_oversold": 30.0,
        "trigger_ma_len": 14,
        "swing_lookback": 20,
    },
    param_grid={
        "regime_tf": ["1h", "4h"],
        "trigger_tf": ["5m", "15m"],
        "regime_threshold": [50, 55, 60],
        "trigger_oversold": [25, 30, 35],
        "swing_lookback": [10, 20, 40],
    },
    tags=["rsi", "mtf", "long-only"],
)
class RsiMtfStrategy(_RsiMtfStrategy):
    pass