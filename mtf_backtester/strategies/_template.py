"""Copy this file to create a new strategy. Rename, implement, register.

Steps:
  1. Copy _template.py → my_strategy.py
  2. Implement prepare() and on_bar()
  3. Add import in strategies/__init__.py
  4. Run: python run.py backtest --strategy my_strategy --asset BTC
"""
from __future__ import annotations

from typing import Dict

import pandas as pd

from ..registry import register_strategy
from ..strategy import BaseStrategy, Signal


@register_strategy(
    "my_strategy",
    description="Describe your edge here.",
    default_params={
        "regime_tf": "1h",
        "trigger_tf": "5m",
    },
    param_grid={
        "regime_tf": ["1h", "4h"],
        "trigger_tf": ["5m", "15m"],
    },
    tags=["template"],
)
class MyStrategy(BaseStrategy):
    name = "my_strategy"

    def __init__(self, regime_tf: str = "1h", trigger_tf: str = "5m"):
        super().__init__(regime_tf=regime_tf, trigger_tf=trigger_tf)
        self.regime_tf = regime_tf
        self.trigger_tf = trigger_tf

    def prepare(self, views: Dict[str, pd.DataFrame]) -> None:
        # Pre-compute indicators on each timeframe view.
        pass

    def on_bar(self, i: int, t: pd.Timestamp, bar: pd.Series, in_position: bool) -> Signal:
        # Return Signal(action="enter_long"|"enter_short"|"exit", stop_loss=..., ...)
        return Signal()