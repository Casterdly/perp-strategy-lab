"""EMA crossover strategy template — long and short."""
from __future__ import annotations

from typing import Dict

import pandas as pd

from ..registry import register_strategy
from ..strategy import BaseStrategy, Signal


@register_strategy(
    "ema_cross",
    description="HTF trend EMA filter + LTF fast/slow EMA cross entries.",
    default_params={
        "regime_tf": "1h",
        "trigger_tf": "5m",
        "regime_ema_len": 200,
        "fast_ema_len": 9,
        "slow_ema_len": 21,
        "atr_len": 14,
        "atr_stop_mult": 1.5,
    },
    param_grid={
        "regime_tf": ["1h", "4h"],
        "trigger_tf": ["5m", "15m"],
        "fast_ema_len": [8, 9, 12],
        "slow_ema_len": [21, 26, 34],
        "atr_stop_mult": [1.0, 1.5, 2.0],
    },
    tags=["ema", "mtf", "long-short"],
)
class EmaCrossStrategy(BaseStrategy):
    name = "ema_cross"

    def __init__(
        self,
        regime_tf: str = "1h",
        trigger_tf: str = "5m",
        regime_ema_len: int = 200,
        fast_ema_len: int = 9,
        slow_ema_len: int = 21,
        atr_len: int = 14,
        atr_stop_mult: float = 1.5,
    ):
        super().__init__(
            regime_ema_len=regime_ema_len,
            fast_ema_len=fast_ema_len,
            slow_ema_len=slow_ema_len,
            atr_len=atr_len,
            atr_stop_mult=atr_stop_mult,
        )
        self.regime_tf = regime_tf
        self.trigger_tf = trigger_tf

    @staticmethod
    def _ema(series: pd.Series, length: int) -> pd.Series:
        return series.ewm(span=length, adjust=False).mean()

    @staticmethod
    def _atr(df: pd.DataFrame, length: int) -> pd.Series:
        prev_close = df["close"].shift(1)
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        return tr.ewm(span=length, adjust=False).mean()

    def prepare(self, views: Dict[str, pd.DataFrame]) -> None:
        p = self.params
        regime_bars = views[self.regime_tf].drop_duplicates(subset=["open", "high", "low", "close"])
        regime_ema = self._ema(regime_bars["close"], p["regime_ema_len"])
        self.regime_ema = regime_ema.reindex(views[self.regime_tf].index, method="ffill")
        self.regime_close = regime_bars["close"].reindex(views[self.regime_tf].index, method="ffill")

        trig_bars = views[self.trigger_tf].drop_duplicates(subset=["open", "high", "low", "close"])
        fast = self._ema(trig_bars["close"], p["fast_ema_len"])
        slow = self._ema(trig_bars["close"], p["slow_ema_len"])
        atr = self._atr(trig_bars, p["atr_len"])

        idx = views[self.trigger_tf].index
        self.fast_ema = fast.reindex(idx, method="ffill")
        self.slow_ema = slow.reindex(idx, method="ffill")
        self.atr = atr.reindex(idx, method="ffill")
        self._prev_fast_above = (self.fast_ema.shift(1) > self.slow_ema.shift(1))
        self._curr_fast_above = (self.fast_ema > self.slow_ema)

    def on_bar(self, i: int, t: pd.Timestamp, bar: pd.Series, in_position: bool) -> Signal:
        p = self.params
        close = bar["close"]
        regime_bull = self.regime_close.iloc[i] > self.regime_ema.iloc[i]
        regime_bear = self.regime_close.iloc[i] < self.regime_ema.iloc[i]

        if in_position:
            return Signal()

        atr = self.atr.iloc[i]
        if pd.isna(atr) or atr <= 0:
            return Signal()

        crossed_up = (not self._prev_fast_above.iloc[i]) and self._curr_fast_above.iloc[i]
        crossed_dn = self._prev_fast_above.iloc[i] and (not self._curr_fast_above.iloc[i])

        if crossed_up and regime_bull:
            sl = close - p["atr_stop_mult"] * atr
            return Signal(action="enter_long", stop_loss=float(sl), note="ema_cross_up")

        if crossed_dn and regime_bear:
            sl = close + p["atr_stop_mult"] * atr
            return Signal(action="enter_short", stop_loss=float(sl), note="ema_cross_dn")

        return Signal()