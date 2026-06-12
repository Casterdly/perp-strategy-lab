"""MACD multi-timeframe momentum strategy template."""
from __future__ import annotations

from typing import Dict

import pandas as pd

from ..registry import register_strategy
from ..strategy import BaseStrategy, Signal


@register_strategy(
    "macd_mtf",
    description="HTF MACD histogram sign filter + LTF MACD line/signal cross.",
    default_params={
        "regime_tf": "4h",
        "trigger_tf": "15m",
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_signal": 9,
        "swing_lookback": 20,
    },
    param_grid={
        "regime_tf": ["1h", "4h"],
        "trigger_tf": ["5m", "15m"],
        "macd_fast": [8, 12],
        "macd_slow": [21, 26],
        "swing_lookback": [10, 20, 40],
    },
    tags=["macd", "mtf", "momentum"],
)
class MacdMtfStrategy(BaseStrategy):
    name = "macd_mtf"

    def __init__(
        self,
        regime_tf: str = "4h",
        trigger_tf: str = "15m",
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        swing_lookback: int = 20,
        sl_buffer_pct: float = 0.001,
    ):
        super().__init__(
            macd_fast=macd_fast,
            macd_slow=macd_slow,
            macd_signal=macd_signal,
            swing_lookback=swing_lookback,
            sl_buffer_pct=sl_buffer_pct,
        )
        self.regime_tf = regime_tf
        self.trigger_tf = trigger_tf

    @staticmethod
    def _macd(close: pd.Series, fast: int, slow: int, signal: int):
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        hist = macd_line - signal_line
        return macd_line, signal_line, hist

    def prepare(self, views: Dict[str, pd.DataFrame]) -> None:
        p = self.params

        regime_bars = views[self.regime_tf].drop_duplicates(subset=["open", "high", "low", "close"])
        _, _, regime_hist = self._macd(
            regime_bars["close"], p["macd_fast"], p["macd_slow"], p["macd_signal"],
        )
        self.regime_hist = regime_hist.reindex(views[self.regime_tf].index, method="ffill")

        trig_bars = views[self.trigger_tf].drop_duplicates(subset=["open", "high", "low", "close"])
        macd_line, signal_line, _ = self._macd(
            trig_bars["close"], p["macd_fast"], p["macd_slow"], p["macd_signal"],
        )
        swing_low = trig_bars["low"].rolling(p["swing_lookback"]).min()
        swing_high = trig_bars["high"].rolling(p["swing_lookback"]).max()

        idx = views[self.trigger_tf].index
        self.macd_line = macd_line.reindex(idx, method="ffill")
        self.signal_line = signal_line.reindex(idx, method="ffill")
        self.swing_low = swing_low.reindex(idx, method="ffill")
        self.swing_high = swing_high.reindex(idx, method="ffill")
        self._prev_above = self.macd_line.shift(1) > self.signal_line.shift(1)
        self._curr_above = self.macd_line > self.signal_line

    def on_bar(self, i: int, t: pd.Timestamp, bar: pd.Series, in_position: bool) -> Signal:
        p = self.params
        regime_bull = self.regime_hist.iloc[i] > 0
        regime_bear = self.regime_hist.iloc[i] < 0

        if in_position:
            if self.regime_hist.iloc[i] * (1 if regime_bull else -1) <= 0:
                return Signal(action="exit", note="regime_flip")
            return Signal()

        crossed_up = (not self._prev_above.iloc[i]) and self._curr_above.iloc[i]
        crossed_dn = self._prev_above.iloc[i] and (not self._curr_above.iloc[i])

        if crossed_up and regime_bull:
            sl = self.swing_low.iloc[i]
            if pd.isna(sl) or sl >= bar["close"]:
                return Signal()
            return Signal(
                action="enter_long",
                stop_loss=float(sl * (1.0 - p["sl_buffer_pct"])),
                note="macd_cross_up",
            )

        if crossed_dn and regime_bear:
            sl = self.swing_high.iloc[i]
            if pd.isna(sl) or sl <= bar["close"]:
                return Signal()
            return Signal(
                action="enter_short",
                stop_loss=float(sl * (1.0 + p["sl_buffer_pct"])),
                note="macd_cross_dn",
            )

        return Signal()