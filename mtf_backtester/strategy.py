"""Strategy template (sandbox).

Strategies are pure signal generators — they take pre-aligned MTF data and
return entry/exit/stop intentions. The engine handles execution, risk
sizing, and friction.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

try:
    import pandas_ta as ta
except ImportError:  # graceful fallback so the module imports without the dep
    ta = None


@dataclass
class Signal:
    """Per-bar strategy output. Any field may be None for 'no action'."""
    action: Optional[str] = None     # 'enter_long', 'enter_short', 'exit', or None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    note: str = ""


class BaseStrategy(ABC):
    """Abstract strategy with a 'Regime' (HTF) and a 'Trigger' (LTF) split.

    Subclasses implement:
        * ``prepare(views)``    — pre-compute indicators on each TF view.
        * ``regime(idx, ...)``  — boolean filter from the higher TF.
        * ``trigger(idx, ...)`` — execution signal from the lower TF.

    The engine calls ``on_bar(idx, ...)`` which composes the two.
    """

    name: str = "BaseStrategy"
    # TFs the strategy needs the engine to provide via aligned views.
    regime_tf: str = "1h"
    trigger_tf: str = "5m"

    def __init__(self, **params):
        self.params: Dict = params
        self._views: Dict[str, pd.DataFrame] = {}
        self._prepared: bool = False

    # -------------------------------------------------- lifecycle hooks

    def attach(self, views: Dict[str, pd.DataFrame]) -> None:
        """Engine calls this once with aligned MTF dataframes."""
        self._views = views
        self.prepare(views)
        self._prepared = True

    @abstractmethod
    def prepare(self, views: Dict[str, pd.DataFrame]) -> None:
        ...

    @abstractmethod
    def on_bar(self, i: int, t: pd.Timestamp, bar: pd.Series, in_position: bool) -> Signal:
        ...

    # Convenience: required TFs for the engine to build views for.
    def required_timeframes(self) -> list:
        return [self.regime_tf, self.trigger_tf]


# ---------------------------------------------------------------- example


class RsiMtfStrategy(BaseStrategy):
    """Built-in example: 1H RSI regime + 5m RSI trigger.

    Long-only. Long when:
        * 1H RSI > regime_threshold       (uptrend regime)
        * 5m RSI tapped <= oversold and is now crossing above its MA
        * Stop-loss = recent 5m swing low (rolling min of N bars).

    Exit on opposite regime flip or stop / no explicit TP.
    """

    name = "RsiMtfStrategy"

    def __init__(
        self,
        regime_tf: str = "1h",
        trigger_tf: str = "5m",
        regime_rsi_len: int = 14,
        regime_threshold: float = 50.0,
        trigger_rsi_len: int = 14,
        trigger_oversold: float = 30.0,
        trigger_ma_len: int = 14,
        swing_lookback: int = 20,
        sl_buffer_pct: float = 0.001,
    ):
        super().__init__(
            regime_rsi_len=regime_rsi_len, regime_threshold=regime_threshold,
            trigger_rsi_len=trigger_rsi_len, trigger_oversold=trigger_oversold,
            trigger_ma_len=trigger_ma_len, swing_lookback=swing_lookback,
            sl_buffer_pct=sl_buffer_pct,
        )
        self.regime_tf = regime_tf
        self.trigger_tf = trigger_tf

    # --------------------------------------------------- indicator calc

    @staticmethod
    def _rsi(series: pd.Series, length: int) -> pd.Series:
        if ta is not None:
            return ta.rsi(series, length=length)
        # Fallback: Wilder's RSI without pandas_ta.
        delta = series.diff()
        up = delta.clip(lower=0.0)
        down = -delta.clip(upper=0.0)
        roll_up = up.ewm(alpha=1.0 / length, adjust=False).mean()
        roll_dn = down.ewm(alpha=1.0 / length, adjust=False).mean()
        rs = roll_up / roll_dn.replace(0, np.nan)
        return 100.0 - (100.0 / (1.0 + rs))

    def prepare(self, views: Dict[str, pd.DataFrame]) -> None:
        p = self.params

        # Regime TF — work in HTF native bars to avoid recomputing on 1m.
        # The aligned view repeats HTF rows over 1m; computing RSI on the
        # repeated series would be wrong. So pull the *unique* HTF closes.
        htf = views[self.regime_tf]
        htf_unique = htf[~htf.index.duplicated(keep="first")] \
            if htf.index.is_unique else htf
        # In the aligned view, HTF columns are forward-filled — collapse to
        # unique HTF bar boundaries, compute RSI, then re-align to 1m index.
        htf_bars = htf.drop_duplicates(subset=["open", "high", "low", "close"])
        regime_rsi = self._rsi(htf_bars["close"], p["regime_rsi_len"])
        # Re-broadcast across the original 1m index using ffill.
        self.regime_rsi = regime_rsi.reindex(htf.index, method="ffill")

        # Trigger TF.
        trig = views[self.trigger_tf]
        trig_bars = trig.drop_duplicates(subset=["open", "high", "low", "close"])
        trig_rsi = self._rsi(trig_bars["close"], p["trigger_rsi_len"])
        trig_rsi_ma = trig_rsi.rolling(p["trigger_ma_len"]).mean()
        swing_low = trig_bars["low"].rolling(p["swing_lookback"]).min()

        self.trigger_rsi = trig_rsi.reindex(trig.index, method="ffill")
        self.trigger_rsi_ma = trig_rsi_ma.reindex(trig.index, method="ffill")
        self.swing_low = swing_low.reindex(trig.index, method="ffill")

        # Track previous-bar RSI vs MA for cross detection.
        self._prev_rsi_above_ma = (self.trigger_rsi.shift(1) > self.trigger_rsi_ma.shift(1))
        self._curr_rsi_above_ma = (self.trigger_rsi > self.trigger_rsi_ma)
        self._tapped_oversold = (
            self.trigger_rsi.rolling(3).min() <= p["trigger_oversold"]
        )

    # ------------------------------------------------------- per-bar

    def on_bar(self, i: int, t: pd.Timestamp, bar: pd.Series, in_position: bool) -> Signal:
        p = self.params

        regime_ok = self.regime_rsi.iloc[i] > p["regime_threshold"] \
            if not pd.isna(self.regime_rsi.iloc[i]) else False

        if in_position:
            # Exit if regime flips bearish.
            if not regime_ok:
                return Signal(action="exit", note="regime_flip")
            return Signal()

        # Entry conditions.
        if not regime_ok:
            return Signal()

        crossed_up = (not self._prev_rsi_above_ma.iloc[i]) and self._curr_rsi_above_ma.iloc[i]
        oversold_recent = self._tapped_oversold.iloc[i]
        if crossed_up and oversold_recent:
            sl = self.swing_low.iloc[i]
            if pd.isna(sl) or sl >= bar["close"]:
                return Signal()
            sl = sl * (1.0 - p["sl_buffer_pct"])
            return Signal(action="enter_long", stop_loss=float(sl), note="rsi_cross")

        return Signal()
