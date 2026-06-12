"""Declarative rule-based strategy — pure logic, zero discretion."""
from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

from .indicators import IndicatorSpec, build_indicator_series
from .rules import RuleEngine
from .spec import StopSpec, StrategySpec, parse_strategy_spec
from .strategy import BaseStrategy, Signal


class RuleStrategy(BaseStrategy):
    """Strategy defined entirely by indicators + rule trees in a spec."""

    name = "RuleStrategy"

    def __init__(self, spec: StrategySpec | Dict, params: Optional[Dict] = None):
        if isinstance(spec, dict):
            spec = parse_strategy_spec(spec, params)
        self.spec = spec
        super().__init__()
        self.regime_tf = spec.regime_tf
        self.trigger_tf = spec.trigger_tf
        self._engine: Optional[RuleEngine] = None
        self._stops: Dict[str, pd.Series] = {}

    def required_timeframes(self) -> list:
        tfs = {self.regime_tf, self.trigger_tf}
        for ind in self.spec.indicators:
            tfs.add(ind.tf)
        for stop in (self.spec.stop_long, self.spec.stop_short,
                     self.spec.take_profit_long, self.spec.take_profit_short):
            if stop and stop.tf:
                tfs.add(stop.tf)
        return sorted(tfs, key=lambda x: (len(x), x))

    def prepare(self, views: Dict[str, pd.DataFrame]) -> None:
        base_index = views[self.trigger_tf].index
        specs = [
            IndicatorSpec(
                id=ind.id, tf=ind.tf, kind=ind.kind, length=ind.length,
                fast=ind.fast, slow=ind.slow, signal=ind.signal, source=ind.source,
                bins=ind.bins, value_area_pct=ind.value_area_pct, mult=ind.mult,
            )
            for ind in self.spec.indicators
        ]
        series = build_indicator_series(specs, views, base_index)
        self._engine = RuleEngine(series)
        self._stops = self._precompute_stops(series, views, base_index)

    def on_bar(self, i: int, t: pd.Timestamp, bar: pd.Series, in_position: bool) -> Signal:
        eng = self._engine
        assert eng is not None

        if in_position:
            if self.spec.exit_long and eng.at(self.spec.exit_long, i):
                return Signal(action="exit", note="exit_long_rule")
            if self.spec.exit_short and eng.at(self.spec.exit_short, i):
                return Signal(action="exit", note="exit_short_rule")
            return Signal()

        if self.spec.entry_long and eng.at(self.spec.entry_long, i):
            sl = self._stop_price("stop_long", i, bar["close"], side=1)
            tp = self._stop_price("take_profit_long", i, bar["close"], side=1)
            if sl is None:
                return Signal(note="entry_long_blocked_no_stop")
            return Signal(action="enter_long", stop_loss=sl, take_profit=tp, note="entry_long_rule")

        if self.spec.entry_short and eng.at(self.spec.entry_short, i):
            sl = self._stop_price("stop_short", i, bar["close"], side=-1)
            tp = self._stop_price("take_profit_short", i, bar["close"], side=-1)
            if sl is None:
                return Signal(note="entry_short_blocked_no_stop")
            return Signal(action="enter_short", stop_loss=sl, take_profit=tp, note="entry_short_rule")

        return Signal()

    def _stop_price(
        self, key: str, i: int, close: float, side: int,
    ) -> Optional[float]:
        series = self._stops.get(key)
        if series is None:
            return None
        val = series.iloc[i]
        if pd.isna(val):
            return None
        if side > 0 and val >= close:
            return None
        if side < 0 and val <= close:
            return None
        return float(val)

    def _precompute_stops(
        self,
        series: Dict[str, pd.Series],
        views: Dict[str, pd.DataFrame],
        base_index: pd.Index,
    ) -> Dict[str, pd.Series]:
        out: Dict[str, pd.Series] = {}
        mapping = {
            "stop_long": self.spec.stop_long,
            "stop_short": self.spec.stop_short,
            "take_profit_long": self.spec.take_profit_long,
            "take_profit_short": self.spec.take_profit_short,
        }
        for key, stop in mapping.items():
            if stop:
                side = -1 if "short" in key else 1
                out[key] = self._compute_stop(stop, series, views, base_index, side=side)
        return out

    def _compute_stop(
        self,
        stop: StopSpec,
        series: Dict[str, pd.Series],
        views: Dict[str, pd.DataFrame],
        base_index: pd.Index,
        side: int = 1,
    ) -> pd.Series:
        if stop.kind == "indicator":
            if not stop.indicator or stop.indicator not in series:
                raise ValueError(f"Stop references unknown indicator '{stop.indicator}'")
            return series[stop.indicator]

        view = views[stop.tf or self.trigger_tf]
        close = view["close"]

        if stop.kind == "atr_mult":
            if not stop.indicator or stop.indicator not in series:
                raise ValueError("atr_mult stop requires 'indicator' referencing ATR")
            atr = series[stop.indicator]
            mult = stop.mult or 1.5
            if side > 0:
                return close - mult * atr
            return close + mult * atr

        if stop.kind in ("swing_low", "lowest"):
            ind_id = stop.indicator
            if ind_id and ind_id in series:
                raw = series[ind_id]
            else:
                bars = view.drop_duplicates(subset=["open", "high", "low", "close"])
                raw = bars["low"].rolling(stop.lookback or 20).min()
                raw = raw.reindex(base_index, method="ffill")
            return raw * (1.0 - stop.buffer_pct)

        if stop.kind in ("swing_high", "highest"):
            ind_id = stop.indicator
            if ind_id and ind_id in series:
                raw = series[ind_id]
            else:
                bars = view.drop_duplicates(subset=["open", "high", "low", "close"])
                raw = bars["high"].rolling(stop.lookback or 20).max()
                raw = raw.reindex(base_index, method="ffill")
            return raw * (1.0 + stop.buffer_pct)

        if stop.kind == "fixed_pct":
            pct = stop.pct or 0.01
            if side > 0:
                return close * (1.0 - pct)
            return close * (1.0 + pct)

        raise ValueError(f"Unknown stop kind '{stop.kind}'")