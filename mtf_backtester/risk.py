"""Dynamic position sizing & leverage manager.

Given an account-risk percentage and an algorithmic stop-loss price,
compute the position size and (if necessary) leverage required to express
that risk — capped at a configurable maximum leverage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class SizingResult:
    size: float                 # base asset units
    leverage: float
    notional: float
    risk_quote: float           # quote-currency $ at risk if SL hit
    feasible: bool
    note: str = ""


class RiskManager:
    def __init__(self, risk_pct: float = 0.01, max_leverage: float = 40.0,
                 min_leverage: float = 1.0):
        if not 0 < risk_pct < 1:
            raise ValueError("risk_pct must be in (0, 1)")
        self.risk_pct = risk_pct
        self.max_leverage = max_leverage
        self.min_leverage = min_leverage

    def size_for_trade(
        self,
        equity: float,
        entry_price: float,
        stop_price: float,
        side: int,
    ) -> SizingResult:
        """Compute size + leverage given equity, entry, and SL.

        Risk per unit = |entry - stop|. Total $ at risk = equity * risk_pct.
        Size = risk$ / risk_per_unit. Leverage = max(1, notional / equity),
        capped at ``max_leverage``. If the cap is binding the trade is
        flagged infeasible (caller may skip or shrink).
        """
        if equity <= 0:
            return SizingResult(0, 0, 0, 0, False, "no_equity")

        risk_per_unit = abs(entry_price - stop_price)
        if risk_per_unit <= 0:
            return SizingResult(0, 0, 0, 0, False, "invalid_stop")

        # Sanity: stop must be on the right side of entry.
        if side > 0 and stop_price >= entry_price:
            return SizingResult(0, 0, 0, 0, False, "stop_above_long_entry")
        if side < 0 and stop_price <= entry_price:
            return SizingResult(0, 0, 0, 0, False, "stop_below_short_entry")

        risk_quote = equity * self.risk_pct
        size = risk_quote / risk_per_unit
        notional = size * entry_price

        # Required leverage to fund this notional.
        required_lev = max(self.min_leverage, notional / equity)
        if required_lev > self.max_leverage:
            # Shrink size to fit the leverage cap.
            max_notional = equity * self.max_leverage
            size = max_notional / entry_price
            notional = max_notional
            required_lev = self.max_leverage
            return SizingResult(size, required_lev, notional,
                                size * risk_per_unit, True, "leverage_capped")

        return SizingResult(size, required_lev, notional, risk_quote, True)
