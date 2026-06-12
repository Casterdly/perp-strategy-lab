"""Friction & Perpetual Futures execution simulator.

Models Hyperliquid-style fees, slippage, funding, and isolated-margin
liquidations for a single open position at a time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class FrictionConfig:
    # Hyperliquid defaults (rough approximation; tune to taste).
    taker_fee: float = 0.00045          # 4.5 bps
    maker_fee: float = 0.00015          # 1.5 bps
    max_slippage_bps: float = 2.0       # market-order slippage in basis points
    funding_rate_hourly: float = 0.00001125   # ~0.01125% per 8h => /8 hourly
    # Hyperliquid uses a maintenance margin ~ half initial; configurable.
    maintenance_margin_ratio: float = 0.005   # 0.5% (varies by asset)

    @property
    def slippage_frac(self) -> float:
        return self.max_slippage_bps / 10_000.0


@dataclass
class Position:
    side: int                # +1 long, -1 short
    entry_price: float
    size: float              # base asset units (always positive)
    leverage: float
    margin: float            # quote currency margin posted (isolated)
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    entry_time: pd.Timestamp = None
    notional: float = 0.0
    liq_price: float = 0.0

    def unrealized_pnl(self, price: float) -> float:
        return self.side * (price - self.entry_price) * self.size


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    side: int
    entry_price: float
    exit_price: float
    size: float
    leverage: float
    pnl: float                # net of fees/funding
    fees: float
    funding: float
    reason: str               # 'tp', 'sl', 'liq', 'signal'


class PerpSimulator:
    """Single-position perpetual futures simulator.

    Order semantics:
        * ``submit_market`` opens a position at the current bar's close +
          slippage and pays taker fees.
        * Each subsequent bar checks (in order): liquidation, stop-loss,
          take-profit. Any hit closes the position.
        * Funding is accrued each bar based on bar minutes.
    """

    def __init__(self, config: FrictionConfig, starting_cash: float = 10_000.0):
        self.cfg = config
        self.cash: float = starting_cash
        self.equity_curve: List[tuple] = []      # (timestamp, equity)
        self.trades: List[Trade] = []
        self.position: Optional[Position] = None
        self._accrued_fees: float = 0.0
        self._accrued_funding: float = 0.0

    # ------------------------------------------------------------- helpers

    @staticmethod
    def liquidation_price(side: int, entry: float, leverage: float, mmr: float) -> float:
        """Mathematical liquidation price for an isolated-margin position.

        Long:  liq = entry * (1 - 1/lev + mmr)
        Short: liq = entry * (1 + 1/lev - mmr)
        """
        if side > 0:
            return entry * (1.0 - 1.0 / leverage + mmr)
        return entry * (1.0 + 1.0 / leverage - mmr)

    def equity(self, mark_price: float) -> float:
        if self.position is None:
            return self.cash
        return self.cash + self.position.unrealized_pnl(mark_price)

    # ------------------------------------------------------------- orders

    def submit_market(
        self,
        time: pd.Timestamp,
        price: float,
        side: int,
        size: float,
        leverage: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> Optional[Position]:
        if self.position is not None or size <= 0:
            return None

        # Apply slippage adverse to the trader.
        slip = 1.0 + side * self.cfg.slippage_frac
        fill = price * slip

        notional = fill * size
        margin = notional / leverage
        if margin > self.cash:
            # Not enough cash even for required margin; reject.
            return None

        fee = notional * self.cfg.taker_fee
        self.cash -= fee
        self._accrued_fees += fee

        liq = self.liquidation_price(side, fill, leverage, self.cfg.maintenance_margin_ratio)

        self.position = Position(
            side=side, entry_price=fill, size=size, leverage=leverage,
            margin=margin, stop_loss=stop_loss, take_profit=take_profit,
            entry_time=time, notional=notional, liq_price=liq,
        )
        return self.position

    def _close(self, time: pd.Timestamp, price: float, reason: str) -> None:
        pos = self.position
        assert pos is not None
        # Adverse slippage on market exit.
        slip = 1.0 - pos.side * self.cfg.slippage_frac
        fill = price * slip

        gross = pos.side * (fill - pos.entry_price) * pos.size
        exit_notional = fill * pos.size
        fee = exit_notional * self.cfg.taker_fee
        self.cash += gross - fee
        self._accrued_fees += fee

        self.trades.append(Trade(
            entry_time=pos.entry_time, exit_time=time, side=pos.side,
            entry_price=pos.entry_price, exit_price=fill, size=pos.size,
            leverage=pos.leverage, pnl=gross - fee, fees=fee,
            funding=0.0,  # funding is bookkept separately on cash
            reason=reason,
        ))
        self.position = None

    def close_signal(self, time: pd.Timestamp, price: float) -> None:
        if self.position is not None:
            self._close(time, price, "signal")

    # ----------------------------------------------------- per-bar update

    def on_bar(
        self,
        time: pd.Timestamp,
        bar_open: float,
        bar_high: float,
        bar_low: float,
        bar_close: float,
        bar_minutes: int = 1,
    ) -> None:
        """Process a single bar: funding accrual + liquidation/SL/TP checks."""
        if self.position is not None:
            pos = self.position

            # 1) Funding (paid by long if positive, by short if negative).
            funding_amt = pos.notional * self.cfg.funding_rate_hourly * (bar_minutes / 60.0) * pos.side
            self.cash -= funding_amt
            self._accrued_funding += funding_amt

            # 2) Liquidation (checked first — most adverse).
            if pos.side > 0 and bar_low <= pos.liq_price:
                self.cash -= pos.margin            # margin wiped out
                self.cash += pos.side * (pos.liq_price - pos.entry_price) * pos.size
                # Net effect: equity at liq ~= cash_before - margin (capped).
                self.trades.append(Trade(
                    entry_time=pos.entry_time, exit_time=time, side=pos.side,
                    entry_price=pos.entry_price, exit_price=pos.liq_price,
                    size=pos.size, leverage=pos.leverage,
                    pnl=-pos.margin, fees=0.0, funding=0.0, reason="liq",
                ))
                self.position = None
            elif pos.side < 0 and bar_high >= pos.liq_price:
                self.cash -= pos.margin
                self.cash += pos.side * (pos.liq_price - pos.entry_price) * pos.size
                self.trades.append(Trade(
                    entry_time=pos.entry_time, exit_time=time, side=pos.side,
                    entry_price=pos.entry_price, exit_price=pos.liq_price,
                    size=pos.size, leverage=pos.leverage,
                    pnl=-pos.margin, fees=0.0, funding=0.0, reason="liq",
                ))
                self.position = None

            # 3) Stop-loss (intra-bar fill at SL price).
            if self.position is not None and pos.stop_loss is not None:
                if pos.side > 0 and bar_low <= pos.stop_loss:
                    self._close(time, pos.stop_loss, "sl")
                elif pos.side < 0 and bar_high >= pos.stop_loss:
                    self._close(time, pos.stop_loss, "sl")

            # 4) Take-profit.
            if self.position is not None and pos.take_profit is not None:
                if pos.side > 0 and bar_high >= pos.take_profit:
                    self._close(time, pos.take_profit, "tp")
                elif pos.side < 0 and bar_low <= pos.take_profit:
                    self._close(time, pos.take_profit, "tp")

        self.equity_curve.append((time, self.equity(bar_close)))
