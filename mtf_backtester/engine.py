"""Core event-driven backtest engine.

Iterates 1m bars; at each bar asks the strategy for a signal, sizes
through the RiskManager, and routes orders through the PerpSimulator.
Execution is at the *next* bar's open to avoid same-bar lookahead.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .data import DataHandler, tf_to_minutes
from .risk import RiskManager
from .simulator import FrictionConfig, PerpSimulator, Trade
from .strategy import BaseStrategy, Signal


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: Dict[str, float]
    params: Dict = field(default_factory=dict)

    def tearsheet(self) -> pd.DataFrame:
        return pd.DataFrame([self.metrics])


class BacktestEngine:
    def __init__(
        self,
        strategy: BaseStrategy,
        risk: RiskManager,
        friction: FrictionConfig,
        starting_cash: float = 10_000.0,
    ):
        self.strategy = strategy
        self.risk = risk
        self.friction = friction
        self.starting_cash = starting_cash

    # ------------------------------------------------------------- run

    def run(self, data: DataHandler) -> BacktestResult:
        # Build aligned MTF views once and hand to the strategy.
        views = data.build_views(self.strategy.required_timeframes())
        self.strategy.attach(views)

        df = data.df_1m
        opens = df["open"].values
        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        idx = df.index

        sim = PerpSimulator(self.friction, starting_cash=self.starting_cash)

        pending_signal: Optional[Signal] = None
        n = len(df)

        for i in range(n):
            t = idx[i]

            # 1) Resolve any pending order at this bar's open.
            if pending_signal is not None:
                sig = pending_signal
                pending_signal = None
                if sig.action == "exit" and sim.position is not None:
                    sim.close_signal(t, opens[i])
                elif sig.action in ("enter_long", "enter_short") and sim.position is None:
                    side = 1 if sig.action == "enter_long" else -1
                    entry_px = opens[i]
                    if sig.stop_loss is not None:
                        sizing = self.risk.size_for_trade(
                            equity=sim.equity(entry_px),
                            entry_price=entry_px,
                            stop_price=sig.stop_loss,
                            side=side,
                        )
                        if sizing.feasible and sizing.size > 0:
                            sim.submit_market(
                                time=t, price=entry_px, side=side,
                                size=sizing.size, leverage=sizing.leverage,
                                stop_loss=sig.stop_loss,
                                take_profit=sig.take_profit,
                            )

            # 2) Mark-to-market this bar (handles SL/TP/liq + funding).
            sim.on_bar(t, opens[i], highs[i], lows[i], closes[i], bar_minutes=1)

            # 3) Ask strategy for next-bar intent.
            in_pos = sim.position is not None
            sig = self.strategy.on_bar(i, t, df.iloc[i], in_pos)
            if sig.action is not None:
                pending_signal = sig

        # Build outputs.
        eq = pd.Series(
            [v for _, v in sim.equity_curve],
            index=[t for t, _ in sim.equity_curve],
            name="equity",
        )
        trades_df = self._trades_to_df(sim.trades)
        metrics = self._compute_metrics(eq, trades_df, self.starting_cash)
        return BacktestResult(equity_curve=eq, trades=trades_df, metrics=metrics)

    # ------------------------------------------------------ analytics

    @staticmethod
    def _trades_to_df(trades: List[Trade]) -> pd.DataFrame:
        if not trades:
            return pd.DataFrame(columns=[
                "entry_time", "exit_time", "side", "entry_price", "exit_price",
                "size", "leverage", "pnl", "fees", "reason",
            ])
        return pd.DataFrame([t.__dict__ for t in trades])

    @staticmethod
    def _compute_metrics(equity: pd.Series, trades: pd.DataFrame, start_cash: float) -> Dict[str, float]:
        out = {
            "trades": int(len(trades)),
            "net_return": float(equity.iloc[-1] / start_cash - 1.0) if len(equity) else 0.0,
            "final_equity": float(equity.iloc[-1]) if len(equity) else start_cash,
        }
        if len(trades):
            wins = trades[trades["pnl"] > 0]
            losses = trades[trades["pnl"] <= 0]
            out["win_rate"] = float(len(wins) / len(trades))
            gp = float(wins["pnl"].sum())
            gl = float(-losses["pnl"].sum())
            out["profit_factor"] = float(gp / gl) if gl > 0 else (np.inf if gp > 0 else 0.0)
            out["avg_win"] = float(wins["pnl"].mean()) if len(wins) else 0.0
            out["avg_loss"] = float(losses["pnl"].mean()) if len(losses) else 0.0
            out["liquidations"] = int((trades["reason"] == "liq").sum())
        else:
            out.update({"win_rate": 0.0, "profit_factor": 0.0,
                        "avg_win": 0.0, "avg_loss": 0.0, "liquidations": 0})

        if len(equity) > 1:
            roll_max = equity.cummax()
            dd = (equity - roll_max) / roll_max
            out["max_drawdown"] = float(dd.min())

            # Sharpe approximation on minute returns, annualized to 365*24*60.
            rets = equity.pct_change().dropna()
            if rets.std() > 0:
                out["sharpe"] = float(rets.mean() / rets.std() * np.sqrt(60 * 24 * 365))
            else:
                out["sharpe"] = 0.0
        else:
            out["max_drawdown"] = 0.0
            out["sharpe"] = 0.0
        return out
