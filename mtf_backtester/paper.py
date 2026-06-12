"""Paper trading session — candle-by-candle replay with full venue friction."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .assets import Asset
from .data import DataHandler
from .engine import BacktestEngine, BacktestResult
from .registry import build_strategy, ensure_strategies_loaded
from .risk import RiskManager
from .venues import friction_config, get_venue


@dataclass
class PaperSessionConfig:
    strategy: str
    asset: str
    venue: str = "hyperliquid"
    params: Dict = field(default_factory=dict)
    starting_cash: float = 10_000.0
    risk_pct: float = 0.01
    max_leverage: float = 40.0
    log_every_bars: int = 0


@dataclass
class PaperLedger:
    """Running account state during a paper session."""
    cash: float
    equity: float
    open_position: bool
    total_trades: int
    total_fees: float
    total_funding: float
    last_price: float
    venue: str
    asset: str
    strategy: str


class PaperTrader:
    """Replay historical candles as if live, using venue-specific friction."""

    def __init__(self, config: PaperSessionConfig, data: DataHandler):
        ensure_strategies_loaded()
        self.config = config
        self.data = data
        self.asset = Asset.from_str(config.asset)
        get_venue(config.venue)
        self._logs: List[Dict] = []

    def run(self) -> BacktestResult:
        cfg = self.config
        strategy = build_strategy(cfg.strategy, cfg.params)
        engine = BacktestEngine(
            strategy=strategy,
            risk=RiskManager(risk_pct=cfg.risk_pct, max_leverage=cfg.max_leverage),
            friction=friction_config(cfg.venue, self.asset),
            starting_cash=cfg.starting_cash,
        )
        result = engine.run(self.data)
        self._write_session_log(result)
        return result

    def ledger_snapshot(self, result: BacktestResult) -> PaperLedger:
        eq = result.equity_curve
        trades = result.trades
        total_fees = float(trades["fees"].sum()) if len(trades) else 0.0
        return PaperLedger(
            cash=float(eq.iloc[-1]) if len(eq) else self.config.starting_cash,
            equity=float(eq.iloc[-1]) if len(eq) else self.config.starting_cash,
            open_position=False,
            total_trades=len(trades),
            total_fees=total_fees,
            total_funding=0.0,
            last_price=float(self.data.df_1m["close"].iloc[-1]),
            venue=self.config.venue,
            asset=self.config.asset,
            strategy=self.config.strategy,
        )

    def _write_session_log(self, result: BacktestResult) -> Path:
        out_dir = Path("paper_sessions")
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        name = f"{self.config.strategy}_{self.config.asset}_{self.config.venue}_{ts}"
        session_dir = out_dir / name
        session_dir.mkdir(parents=True, exist_ok=True)

        ledger = self.ledger_snapshot(result)
        payload = {
            "config": asdict(self.config),
            "ledger": asdict(ledger),
            "metrics": result.metrics,
            "venue_friction": asdict(friction_config(self.config.venue, self.asset)),
        }
        with open(session_dir / "session.json", "w") as f:
            json.dump(payload, f, indent=2, default=str)

        result.tearsheet().to_csv(session_dir / "metrics.csv", index=False)
        if len(result.trades):
            result.trades.to_csv(session_dir / "trades.csv", index=False)
        result.equity_curve.to_csv(session_dir / "equity.csv")
        return session_dir