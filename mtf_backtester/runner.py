"""Batch backtest runner — test many strategies × assets × venues."""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from .assets import Asset
from .data import DataHandler
from .engine import BacktestEngine, BacktestResult
from .fetcher import load_or_fetch
from .registry import build_strategy, ensure_strategies_loaded, get_strategy
from .risk import RiskManager
from .venues import friction_config, get_venue


@dataclass
class RunSpec:
    strategy: str
    asset: str
    venue: str = "hyperliquid"
    params: Dict[str, Any] = field(default_factory=dict)
    csv_path: Optional[str] = None
    days: int = 90
    starting_cash: float = 10_000.0
    risk_pct: float = 0.01
    max_leverage: float = 40.0


@dataclass
class RunRecord:
    strategy: str
    asset: str
    venue: str
    params: Dict[str, Any]
    metrics: Dict[str, float]
    run_id: str
    bars: int
    start: str
    end: str


class BatchRunner:
    def __init__(self, results_dir: str | Path = "results"):
        ensure_strategies_loaded()
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def run_one(self, spec: RunSpec) -> RunRecord:
        asset = Asset.from_str(spec.asset)
        get_venue(spec.venue)
        get_strategy(spec.strategy)

        data = load_or_fetch(asset, csv_path=spec.csv_path, days=spec.days)
        result = self._execute(spec, data)
        record = self._to_record(spec, data, result)
        self._persist(record, result)
        return record

    def run_many(self, specs: List[RunSpec]) -> pd.DataFrame:
        records = [self.run_one(s) for s in specs]
        return self.records_to_frame(records)

    def run_matrix(
        self,
        strategies: List[str],
        assets: List[str],
        venues: Optional[List[str]] = None,
        **kwargs,
    ) -> pd.DataFrame:
        venues = venues or ["hyperliquid"]
        specs = [
            RunSpec(strategy=st, asset=a, venue=v, **kwargs)
            for st, a, v in itertools.product(strategies, assets, venues)
        ]
        return self.run_many(specs)

    def run_from_yaml(self, path: str | Path) -> pd.DataFrame:
        with open(path) as f:
            cfg = yaml.safe_load(f)
        defaults = cfg.get("defaults", {})
        specs = []
        for item in cfg.get("runs", []):
            merged = {**defaults, **item}
            specs.append(RunSpec(**merged))
        return self.run_many(specs)

    def _execute(self, spec: RunSpec, data: DataHandler) -> BacktestResult:
        strategy = build_strategy(spec.strategy, spec.params)
        engine = BacktestEngine(
            strategy=strategy,
            risk=RiskManager(risk_pct=spec.risk_pct, max_leverage=spec.max_leverage),
            friction=friction_config(spec.venue, Asset.from_str(spec.asset)),
            starting_cash=spec.starting_cash,
        )
        return engine.run(data)

    @staticmethod
    def _to_record(spec: RunSpec, data: DataHandler, result: BacktestResult) -> RunRecord:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_id = f"{spec.strategy}_{spec.asset}_{spec.venue}_{ts}"
        idx = data.df_1m.index
        return RunRecord(
            strategy=spec.strategy,
            asset=spec.asset,
            venue=spec.venue,
            params=spec.params,
            metrics=result.metrics,
            run_id=run_id,
            bars=len(data.df_1m),
            start=str(idx[0]),
            end=str(idx[-1]),
        )

    def _persist(self, record: RunRecord, result: BacktestResult) -> None:
        run_dir = self.results_dir / record.run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        meta = asdict(record)
        meta["params"] = record.params
        with open(run_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2, default=str)

        result.tearsheet().to_csv(run_dir / "metrics.csv", index=False)
        if len(result.trades):
            result.trades.to_csv(run_dir / "trades.csv", index=False)
        result.equity_curve.to_csv(run_dir / "equity.csv")

    @staticmethod
    def records_to_frame(records: List[RunRecord]) -> pd.DataFrame:
        rows = []
        for r in records:
            row = {
                "run_id": r.run_id,
                "strategy": r.strategy,
                "asset": r.asset,
                "venue": r.venue,
                "bars": r.bars,
                "start": r.start,
                "end": r.end,
                **r.metrics,
            }
            rows.append(row)
        return pd.DataFrame(rows)