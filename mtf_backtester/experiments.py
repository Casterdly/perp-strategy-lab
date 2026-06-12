"""Experiment runner — explore, sweep, and catalog rule-based strategies."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .assets import Asset
from .data import DataHandler
from .engine import BacktestEngine, BacktestResult
from .fetcher import load_or_fetch
from .risk import RiskManager
from .rule_strategy import RuleStrategy
from .spec import (
    ExperimentSpec,
    expand_sweep,
    load_experiment,
    parse_strategy_spec,
    save_json,
)
from .venues import friction_config


@dataclass
class TrialResult:
    experiment: str
    trial_id: str
    params: Dict[str, Any]
    metrics: Dict[str, float]
    strategy_name: str
    asset: str
    venue: str


class ExperimentCatalog:
    """Persistent store of exploration runs."""

    def __init__(self, root: str | Path = "experiments"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.csv"

    def record(self, trial: TrialResult, result: BacktestResult) -> Path:
        run_dir = self.root / trial.experiment / trial.trial_id
        run_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "trial": asdict(trial),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        save_json(run_dir / "trial.json", payload)
        result.tearsheet().to_csv(run_dir / "metrics.csv", index=False)
        if len(result.trades):
            result.trades.to_csv(run_dir / "trades.csv", index=False)
        result.equity_curve.to_csv(run_dir / "equity.csv")

        row = {
            "experiment": trial.experiment,
            "trial_id": trial.trial_id,
            "strategy": trial.strategy_name,
            "asset": trial.asset,
            "venue": trial.venue,
            "params": json.dumps(trial.params, sort_keys=True),
            **trial.metrics,
        }
        self._append_index(row)
        return run_dir

    def _append_index(self, row: Dict[str, Any]) -> None:
        df = pd.DataFrame([row])
        if self.index_path.exists():
            df = pd.concat([pd.read_csv(self.index_path), df], ignore_index=True)
        df.to_csv(self.index_path, index=False)

    def load_index(self) -> pd.DataFrame:
        if not self.index_path.exists():
            return pd.DataFrame()
        return pd.read_csv(self.index_path)

    def leaderboard(
        self,
        experiment: Optional[str] = None,
        *,
        min_trades: int = 5,
        objective: str = "profit_factor",
    ) -> pd.DataFrame:
        df = self.load_index()
        if df.empty:
            return df
        if experiment:
            df = df[df["experiment"] == experiment]
        if "trades" in df.columns:
            df = df[df["trades"] >= min_trades]
        if objective in df.columns:
            df = df.sort_values(objective, ascending=False)
        return df.reset_index(drop=True)


class ExperimentRunner:
    """Run parameter sweeps over declarative rule strategies."""

    def __init__(self, catalog: Optional[ExperimentCatalog] = None):
        self.catalog = catalog or ExperimentCatalog()

    def run_file(self, path: str | Path) -> pd.DataFrame:
        return self.run(load_experiment(path))

    def run(self, spec: ExperimentSpec) -> pd.DataFrame:
        asset = Asset.from_str(spec.asset)
        data = load_or_fetch(asset, days=spec.days)
        param_sets = expand_sweep(spec.sweep)
        trials: List[TrialResult] = []

        for params in param_sets:
            trial = self._run_trial(spec, data, params)
            trials.append(trial)

        return self._trials_frame(trials)

    def run_walk_forward(self, spec: ExperimentSpec) -> Dict[str, pd.DataFrame]:
        """Sweep on in-sample, validate best params out-of-sample."""
        asset = Asset.from_str(spec.asset)
        data = load_or_fetch(asset, days=spec.days)
        wf = spec.walk_forward or {}
        is_fraction = float(wf.get("is_fraction", 0.7))
        cut = int(len(data.df_1m) * is_fraction)
        is_data = DataHandler(data.df_1m.iloc[:cut])
        oos_data = DataHandler(data.df_1m.iloc[cut:])

        is_results = []
        for params in expand_sweep(spec.sweep):
            trial = self._run_trial(spec, is_data, params, sample="IS", persist=False)
            is_results.append(trial)

        is_df = self._trials_frame(is_results)
        survivors = is_df[is_df["trades"] >= spec.min_trades]
        if survivors.empty:
            return {"is": is_df, "oos": pd.DataFrame(), "best": pd.DataFrame()}

        best = survivors.sort_values(spec.objective, ascending=False).iloc[0]
        raw_params = best["params"]
        best_params = json.loads(raw_params) if isinstance(raw_params, str) else dict(raw_params)
        oos_trial = self._run_trial(spec, oos_data, best_params, sample="OOS")
        oos_df = self._trials_frame([oos_trial])

        out_dir = self.catalog.root / spec.name
        out_dir.mkdir(parents=True, exist_ok=True)
        save_json(out_dir / "best_params.json", {
            "experiment": spec.name,
            "asset": spec.asset,
            "best_is_params": best_params,
            "is_metrics": {k: best[k] for k in best.index if k != "params"},
            "oos_metrics": oos_trial.metrics,
        })

        return {"is": is_df, "oos": oos_df, "best": best.to_frame().T, "best_params": best_params}

    def _run_trial(
        self,
        spec: ExperimentSpec,
        data: DataHandler,
        params: Dict[str, Any],
        sample: str = "FULL",
        persist: bool = True,
    ) -> TrialResult:
        strategy_spec = parse_strategy_spec(spec.strategy, params)
        strategy = RuleStrategy(strategy_spec)
        engine = BacktestEngine(
            strategy=strategy,
            risk=RiskManager(risk_pct=spec.risk_pct, max_leverage=spec.max_leverage),
            friction=friction_config(spec.venue, Asset.from_str(spec.asset)),
            starting_cash=spec.starting_cash,
        )
        result = engine.run(data)
        trial_id = self._trial_id(strategy_spec.name, params, sample)
        trial = TrialResult(
            experiment=spec.name,
            trial_id=trial_id,
            params=params,
            metrics=result.metrics,
            strategy_name=strategy_spec.name,
            asset=spec.asset,
            venue=spec.venue,
        )
        if persist:
            self.catalog.record(trial, result)
        return trial

    @staticmethod
    def _trial_id(name: str, params: Dict[str, Any], sample: str) -> str:
        blob = json.dumps({"name": name, "params": params, "sample": sample}, sort_keys=True)
        digest = hashlib.sha1(blob.encode()).hexdigest()[:10]
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        return f"{name}_{sample}_{digest}_{ts}"

    @staticmethod
    def _trials_frame(trials: List[TrialResult]) -> pd.DataFrame:
        rows = []
        for t in trials:
            rows.append({
                "experiment": t.experiment,
                "trial_id": t.trial_id,
                "strategy": t.strategy_name,
                "asset": t.asset,
                "venue": t.venue,
                "params": json.dumps(t.params),
                **t.metrics,
            })
        return pd.DataFrame(rows)