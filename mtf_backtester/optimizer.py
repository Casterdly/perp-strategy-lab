"""Walk-Forward Optimizer with multiprocessing grid search.

Splits the dataset into rolling (or single) Train/Test windows, runs a
parameter grid in parallel on the In-Sample window, picks the best
configuration by a chosen objective, then evaluates it Out-of-Sample.
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import pandas as pd

from .data import DataHandler
from .engine import BacktestEngine, BacktestResult
from .risk import RiskManager
from .simulator import FrictionConfig
from .strategy import BaseStrategy


# ----------------------------------------------------------- worker fns
# Top-level functions so they pickle for ProcessPoolExecutor / Pool.

def _run_single(args) -> Dict:
    (df_1m_pickle, strategy_cls, params, risk_kwargs,
     friction_kwargs, starting_cash) = args

    data = DataHandler(df_1m_pickle)
    strategy = strategy_cls(**params)
    engine = BacktestEngine(
        strategy=strategy,
        risk=RiskManager(**risk_kwargs),
        friction=FrictionConfig(**friction_kwargs),
        starting_cash=starting_cash,
    )
    res = engine.run(data)
    out = {"params": params, **res.metrics}
    return out


@dataclass
class WFOConfig:
    is_fraction: float = 0.7              # in-sample share when single-split
    n_splits: int = 1                     # 1 = single split; >1 = rolling WFO
    objective: str = "profit_factor"      # metric to maximize on IS
    min_trades_is: int = 10               # filter overfit / no-signal configs
    n_workers: Optional[int] = None       # default = cpu_count() - 1
    starting_cash: float = 10_000.0
    risk_kwargs: Dict = field(default_factory=lambda: {"risk_pct": 0.01, "max_leverage": 40.0})
    friction_kwargs: Dict = field(default_factory=dict)


class WalkForwardOptimizer:
    def __init__(self, strategy_cls: Type[BaseStrategy], param_grid: Dict[str, List],
                 config: WFOConfig = WFOConfig()):
        self.strategy_cls = strategy_cls
        self.param_grid = param_grid
        self.cfg = config

    # ------------------------------------------------------------- grid

    def _expand_grid(self) -> List[Dict]:
        keys = list(self.param_grid.keys())
        combos = list(itertools.product(*[self.param_grid[k] for k in keys]))
        return [dict(zip(keys, combo)) for combo in combos]

    # -------------------------------------------------------- splitter

    def _splits(self, df: pd.DataFrame) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        n = len(df)
        if self.cfg.n_splits <= 1:
            cut = int(n * self.cfg.is_fraction)
            return [(df.iloc[:cut], df.iloc[cut:])]

        # Rolling walk-forward: equal-size folds, each with IS->OOS.
        fold_size = n // (self.cfg.n_splits + 1)
        splits = []
        for k in range(self.cfg.n_splits):
            is_end = fold_size * (k + 1)
            oos_end = fold_size * (k + 2)
            splits.append((df.iloc[:is_end], df.iloc[is_end:oos_end]))
        return splits

    # ----------------------------------------------------------- run

    def run(self, data: DataHandler) -> Dict:
        grid = self._expand_grid()
        splits = self._splits(data.df_1m)
        n_workers = self.cfg.n_workers or max(1, (os.cpu_count() or 2) - 1)

        all_fold_results: List[Dict] = []
        oos_winners: List[Dict] = []

        for fold_idx, (is_df, oos_df) in enumerate(splits):
            # 1) Run full grid on IS in parallel.
            tasks = [
                (is_df, self.strategy_cls, params,
                 self.cfg.risk_kwargs, self.cfg.friction_kwargs,
                 self.cfg.starting_cash)
                for params in grid
            ]
            with mp.get_context("spawn").Pool(processes=n_workers) as pool:
                is_results = pool.map(_run_single, tasks)

            for r in is_results:
                r["fold"] = fold_idx
                r["sample"] = "IS"
            all_fold_results.extend(is_results)

            # 2) Filter by min trades + pick best by objective.
            is_df_results = pd.DataFrame(is_results)
            survivors = is_df_results[is_df_results["trades"] >= self.cfg.min_trades_is]
            if survivors.empty:
                continue
            survivors = survivors.replace([np.inf, -np.inf], np.nan).dropna(
                subset=[self.cfg.objective]
            )
            if survivors.empty:
                continue
            best_row = survivors.sort_values(self.cfg.objective, ascending=False).iloc[0]
            best_params = best_row["params"]

            # 3) Evaluate winner on OOS.
            oos_metrics = _run_single((
                oos_df, self.strategy_cls, best_params,
                self.cfg.risk_kwargs, self.cfg.friction_kwargs,
                self.cfg.starting_cash,
            ))
            oos_metrics["fold"] = fold_idx
            oos_metrics["sample"] = "OOS"
            oos_winners.append(oos_metrics)
            all_fold_results.append(oos_metrics)

        all_df = pd.DataFrame(all_fold_results)
        oos_df = pd.DataFrame(oos_winners)

        # Top-N tearsheet across folds (by IS objective).
        top_is = (
            all_df[all_df["sample"] == "IS"]
            .sort_values(self.cfg.objective, ascending=False)
            .head(20)
        )

        return {
            "all_results": all_df,
            "oos_winners": oos_df,
            "top_is": top_is,
            "tearsheet": self._tearsheet(top_is, oos_df),
        }

    # --------------------------------------------------- tearsheet

    @staticmethod
    def _tearsheet(top_is: pd.DataFrame, oos: pd.DataFrame) -> pd.DataFrame:
        cols = ["params", "trades", "win_rate", "profit_factor",
                "max_drawdown", "net_return", "sharpe", "liquidations", "sample", "fold"]
        frames = []
        if not top_is.empty:
            frames.append(top_is[[c for c in cols if c in top_is.columns]])
        if not oos.empty:
            frames.append(oos[[c for c in cols if c in oos.columns]])
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)
