"""Compare backtest results across strategies (TradingView-style leaderboard)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import pandas as pd


DEFAULT_RANK_BY = ["profit_factor", "sharpe", "net_return"]


def load_results(results_dir: str | Path = "results") -> pd.DataFrame:
    root = Path(results_dir)
    if not root.exists():
        return pd.DataFrame()

    rows = []
    for meta_path in sorted(root.glob("*/meta.json")):
        with open(meta_path) as f:
            meta = json.load(f)
        row = {
            "run_id": meta.get("run_id", meta_path.parent.name),
            "strategy": meta.get("strategy"),
            "asset": meta.get("asset"),
            "venue": meta.get("venue"),
            "bars": meta.get("bars"),
            "start": meta.get("start"),
            "end": meta.get("end"),
            **meta.get("metrics", {}),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def leaderboard(
    df: pd.DataFrame,
    *,
    group_by: Optional[List[str]] = None,
    min_trades: int = 5,
    rank_by: Optional[List[str]] = None,
) -> pd.DataFrame:
    if df.empty:
        return df

    rank_by = rank_by or DEFAULT_RANK_BY
    out = df.copy()
    if "trades" in out.columns:
        out = out[out["trades"] >= min_trades]

    if group_by:
        agg = {col: "mean" for col in rank_by if col in out.columns}
        agg.update({col: "sum" for col in ("trades", "liquidations") if col in out.columns})
        out = out.groupby(group_by, as_index=False).agg(agg)

    sort_cols = [c for c in rank_by if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, ascending=[False] * len(sort_cols))
    return out.reset_index(drop=True)


def compare_strategies(results_dir: str | Path = "results") -> pd.DataFrame:
    return leaderboard(load_results(results_dir), group_by=["strategy", "asset", "venue"])


def best_per_asset(results_dir: str | Path = "results") -> pd.DataFrame:
    df = load_results(results_dir)
    if df.empty:
        return df
    df = leaderboard(df, min_trades=3)
    return df.sort_values("profit_factor", ascending=False).groupby("asset", as_index=False).first()