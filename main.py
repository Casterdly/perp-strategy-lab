"""Example entry point: run a single backtest + a walk-forward grid search.

Usage:
    python main.py --csv path/to/BTCUSDT_1m.csv
"""
from __future__ import annotations

import argparse

import pandas as pd

from mtf_backtester import (
    BacktestEngine, DataHandler, FrictionConfig, RiskManager, RsiMtfStrategy,
    WalkForwardOptimizer,
)
from mtf_backtester.optimizer import WFOConfig


def single_run(data: DataHandler) -> None:
    strategy = RsiMtfStrategy(
        regime_tf="1h", trigger_tf="5m",
        regime_rsi_len=14, regime_threshold=50.0,
        trigger_rsi_len=14, trigger_oversold=30.0,
        trigger_ma_len=14, swing_lookback=20,
    )
    engine = BacktestEngine(
        strategy=strategy,
        risk=RiskManager(risk_pct=0.01, max_leverage=40.0),
        friction=FrictionConfig(),
        starting_cash=10_000.0,
    )
    res = engine.run(data)
    print("\n=== Single backtest ===")
    print(res.tearsheet().T)


def grid_search(data: DataHandler) -> None:
    grid = {
        "regime_tf":         ["1h", "4h"],
        "trigger_tf":        ["5m", "15m"],
        "regime_rsi_len":    [14, 21],
        "regime_threshold":  [50, 55, 60],
        "trigger_rsi_len":   [9, 14],
        "trigger_oversold":  [25, 30, 35],
        "trigger_ma_len":    [9, 14, 21],
        "swing_lookback":    [10, 20, 40],
    }
    cfg = WFOConfig(
        is_fraction=0.7, n_splits=2,
        objective="profit_factor", min_trades_is=15,
    )
    wfo = WalkForwardOptimizer(RsiMtfStrategy, grid, cfg)
    out = wfo.run(data)
    print("\n=== Top IS configurations ===")
    print(out["top_is"].head(10).to_string(index=False))
    print("\n=== Out-of-sample validation ===")
    print(out["oos_winners"].to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="TradingView 1-minute CSV export")
    p.add_argument("--mode", choices=["single", "grid"], default="single")
    args = p.parse_args()

    data = DataHandler.from_tradingview_csv(args.csv)
    print(f"Loaded {len(data.df_1m):,} 1m bars from "
          f"{data.df_1m.index[0]} to {data.df_1m.index[-1]}")

    if args.mode == "single":
        single_run(data)
    else:
        grid_search(data)


if __name__ == "__main__":
    main()
