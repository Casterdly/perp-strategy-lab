#!/usr/bin/env python3
"""Strategy exploration lab — define pure rules, sweep parameters, catalog results.

The system is NOT built around fixed strategies. You define rules in YAML,
sweep parameters to explore ideas, and compare outcomes with zero discretion.

Examples:
    python run.py explore --config configs/experiments/rsi_pullback.yaml
    python run.py explore --config configs/experiments/ema_trend.yaml --walk-forward
    python run.py validate --config configs/experiments/rsi_pullback.yaml
    python run.py catalog
    python run.py catalog --experiment rsi_pullback_btc
    python run.py fetch --asset BTC --days 30
    python run.py search --patterns poc_bounce,val_reclaim --assets BTC,ETH --days 30
    python run.py search --list-patterns
    python run.py dashboard              # foreground (manual)
    python run.py dashboard --install    # auto-start on login (one-time)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from mtf_backtester.assets import Asset, ASSET_SPECS
from mtf_backtester.experiments import ExperimentCatalog, ExperimentRunner
from mtf_backtester.fetcher import fetch_binance_1m, load_or_fetch, save_csv
from mtf_backtester.pattern_search import PatternSearcher, SearchConfig
from mtf_backtester.spec import expand_sweep, load_experiment, load_yaml, parse_strategy_spec
from mtf_backtester.venues import list_venues

_DISPLAY_COLS = (
    "pattern", "strategy", "asset", "venue", "trades", "net_return",
    "profit_factor", "win_rate", "max_drawdown", "sharpe", "params",
)


def _print_df(df, n: int = 15) -> None:
    if df.empty:
        print("(no results)")
        return
    cols = [c for c in _DISPLAY_COLS if c in df.columns]
    extra = [c for c in df.columns if c not in cols][:3]
    print(df[cols + extra].head(n).to_string(index=False))


def cmd_list(_: argparse.Namespace) -> None:
    print("\n=== How this works ===")
    print("  1. Copy configs/experiments/_template.yaml")
    print("  2. Define indicators + entry/exit/stop RULES (no Python required)")
    print("  3. Add a `sweep` block to explore parameter combinations")
    print("  4. Run: python run.py explore --config your_file.yaml")
    print("  5. Review: python run.py catalog")

    print("\n=== Pattern search (RSI + volume + volume profile) ===")
    print("  python run.py search --list-patterns")
    print("  python run.py search --assets BTC,ETH,SOL --days 30")

    print("\n=== Rule operators ===")
    ops = [
        "gt / lt / gte / lte / eq     compare indicator to value or another indicator",
        "cross_above / cross_below    crossover detection",
        "was_below / was_above        lookback touch (e.g. oversold tap)",
        "near / between               proximity to POC/VAH/VAL, inside value area",
        "all / any / not              combine rules logically",
    ]
    for line in ops:
        print(f"  {line}")

    print("\n=== Indicator kinds ===")
    print("  rsi, ema, sma, atr, rel_volume, volume_sma")
    print("  vp_poc, vp_vah, vp_val  (rolling volume profile)")
    print("  highest, lowest, close, dist_pct")

    print("\n=== Assets ===")
    for asset in Asset:
        spec = ASSET_SPECS[asset]
        print(f"  {asset.value:<4}  {spec.binance_spot_symbol}")

    print("\n=== Venues (no KYC, paper friction models) ===")
    for v in list_venues().values():
        print(f"  {v.name:<12}  taker={v.taker_fee*100:.3f}%  slip~{v.base_slippage_bps}bps")


def cmd_fetch(args: argparse.Namespace) -> None:
    asset = Asset.from_str(args.asset)
    df = fetch_binance_1m(asset, days=args.days)
    path = save_csv(df, args.out or f"data/{asset.value}_1m.csv")
    print(f"Saved {len(df):,} 1m bars → {path}")
    print(f"Range: {df.index[0]} → {df.index[-1]}")


def cmd_explore(args: argparse.Namespace) -> None:
    runner = ExperimentRunner(ExperimentCatalog(args.catalog_dir))
    spec = load_experiment(args.config)
    if args.asset:
        spec.asset = args.asset

    n_combos = len(expand_sweep(spec.sweep))
    print(f"\nExperiment: {spec.name}")
    print(f"  asset={spec.asset}  venue={spec.venue}  days={spec.days}")
    print(f"  sweep combinations: {n_combos}")
    print(f"  objective: {spec.objective}  min_trades: {spec.min_trades}")

    if args.walk_forward:
        out = runner.run_walk_forward(spec)
        print("\n=== In-sample top 10 ===")
        _print_df(out["is"], 10)
        if not out["oos"].empty:
            print("\n=== Best params validated out-of-sample ===")
            _print_df(out["oos"], 1)
            print(f"\n  best_params saved → {args.catalog_dir}/{spec.name}/best_params.json")
            print(f"  {json.dumps(out['best_params'], indent=2)}")
    else:
        df = runner.run(spec)
        ranked = df.sort_values(spec.objective, ascending=False)
        survivors = ranked[ranked["trades"] >= spec.min_trades]
        print(f"\n=== Top results (by {spec.objective}) ===")
        _print_df(survivors if not survivors.empty else ranked, args.top)


def cmd_cross_validate(args: argparse.Namespace) -> None:
    """Apply fixed params from walk-forward to other assets (generalization test)."""
    from mtf_backtester.engine import BacktestEngine
    from mtf_backtester.risk import RiskManager
    from mtf_backtester.rule_strategy import RuleStrategy
    from mtf_backtester.venues import friction_config
    from mtf_backtester.volume_profile import clear_vp_cache

    spec = load_experiment(args.config)
    if args.asset:
        spec.asset = args.asset

    with open(args.params_file) as f:
        payload = json.load(f)
    params = payload.get("best_is_params", payload.get("params", payload))

    assets = [a.strip() for a in args.assets.split(",")]
    rows = []
    clear_vp_cache()

    for asset in assets:
        spec.asset = asset
        strategy_spec = parse_strategy_spec(spec.strategy, params)
        data = load_or_fetch(Asset.from_str(asset), days=spec.days)
        engine = BacktestEngine(
            strategy=RuleStrategy(strategy_spec),
            risk=RiskManager(risk_pct=spec.risk_pct, max_leverage=spec.max_leverage),
            friction=friction_config(spec.venue, Asset.from_str(asset)),
            starting_cash=spec.starting_cash,
        )
        result = engine.run(data)
        rows.append({"asset": asset, **result.metrics})

    df = pd.DataFrame(rows)
    print(f"\n=== Cross-asset validation (fixed params) ===")
    print(f"  params: {json.dumps(params)}")
    print(df.to_string(index=False))


def cmd_validate(args: argparse.Namespace) -> None:
    """Run a single spec (first sweep combo or defaults) — quick sanity check."""
    from mtf_backtester.engine import BacktestEngine
    from mtf_backtester.risk import RiskManager
    from mtf_backtester.rule_strategy import RuleStrategy
    from mtf_backtester.venues import friction_config

    spec = load_experiment(args.config)
    if args.asset:
        spec.asset = args.asset
    if args.params:
        params = json.loads(args.params)
    elif args.params_file:
        with open(args.params_file) as f:
            payload = json.load(f)
        params = payload.get("best_is_params", payload)
    else:
        params = expand_sweep(spec.sweep)[0] if spec.sweep else {}
    strategy_spec = parse_strategy_spec(spec.strategy, params)

    print(f"\n=== Validating: {strategy_spec.name} ===")
    print(f"  {strategy_spec.description or '(no description)'}")
    print(f"  regime_tf={strategy_spec.regime_tf}  trigger_tf={strategy_spec.trigger_tf}")
    print(f"  indicators: {[i.id for i in strategy_spec.indicators]}")
    if params:
        print(f"  params: {params}")

    data = load_or_fetch(Asset.from_str(spec.asset), days=spec.days)
    engine = BacktestEngine(
        strategy=RuleStrategy(strategy_spec),
        risk=RiskManager(risk_pct=spec.risk_pct, max_leverage=spec.max_leverage),
        friction=friction_config(spec.venue, Asset.from_str(spec.asset)),
        starting_cash=spec.starting_cash,
    )
    result = engine.run(data)
    print(f"\n  bars: {len(data.df_1m):,}")
    print(result.tearsheet().T)


def cmd_search(args: argparse.Namespace) -> None:
    searcher = PatternSearcher()

    if args.list_patterns:
        print("\n=== Searchable pattern families ===")
        for p in searcher.list_patterns():
            print(f"  {p['id']:<16}  {p['description']}")
        return

    patterns = args.patterns.split(",") if args.patterns else None
    assets = [a.strip() for a in args.assets.split(",")]
    config = SearchConfig(
        assets=assets,
        venue=args.venue,
        days=args.days,
        patterns=patterns,
        min_trades=args.min_trades,
        objective=args.objective,
    )

    n_patterns = len(patterns or searcher.library)
    print(f"\nPattern search: {n_patterns} families × {len(assets)} assets × param sweeps")
    print(f"  venue={config.venue}  days={config.days}  objective={config.objective}")
    print("  (this may take a few minutes — volume profile is computed per trial)")

    df = searcher.run(config)
    print(f"\n=== Workable patterns (≥{config.min_trades} trades, by {config.objective}) ===")
    if df.empty:
        print("(no patterns met min_trades — try --min-trades 3 or --days 60)")
        return
    cols = [c for c in (
        "pattern", "asset", "trades", "net_return", "profit_factor",
        "win_rate", "max_drawdown", "sharpe", "params", "description",
    ) if c in df.columns]
    print(df[cols].head(args.top).to_string(index=False))
    print(f"\nFull results saved to experiments/searches/")


def cmd_oos_gate(args: argparse.Namespace) -> None:
    from mtf_backtester.oos_gate import DEFAULT_CONFIGS, run_oos_gate

    configs = args.configs.split(",") if args.configs else DEFAULT_CONFIGS
    print(f"\n=== Walk-forward OOS gate ({len(configs)} configs) ===")
    payload = run_oos_gate(
        configs,
        catalog_dir=args.catalog_dir,
        output_path=args.output,
    )
    print(f"  passed: {payload['passed_count']}/{payload['total']}")
    print(f"  hyperliquid_live_allowed: {payload['hyperliquid_live_allowed']}")
    print(f"  saved → {args.output}")
    for gate in payload["gates"]:
        status = "PASS" if gate["passed"] else "FAIL"
        reasons = ", ".join(gate["reasons"]) if gate["reasons"] else "ok"
        print(f"  [{status}] {gate['experiment']} ({gate['asset']}/{gate['venue']}) — {reasons}")


def cmd_dashboard(args: argparse.Namespace) -> None:
    import subprocess
    import sys

    root = Path(__file__).resolve().parent
    scripts = root / "scripts"

    if args.install_service:
        subprocess.run(["bash", str(scripts / "install-dashboard-service.sh")], check=False)
        return
    if args.uninstall_service:
        subprocess.run(["bash", str(scripts / "uninstall-dashboard-service.sh")], check=False)
        return
    if args.status:
        r = subprocess.run(
            ["launchctl", "print", f"gui/{__import__('os').getuid()}/com.connorteskey.income-hub"],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            print(r.stdout)
        else:
            print("Income hub service not installed. Run: python run.py dashboard --install")
        return

    server = root / "dashboard" / "server.py"
    subprocess.run([sys.executable, str(server)], check=False)


def cmd_catalog(args: argparse.Namespace) -> None:
    catalog = ExperimentCatalog(args.catalog_dir)
    df = catalog.leaderboard(
        args.experiment,
        min_trades=args.min_trades,
        objective=args.objective,
    )
    title = f"Experiment catalog{f' — {args.experiment}' if args.experiment else ''}"
    print(f"\n=== {title} ===")
    _print_df(df, args.top)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Rule-based strategy exploration lab (no fixed strategies)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("list", help="Show rule system reference")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("fetch", help="Download 1m OHLCV")
    sp.add_argument("--asset", required=True, choices=[a.value for a in Asset])
    sp.add_argument("--days", type=int, default=30)
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_fetch)

    sp = sub.add_parser("explore", help="Sweep parameters over a rule-based experiment")
    sp.add_argument("--config", required=True, help="YAML experiment spec")
    sp.add_argument("--asset", default=None, help="Override asset in config")
    sp.add_argument("--walk-forward", action="store_true", help="IS sweep + OOS validation")
    sp.add_argument("--catalog-dir", default="experiments")
    sp.add_argument("--top", type=int, default=15)
    sp.set_defaults(func=cmd_explore)

    sp = sub.add_parser("validate", help="Quick single-run check of one experiment spec")
    sp.add_argument("--config", required=True)
    sp.add_argument("--asset", default=None)
    sp.add_argument("--params", default=None, help="Fixed params JSON")
    sp.add_argument("--params-file", default=None, help="JSON file with best_is_params")
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("cross-validate", help="Test fixed params on multiple assets")
    sp.add_argument("--config", required=True)
    sp.add_argument("--params-file", required=True)
    sp.add_argument("--assets", default="ETH,SOL")
    sp.add_argument("--asset", default=None)
    sp.set_defaults(func=cmd_cross_validate)

    sp = sub.add_parser("oos-gate", help="Walk-forward OOS gate for perp live-capital readiness")
    sp.add_argument("--configs", default=None,
                    help="Comma-separated experiment YAML paths (default: built-in set)")
    sp.add_argument("--catalog-dir", default="experiments")
    sp.add_argument("--output", default="experiments/oos_gates.json")
    sp.set_defaults(func=cmd_oos_gate)

    sp = sub.add_parser("dashboard", help="Income hub dashboard (perp + liquidation)")
    sp.add_argument("--install", dest="install_service", action="store_true",
                    help="Install macOS auto-start service (login + keep-alive)")
    sp.add_argument("--uninstall", dest="uninstall_service", action="store_true",
                    help="Remove auto-start service")
    sp.add_argument("--status", action="store_true", help="Show LaunchAgent status")
    sp.set_defaults(func=cmd_dashboard)

    sp = sub.add_parser("catalog", help="Browse saved experiment results")
    sp.add_argument("--experiment", default=None)
    sp.add_argument("--catalog-dir", default="experiments")
    sp.add_argument("--min-trades", type=int, default=3)
    sp.add_argument("--objective", default="profit_factor")
    sp.add_argument("--top", type=int, default=20)
    sp.set_defaults(func=cmd_catalog)

    sp = sub.add_parser("search", help="Search RSI + volume + volume profile patterns")
    sp.add_argument("--list-patterns", action="store_true", help="Show pattern families")
    sp.add_argument("--patterns", default=None, help="Comma-separated pattern ids (default: all)")
    sp.add_argument("--assets", default="BTC,ETH,SOL")
    sp.add_argument("--venue", default="hyperliquid", choices=list(list_venues().keys()))
    sp.add_argument("--days", type=int, default=30)
    sp.add_argument("--min-trades", type=int, default=5)
    sp.add_argument("--objective", default="profit_factor")
    sp.add_argument("--top", type=int, default=15)
    sp.set_defaults(func=cmd_search)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()