"""Walk-forward OOS gate — decide if perp configs are live-capital ready."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .experiments import ExperimentRunner, ExperimentCatalog
from .spec import load_experiment


DEFAULT_CONFIGS = [
    "configs/experiments/rsi_pullback.yaml",
    "configs/experiments/ema_trend.yaml",
    "configs/experiments/rsi_vol_vp_manual.yaml",
]


@dataclass
class GateCriteria:
    min_oos_trades: int = 5
    min_oos_profit_factor: float = 1.0
    min_oos_net_return: float = 0.0
    min_oos_win_rate: float = 0.35


@dataclass
class GateResult:
    experiment: str
    asset: str
    venue: str
    passed: bool
    reasons: List[str]
    oos_metrics: Dict[str, Any]
    is_metrics: Dict[str, Any]
    best_params: Dict[str, Any]
    evaluated_at: str


def evaluate_oos(
    oos_metrics: Dict[str, Any],
    *,
    criteria: GateCriteria,
) -> tuple[bool, List[str]]:
    reasons: List[str] = []
    trades = int(oos_metrics.get("trades", 0))
    pf = float(oos_metrics.get("profit_factor", 0))
    net_ret = float(oos_metrics.get("net_return", 0))
    win_rate = float(oos_metrics.get("win_rate", 0))

    if trades < criteria.min_oos_trades:
        reasons.append(f"oos_trades {trades} < {criteria.min_oos_trades}")
    if pf < criteria.min_oos_profit_factor:
        reasons.append(f"oos_profit_factor {pf:.2f} < {criteria.min_oos_profit_factor}")
    if net_ret < criteria.min_oos_net_return:
        reasons.append(f"oos_net_return {net_ret:.3f} < {criteria.min_oos_net_return}")
    if win_rate < criteria.min_oos_win_rate:
        reasons.append(f"oos_win_rate {win_rate:.2f} < {criteria.min_oos_win_rate}")

    return len(reasons) == 0, reasons


def run_oos_gate(
    config_paths: List[str | Path],
    *,
    catalog_dir: str | Path = "experiments",
    criteria: Optional[GateCriteria] = None,
    output_path: str | Path = "experiments/oos_gates.json",
) -> Dict[str, Any]:
    criteria = criteria or GateCriteria()
    runner = ExperimentRunner(ExperimentCatalog(catalog_dir))
    gates: List[GateResult] = []

    for path in config_paths:
        spec = load_experiment(path)
        out = runner.run_walk_forward(spec)
        if out["oos"].empty:
            gates.append(GateResult(
                experiment=spec.name,
                asset=spec.asset,
                venue=spec.venue,
                passed=False,
                reasons=["no_oos_survivors_from_is_sweep"],
                oos_metrics={},
                is_metrics={},
                best_params={},
                evaluated_at=datetime.now(timezone.utc).isoformat(),
            ))
            continue

        oos_row = out["oos"].iloc[0]
        oos_metrics = {k: oos_row[k] for k in oos_row.index if k not in ("params", "trial_id")}
        is_metrics = {}
        if not out["best"].empty:
            best = out["best"].iloc[0]
            is_metrics = {k: best[k] for k in best.index if k not in ("params", "trial_id")}

        passed, reasons = evaluate_oos(
            {k: oos_metrics.get(k) for k in ("trades", "profit_factor", "net_return", "win_rate")},
            criteria=criteria,
        )
        gates.append(GateResult(
            experiment=spec.name,
            asset=spec.asset,
            venue=spec.venue,
            passed=passed,
            reasons=reasons,
            oos_metrics=oos_metrics,
            is_metrics=is_metrics,
            best_params=out.get("best_params", {}),
            evaluated_at=datetime.now(timezone.utc).isoformat(),
        ))

    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "criteria": asdict(criteria),
        "passed_count": sum(1 for g in gates if g.passed),
        "total": len(gates),
        "hyperliquid_live_allowed": any(
            g.passed and g.venue == "hyperliquid" for g in gates
        ),
        "gates": [asdict(g) for g in gates],
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    return payload


def load_oos_gates(path: str | Path = "experiments/oos_gates.json") -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text())