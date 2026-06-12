"""Load and validate declarative strategy specs (YAML/JSON)."""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

from .indicators import IndicatorSpec


_PLACEHOLDER = re.compile(r"^\$([a-zA-Z_][a-zA-Z0-9_]*)$")


@dataclass
class StopSpec:
    kind: str
    tf: Optional[str] = None
    lookback: Optional[int] = None
    indicator: Optional[str] = None
    mult: Optional[float] = None
    pct: Optional[float] = None
    buffer_pct: float = 0.001


@dataclass
class StrategySpec:
    name: str
    regime_tf: str
    trigger_tf: str
    indicators: List[IndicatorSpec]
    entry_long: Optional[Dict] = None
    entry_short: Optional[Dict] = None
    exit_long: Optional[Dict] = None
    exit_short: Optional[Dict] = None
    stop_long: Optional[StopSpec] = None
    stop_short: Optional[StopSpec] = None
    take_profit_long: Optional[StopSpec] = None
    take_profit_short: Optional[StopSpec] = None
    description: str = ""


@dataclass
class ExperimentSpec:
    name: str
    asset: str
    venue: str
    strategy: Dict[str, Any]
    days: int = 90
    starting_cash: float = 10_000.0
    risk_pct: float = 0.01
    max_leverage: float = 40.0
    sweep: Dict[str, List[Any]] = field(default_factory=dict)
    walk_forward: Optional[Dict[str, Any]] = None
    objective: str = "profit_factor"
    min_trades: int = 5


def _substitute(obj: Any, params: Dict[str, Any]) -> Any:
    if isinstance(obj, dict):
        return {k: _substitute(v, params) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute(v, params) for v in obj]
    if isinstance(obj, str):
        m = _PLACEHOLDER.match(obj)
        if m:
            key = m.group(1)
            if key not in params:
                raise KeyError(f"Sweep param '${key}' not provided")
            return params[key]
    return obj


def _parse_indicator(id_: str, raw: Dict[str, Any]) -> IndicatorSpec:
    return IndicatorSpec(
        id=id_,
        tf=str(raw["tf"]),
        kind=str(raw["kind"]),
        length=raw.get("length"),
        fast=raw.get("fast"),
        slow=raw.get("slow"),
        signal=raw.get("signal"),
        source=str(raw.get("source", "close")),
        bins=raw.get("bins"),
        value_area_pct=raw.get("value_area_pct"),
        mult=raw.get("mult"),
    )


def _parse_stop(raw: Optional[Dict[str, Any]]) -> Optional[StopSpec]:
    if not raw:
        return None
    return StopSpec(
        kind=str(raw["kind"]),
        tf=raw.get("tf"),
        lookback=raw.get("lookback"),
        indicator=raw.get("indicator"),
        mult=raw.get("mult"),
        pct=raw.get("pct"),
        buffer_pct=float(raw.get("buffer_pct", 0.001)),
    )


def parse_strategy_spec(raw: Dict[str, Any], params: Optional[Dict[str, Any]] = None) -> StrategySpec:
    data = _substitute(copy.deepcopy(raw), params or {})
    indicators = [_parse_indicator(k, v) for k, v in data.get("indicators", {}).items()]
    return StrategySpec(
        name=str(data.get("name", "unnamed")),
        regime_tf=str(data.get("regime_tf", "1h")),
        trigger_tf=str(data.get("trigger_tf", "5m")),
        indicators=indicators,
        entry_long=data.get("entry_long"),
        entry_short=data.get("entry_short"),
        exit_long=data.get("exit_long"),
        exit_short=data.get("exit_short"),
        stop_long=_parse_stop(data.get("stop_long")),
        stop_short=_parse_stop(data.get("stop_short")),
        take_profit_long=_parse_stop(data.get("take_profit_long")),
        take_profit_short=_parse_stop(data.get("take_profit_short")),
        description=str(data.get("description", "")),
    )


def parse_experiment_spec(raw: Dict[str, Any]) -> ExperimentSpec:
    return ExperimentSpec(
        name=str(raw.get("name", "experiment")),
        asset=str(raw["asset"]),
        venue=str(raw.get("venue", "hyperliquid")),
        strategy=raw["strategy"],
        days=int(raw.get("days", 90)),
        starting_cash=float(raw.get("starting_cash", 10_000)),
        risk_pct=float(raw.get("risk_pct", 0.01)),
        max_leverage=float(raw.get("max_leverage", 40)),
        sweep=raw.get("sweep", {}),
        walk_forward=raw.get("walk_forward"),
        objective=str(raw.get("objective", "profit_factor")),
        min_trades=int(raw.get("min_trades", 5)),
    )


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def load_experiment(path: str | Path) -> ExperimentSpec:
    data = load_yaml(path)
    return parse_experiment_spec(data)


def expand_sweep(sweep: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    if not sweep:
        return [{}]
    keys = list(sweep.keys())
    combos: List[Dict[str, Any]] = [{}]
    for key in keys:
        next_combos = []
        for combo in combos:
            for value in sweep[key]:
                c = combo.copy()
                c[key] = value
                next_combos.append(c)
        combos = next_combos
    return combos


def save_json(path: str | Path, payload: Dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f, indent=2, default=str)