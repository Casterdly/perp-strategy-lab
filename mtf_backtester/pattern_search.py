"""Automated pattern search — RSI × volume × volume profile hypotheses."""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from .assets import Asset
from .experiments import ExperimentCatalog, TrialResult
from .engine import BacktestEngine
from .fetcher import load_or_fetch
from .risk import RiskManager
from .rule_strategy import RuleStrategy
from .spec import parse_strategy_spec
from .venues import friction_config
from .volume_profile import clear_vp_cache


@dataclass
class PatternHit:
    pattern_id: str
    description: str
    asset: str
    venue: str
    params: Dict[str, Any]
    metrics: Dict[str, float]


# Shared indicator block reused across patterns.
def _base_indicators(
    regime_tf: str,
    trigger_tf: str,
    rsi_len: int,
    vp_lookback: int,
    vol_len: int,
    vp_bins: int = 30,
) -> Dict[str, Any]:
    return {
        "regime_rsi": {"tf": regime_tf, "kind": "rsi", "length": rsi_len},
        "trigger_rsi": {"tf": trigger_tf, "kind": "rsi", "length": rsi_len},
        "trigger_rsi_ma": {"tf": trigger_tf, "kind": "sma", "source": "trigger_rsi", "length": 14},
        "close_trig": {"tf": trigger_tf, "kind": "close"},
        "rel_volume": {"tf": trigger_tf, "kind": "rel_volume", "length": vol_len},
        "vp_poc": {
            "tf": trigger_tf, "kind": "vp_poc",
            "length": vp_lookback, "bins": vp_bins,
        },
        "vp_vah": {
            "tf": trigger_tf, "kind": "vp_vah",
            "length": vp_lookback, "bins": vp_bins,
        },
        "vp_val": {
            "tf": trigger_tf, "kind": "vp_val",
            "length": vp_lookback, "bins": vp_bins,
        },
        "swing_low": {"tf": trigger_tf, "kind": "lowest", "length": 20},
        "swing_high": {"tf": trigger_tf, "kind": "highest", "length": 20},
    }


def _pattern_library() -> Dict[str, Any]:
    """Hypothesis templates — each is a pure rule set to search."""
    return {
        "poc_bounce": {
            "description": "Bull regime + price near POC + RSI oversold bounce + volume spike",
            "build": lambda p: {
                "name": "poc_bounce",
                "regime_tf": p["regime_tf"],
                "trigger_tf": p["trigger_tf"],
                "indicators": _base_indicators(
                    p["regime_tf"], p["trigger_tf"],
                    p["rsi_len"], p["vp_lookback"], p["vol_len"], p.get("vp_bins", 30),
                ),
                "entry_long": {
                    "all": [
                        {"gt": ["regime_rsi", p["regime_bull"]]},
                        {"near": ["close_trig", "vp_poc", p["poc_proximity"]]},
                        {"was_below": ["trigger_rsi", p["oversold"], 3]},
                        {"cross_above": ["trigger_rsi", "trigger_rsi_ma"]},
                        {"gt": ["rel_volume", p["vol_spike"]]},
                    ],
                },
                "exit_long": {"lt": ["regime_rsi", p["regime_bull"]]},
                "stop_long": {"kind": "swing_low", "indicator": "swing_low"},
                "take_profit_long": {"kind": "indicator", "indicator": "vp_vah"},
            },
            "sweep": {
                "regime_tf": ["1h", "4h"],
                "trigger_tf": ["5m", "15m"],
                "rsi_len": [14],
                "vp_lookback": [48, 96],
                "vol_len": [20],
                "regime_bull": [50, 55],
                "oversold": [28, 32, 35],
                "vol_spike": [1.2, 1.5, 2.0],
                "poc_proximity": [0.003, 0.005, 0.008],
            },
        },
        "val_reclaim": {
            "description": "Bull regime + price reclaims VAL + volume confirmation",
            "build": lambda p: {
                "name": "val_reclaim",
                "regime_tf": p["regime_tf"],
                "trigger_tf": p["trigger_tf"],
                "indicators": _base_indicators(
                    p["regime_tf"], p["trigger_tf"],
                    p["rsi_len"], p["vp_lookback"], p["vol_len"],
                ),
                "entry_long": {
                    "all": [
                        {"gt": ["regime_rsi", p["regime_bull"]]},
                        {"cross_above": ["close_trig", "vp_val"]},
                        {"gt": ["trigger_rsi", p["rsi_confirm"]]},
                        {"gt": ["rel_volume", p["vol_spike"]]},
                    ],
                },
                "exit_long": {
                    "any": [
                        {"lt": ["regime_rsi", p["regime_bull"]]},
                        {"cross_above": ["close_trig", "vp_vah"]},
                    ],
                },
                "stop_long": {"kind": "indicator", "indicator": "vp_val", "buffer_pct": 0.002},
                "take_profit_long": {"kind": "indicator", "indicator": "vp_poc"},
            },
            "sweep": {
                "regime_tf": ["1h", "4h"],
                "trigger_tf": ["5m", "15m"],
                "rsi_len": [14],
                "vp_lookback": [48, 96],
                "vol_len": [20],
                "regime_bull": [48, 50],
                "rsi_confirm": [40, 45],
                "vol_spike": [1.3, 1.6, 2.0],
            },
        },
        "discount_fade": {
            "description": "Price below VAL (discount) + RSI oversold + high volume → target POC",
            "build": lambda p: {
                "name": "discount_fade",
                "regime_tf": p["regime_tf"],
                "trigger_tf": p["trigger_tf"],
                "indicators": _base_indicators(
                    p["regime_tf"], p["trigger_tf"],
                    p["rsi_len"], p["vp_lookback"], p["vol_len"],
                ),
                "entry_long": {
                    "all": [
                        {"gt": ["regime_rsi", p["regime_bull"]]},
                        {"lt": ["close_trig", "vp_val"]},
                        {"was_below": ["trigger_rsi", p["oversold"], 5]},
                        {"cross_above": ["trigger_rsi", p["oversold"]]},
                        {"gt": ["rel_volume", p["vol_spike"]]},
                    ],
                },
                "exit_long": {"cross_above": ["close_trig", "vp_poc"]},
                "stop_long": {"kind": "swing_low", "indicator": "swing_low"},
                "take_profit_long": {"kind": "indicator", "indicator": "vp_poc"},
            },
            "sweep": {
                "regime_tf": ["1h"],
                "trigger_tf": ["5m", "15m"],
                "rsi_len": [14],
                "vp_lookback": [48, 96, 192],
                "vol_len": [20],
                "regime_bull": [45, 50],
                "oversold": [30, 35],
                "vol_spike": [1.2, 1.5],
            },
        },
        "vah_rejection": {
            "description": "Bear regime + price near VAH + RSI overbought rejection + volume",
            "build": lambda p: {
                "name": "vah_rejection",
                "regime_tf": p["regime_tf"],
                "trigger_tf": p["trigger_tf"],
                "indicators": _base_indicators(
                    p["regime_tf"], p["trigger_tf"],
                    p["rsi_len"], p["vp_lookback"], p["vol_len"],
                ),
                "entry_short": {
                    "all": [
                        {"lt": ["regime_rsi", p["regime_bear"]]},
                        {"near": ["close_trig", "vp_vah", p["vah_proximity"]]},
                        {"was_above": ["trigger_rsi", p["overbought"], 3]},
                        {"cross_below": ["trigger_rsi", "trigger_rsi_ma"]},
                        {"gt": ["rel_volume", p["vol_spike"]]},
                    ],
                },
                "exit_short": {"gt": ["regime_rsi", p["regime_bear"]]},
                "stop_short": {"kind": "swing_high", "indicator": "swing_high"},
                "take_profit_short": {"kind": "indicator", "indicator": "vp_poc"},
            },
            "sweep": {
                "regime_tf": ["1h", "4h"],
                "trigger_tf": ["5m", "15m"],
                "rsi_len": [14],
                "vp_lookback": [48, 96],
                "vol_len": [20],
                "regime_bear": [50, 45],
                "overbought": [65, 70],
                "vol_spike": [1.3, 1.6],
                "vah_proximity": [0.003, 0.006],
            },
        },
        "value_breakout": {
            "description": "Break above VAH with RSI momentum + volume spike",
            "build": lambda p: {
                "name": "value_breakout",
                "regime_tf": p["regime_tf"],
                "trigger_tf": p["trigger_tf"],
                "indicators": _base_indicators(
                    p["regime_tf"], p["trigger_tf"],
                    p["rsi_len"], p["vp_lookback"], p["vol_len"],
                ),
                "entry_long": {
                    "all": [
                        {"cross_above": ["close_trig", "vp_vah"]},
                        {"gt": ["regime_rsi", p["regime_bull"]]},
                        {"gt": ["trigger_rsi", p["rsi_confirm"]]},
                        {"gt": ["rel_volume", p["vol_spike"]]},
                    ],
                },
                "exit_long": {"cross_below": ["close_trig", "vp_vah"]},
                "stop_long": {"kind": "indicator", "indicator": "vp_vah", "buffer_pct": 0.002},
            },
            "sweep": {
                "regime_tf": ["1h", "4h"],
                "trigger_tf": ["15m"],
                "rsi_len": [14],
                "vp_lookback": [96, 192],
                "vol_len": [20],
                "regime_bull": [52, 55],
                "rsi_confirm": [50, 55],
                "vol_spike": [1.5, 2.0, 2.5],
            },
        },
        "in_value_rsi": {
            "description": "Inside value area + RSI mean-revert from extreme + volume",
            "build": lambda p: {
                "name": "in_value_rsi",
                "regime_tf": p["regime_tf"],
                "trigger_tf": p["trigger_tf"],
                "indicators": _base_indicators(
                    p["regime_tf"], p["trigger_tf"],
                    p["rsi_len"], p["vp_lookback"], p["vol_len"],
                ),
                "entry_long": {
                    "all": [
                        {"between": ["close_trig", "vp_val", "vp_vah"]},
                        {"was_below": ["trigger_rsi", p["oversold"], 3]},
                        {"cross_above": ["trigger_rsi", p["oversold"]]},
                        {"gt": ["rel_volume", p["vol_spike"]]},
                    ],
                },
                "entry_short": {
                    "all": [
                        {"between": ["close_trig", "vp_val", "vp_vah"]},
                        {"was_above": ["trigger_rsi", p["overbought"], 3]},
                        {"cross_below": ["trigger_rsi", p["overbought"]]},
                        {"gt": ["rel_volume", p["vol_spike"]]},
                    ],
                },
                "exit_long": {"cross_above": ["close_trig", "vp_vah"]},
                "exit_short": {"cross_below": ["close_trig", "vp_val"]},
                "stop_long": {"kind": "indicator", "indicator": "vp_val"},
                "stop_short": {"kind": "indicator", "indicator": "vp_vah"},
            },
            "sweep": {
                "regime_tf": ["1h"],
                "trigger_tf": ["5m", "15m"],
                "rsi_len": [14],
                "vp_lookback": [48, 96],
                "vol_len": [20],
                "oversold": [30, 35],
                "overbought": [65, 70],
                "vol_spike": [1.2, 1.5],
            },
        },
    }


@dataclass
class SearchConfig:
    assets: List[str] = field(default_factory=lambda: ["BTC", "ETH", "SOL"])
    venue: str = "hyperliquid"
    days: int = 30
    patterns: Optional[List[str]] = None
    min_trades: int = 5
    objective: str = "profit_factor"
    starting_cash: float = 10_000.0
    risk_pct: float = 0.01
    max_leverage: float = 20.0


class PatternSearcher:
    """Search pre-defined RSI + volume + VP pattern families across assets."""

    def __init__(self, catalog: Optional[ExperimentCatalog] = None):
        self.catalog = catalog or ExperimentCatalog("experiments/searches")
        self.library = _pattern_library()

    def list_patterns(self) -> List[Dict[str, str]]:
        return [
            {"id": k, "description": v["description"]}
            for k, v in self.library.items()
        ]

    def run(self, config: SearchConfig) -> pd.DataFrame:
        clear_vp_cache()
        pattern_ids = config.patterns or list(self.library.keys())
        hits: List[PatternHit] = []

        for pattern_id in pattern_ids:
            if pattern_id not in self.library:
                raise ValueError(f"Unknown pattern '{pattern_id}'")
            family = self.library[pattern_id]
            param_sets = _expand(family["sweep"])

            for asset in config.assets:
                data = load_or_fetch(Asset.from_str(asset), days=config.days)
                if "volume" not in data.df_1m.columns:
                    continue

                for params in param_sets:
                    strategy_raw = family["build"](params)
                    hit = self._trial(
                        pattern_id, family["description"], asset,
                        config, strategy_raw, params, data,
                    )
                    hits.append(hit)

        return self._frame(hits, config)

    def _trial(self, pattern_id, description, asset, config, strategy_raw, params, data):
        spec = parse_strategy_spec(strategy_raw)
        engine = BacktestEngine(
            strategy=RuleStrategy(spec),
            risk=RiskManager(risk_pct=config.risk_pct, max_leverage=config.max_leverage),
            friction=friction_config(config.venue, Asset.from_str(asset)),
            starting_cash=config.starting_cash,
        )
        result = engine.run(data)
        trial = TrialResult(
            experiment=f"search_{pattern_id}",
            trial_id=f"{pattern_id}_{asset}_{hash(json.dumps(params, sort_keys=True)) % 10**8}",
            params={**params, "pattern": pattern_id},
            metrics=result.metrics,
            strategy_name=spec.name,
            asset=asset,
            venue=config.venue,
        )
        self.catalog.record(trial, result)
        return PatternHit(
            pattern_id=pattern_id,
            description=description,
            asset=asset,
            venue=config.venue,
            params=params,
            metrics=result.metrics,
        )

    @staticmethod
    def _frame(hits: List[PatternHit], config: SearchConfig) -> pd.DataFrame:
        rows = []
        for h in hits:
            rows.append({
                "pattern": h.pattern_id,
                "asset": h.asset,
                "venue": h.venue,
                "description": h.description,
                "params": json.dumps(h.params),
                **h.metrics,
            })
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df = df[df["trades"] >= config.min_trades]
        if config.objective in df.columns and not df.empty:
            df = df.sort_values(config.objective, ascending=False)
        return df.reset_index(drop=True)


def _expand(sweep: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = list(sweep.keys())
    combos = [()]
    for key in keys:
        combos = [c + (v,) for c in combos for v in sweep[key]]
    return [dict(zip(keys, c)) for c in combos]