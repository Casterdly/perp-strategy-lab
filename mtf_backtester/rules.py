"""Pure rule evaluation — no discretion, no side effects."""
from __future__ import annotations

from typing import Any, Dict, List, Union

import pandas as pd

RuleValue = Union[str, int, float]
RuleNode = Union[Dict[str, Any], List[Any], RuleValue]


class RuleEngine:
    """Evaluate declarative rule trees against precomputed indicator series."""

    def __init__(self, series: Dict[str, pd.Series]):
        self.series = series
        self._cache: Dict[str, pd.Series] = {}

    def evaluate(self, rule: RuleNode) -> pd.Series:
        key = repr(rule)
        if key in self._cache:
            return self._cache[key]

        if isinstance(rule, dict):
            if len(rule) != 1:
                raise ValueError(f"Rule dict must have exactly one key: {rule}")
            op, args = next(iter(rule.items()))
            result = self._eval_op(op, args)
        elif isinstance(rule, list):
            result = self._eval_all(rule)
        elif isinstance(rule, (str, int, float)):
            result = self._value(rule)
        else:
            raise ValueError(f"Invalid rule node: {rule}")

        self._cache[key] = result
        return result

    def at(self, rule: RuleNode, i: int) -> bool:
        val = self.evaluate(rule).iloc[i]
        return bool(val) if not pd.isna(val) else False

    def _eval_op(self, op: str, args: Any) -> pd.Series:
        if op == "all":
            return self._eval_all(args)
        if op == "any":
            return self._eval_any(args)
        if op == "not":
            return ~self.evaluate(args)
        if op in ("gt", "lt", "gte", "lte", "eq"):
            left, right = args
            return self._compare(op, left, right)
        if op in ("cross_above", "cross_below"):
            return self._cross(op, args[0], args[1])
        if op == "was_below":
            ind, threshold, bars = args[0], args[1], int(args[2])
            s = self._series(ind)
            thresh = self._scalar(threshold)
            return s.rolling(bars).min() <= thresh
        if op == "was_above":
            ind, threshold, bars = args[0], args[1], int(args[2])
            s = self._series(ind)
            thresh = self._scalar(threshold)
            return s.rolling(bars).max() >= thresh
        if op == "near":
            price, ref, pct = args[0], args[1], float(args[2])
            a = self._series(price)
            b = self._series(ref) if isinstance(ref, str) else self._scalar(ref)
            return (a - b).abs() <= (a.abs() * pct)
        if op == "between":
            val, lo, hi = args[0], args[1], args[2]
            v = self._series(val)
            lo_s = self._series(lo) if isinstance(lo, str) else self._scalar(lo)
            hi_s = self._series(hi) if isinstance(hi, str) else self._scalar(hi)
            return (v >= lo_s) & (v <= hi_s)
        raise ValueError(f"Unknown rule operator '{op}'")

    def _eval_all(self, rules: List[RuleNode]) -> pd.Series:
        if not rules:
            raise ValueError("Empty 'all' rule")
        result = self.evaluate(rules[0])
        for rule in rules[1:]:
            result = result & self.evaluate(rule)
        return result

    def _eval_any(self, rules: List[RuleNode]) -> pd.Series:
        if not rules:
            raise ValueError("Empty 'any' rule")
        result = self.evaluate(rules[0])
        for rule in rules[1:]:
            result = result | self.evaluate(rule)
        return result

    def _compare(self, op: str, left: RuleValue, right: RuleValue) -> pd.Series:
        a = self._series(left)
        b = self._series(right) if isinstance(right, str) and right in self.series else self._scalar(right)
        if op == "gt":
            return a > b
        if op == "lt":
            return a < b
        if op == "gte":
            return a >= b
        if op == "lte":
            return a <= b
        return a == b

    def _cross(self, op: str, left: str, right: RuleValue) -> pd.Series:
        a = self._series(left)
        b = self._series(right) if isinstance(right, str) else self._scalar(right)
        prev_a = a.shift(1)
        prev_b = b.shift(1) if isinstance(b, pd.Series) else b
        if op == "cross_above":
            return (prev_a <= prev_b) & (a > b)
        return (prev_a >= prev_b) & (a < b)

    def _series(self, ref: RuleValue) -> pd.Series:
        if isinstance(ref, str):
            if ref not in self.series:
                raise KeyError(f"Unknown indicator '{ref}'")
            return self.series[ref]
        raise ValueError(f"Expected indicator id string, got {ref}")

    @staticmethod
    def _scalar(value: RuleValue) -> float:
        return float(value)