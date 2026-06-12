"""Strategy registry — plug in new strategies like TradingView indicators."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type

from .strategy import BaseStrategy


@dataclass
class StrategyMeta:
    name: str
    cls: Type[BaseStrategy]
    description: str
    default_params: Dict[str, Any] = field(default_factory=dict)
    param_grid: Dict[str, List[Any]] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)


_REGISTRY: Dict[str, StrategyMeta] = {}


def register_strategy(
    name: str,
    *,
    description: str = "",
    default_params: Optional[Dict[str, Any]] = None,
    param_grid: Optional[Dict[str, List[Any]]] = None,
    tags: Optional[List[str]] = None,
) -> Callable[[Type[BaseStrategy]], Type[BaseStrategy]]:
    """Decorator to register a strategy for discovery and batch runs."""

    def decorator(cls: Type[BaseStrategy]) -> Type[BaseStrategy]:
        key = name.lower().strip()
        if key in _REGISTRY:
            raise ValueError(f"Strategy '{name}' is already registered")
        _REGISTRY[key] = StrategyMeta(
            name=key,
            cls=cls,
            description=description or cls.__doc__ or "",
            default_params=default_params or {},
            param_grid=param_grid or {},
            tags=tags or [],
        )
        cls.name = name
        return cls

    return decorator


def get_strategy(name: str) -> StrategyMeta:
    key = name.lower().strip()
    if key not in _REGISTRY:
        supported = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown strategy '{name}'. Registered: {supported}")
    return _REGISTRY[key]


def build_strategy(name: str, params: Optional[Dict[str, Any]] = None) -> BaseStrategy:
    meta = get_strategy(name)
    merged = {**meta.default_params, **(params or {})}
    return meta.cls(**merged)


def list_strategies() -> List[StrategyMeta]:
    return sorted(_REGISTRY.values(), key=lambda m: m.name)


def ensure_strategies_loaded() -> None:
    """Import strategy modules so @register_strategy hooks run."""
    from . import strategies as _strategies  # noqa: F401