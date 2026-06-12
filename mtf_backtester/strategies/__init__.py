"""Built-in strategy plugins. Import this package to populate the registry."""
from . import ema_cross, macd_mtf, rsi_mtf  # noqa: F401

__all__ = ["rsi_mtf", "ema_cross", "macd_mtf"]