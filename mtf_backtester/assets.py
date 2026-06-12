"""Supported perpetual assets and venue symbol mappings."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict


class Asset(str, Enum):
    BTC = "BTC"
    ETH = "ETH"
    SOL = "SOL"
    XRP = "XRP"

    @classmethod
    def from_str(cls, value: str) -> "Asset":
        key = value.upper().strip()
        try:
            return cls(key)
        except ValueError as exc:
            supported = ", ".join(a.value for a in cls)
            raise ValueError(f"Unknown asset '{value}'. Supported: {supported}") from exc


@dataclass(frozen=True)
class AssetSpec:
    """Per-asset metadata used for friction and data fetching."""
    asset: Asset
    binance_spot_symbol: str
    typical_daily_volume_usd: float
    default_slippage_bps: float


ASSET_SPECS: Dict[Asset, AssetSpec] = {
    Asset.BTC: AssetSpec(Asset.BTC, "BTCUSDT", 30e9, 1.5),
    Asset.ETH: AssetSpec(Asset.ETH, "ETHUSDT", 15e9, 2.0),
    Asset.SOL: AssetSpec(Asset.SOL, "SOLUSDT", 3e9, 3.0),
    Asset.XRP: AssetSpec(Asset.XRP, "XRPUSDT", 2e9, 4.0),
}


VENUE_MARKET_NAMES: Dict[str, Dict[Asset, str]] = {
    "hyperliquid": {
        Asset.BTC: "BTC",
        Asset.ETH: "ETH",
        Asset.SOL: "SOL",
        Asset.XRP: "XRP",
    },
    "drift": {
        Asset.BTC: "BTC-PERP",
        Asset.ETH: "ETH-PERP",
        Asset.SOL: "SOL-PERP",
        Asset.XRP: "XRP-PERP",
    },
    "jupiter": {
        Asset.BTC: "BTC",
        Asset.ETH: "ETH",
        Asset.SOL: "SOL",
        Asset.XRP: "XRP",
    },
}