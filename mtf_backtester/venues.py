"""No-KYC perp venue friction presets (paper trading / backtest)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from .assets import ASSET_SPECS, Asset
from .simulator import FrictionConfig


@dataclass(frozen=True)
class VenueSpec:
    name: str
    label: str
    kyc_required: bool
    chain: str
    taker_fee: float
    maker_fee: float
    base_slippage_bps: float
    funding_rate_hourly: float
    maintenance_margin_ratio: float
    notes: str = ""

    def friction_for(self, asset: Asset, slippage_bps: Optional[float] = None) -> FrictionConfig:
        spec = ASSET_SPECS[asset]
        slip = slippage_bps if slippage_bps is not None else max(
            self.base_slippage_bps, spec.default_slippage_bps,
        )
        return FrictionConfig(
            taker_fee=self.taker_fee,
            maker_fee=self.maker_fee,
            max_slippage_bps=slip,
            funding_rate_hourly=self.funding_rate_hourly,
            maintenance_margin_ratio=self.maintenance_margin_ratio,
        )


# Approximate retail-tier fees; tune per asset when live data is available.
VENUES: Dict[str, VenueSpec] = {
    "hyperliquid": VenueSpec(
        name="hyperliquid",
        label="Hyperliquid",
        kyc_required=False,
        chain="Hyperliquid L1",
        taker_fee=0.00045,
        maker_fee=0.00015,
        base_slippage_bps=2.0,
        funding_rate_hourly=0.00001125 / 8.0,
        maintenance_margin_ratio=0.005,
        notes="Strong API; Phantom UI integration. Good BTC/ETH liquidity.",
    ),
    "drift": VenueSpec(
        name="drift",
        label="Drift Protocol",
        kyc_required=False,
        chain="Solana",
        taker_fee=0.0010,
        maker_fee=-0.00025,
        base_slippage_bps=3.0,
        funding_rate_hourly=0.000012 / 8.0,
        maintenance_margin_ratio=0.006,
        notes="Native Solana; driftpy SDK; delegated bot wallets.",
    ),
    "jupiter": VenueSpec(
        name="jupiter",
        label="Jupiter Perps",
        kyc_required=False,
        chain="Solana",
        taker_fee=0.0006,
        maker_fee=0.0002,
        base_slippage_bps=3.5,
        funding_rate_hourly=0.000010 / 8.0,
        maintenance_margin_ratio=0.006,
        notes="Solana-native; pool-based perps.",
    ),
}


def list_venues() -> Dict[str, VenueSpec]:
    return dict(VENUES)


def get_venue(name: str) -> VenueSpec:
    key = name.lower().strip()
    if key not in VENUES:
        supported = ", ".join(VENUES)
        raise ValueError(f"Unknown venue '{name}'. Supported: {supported}")
    return VENUES[key]


def friction_config(venue: str, asset: Asset, **overrides) -> FrictionConfig:
    spec = get_venue(venue)
    cfg = spec.friction_for(asset, overrides.pop("slippage_bps", None))
    if overrides:
        return FrictionConfig(
            taker_fee=overrides.get("taker_fee", cfg.taker_fee),
            maker_fee=overrides.get("maker_fee", cfg.maker_fee),
            max_slippage_bps=overrides.get("max_slippage_bps", cfg.max_slippage_bps),
            funding_rate_hourly=overrides.get("funding_rate_hourly", cfg.funding_rate_hourly),
            maintenance_margin_ratio=overrides.get(
                "maintenance_margin_ratio", cfg.maintenance_margin_ratio,
            ),
        )
    return cfg