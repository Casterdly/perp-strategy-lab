"""Download 1m OHLCV candles from public Binance spot API (no key required).

Spot prices track perp markets closely enough for strategy research.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from .assets import ASSET_SPECS, Asset
from .data import DataHandler


BINANCE_KLINES = "https://api.binance.com/api/v3/klines"
MAX_LIMIT = 1000


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def fetch_binance_1m(
    asset: Asset,
    *,
    days: int = 90,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    sleep_s: float = 0.2,
) -> pd.DataFrame:
    """Fetch 1m candles for an asset over a date range."""
    symbol = ASSET_SPECS[asset].binance_spot_symbol
    end_dt = end or datetime.now(timezone.utc)
    start_dt = start or (end_dt - timedelta(days=days))

    rows = []
    cursor = _ms(start_dt)
    end_ms = _ms(end_dt)

    while cursor < end_ms:
        resp = requests.get(
            BINANCE_KLINES,
            params={
                "symbol": symbol,
                "interval": "1m",
                "startTime": cursor,
                "endTime": end_ms,
                "limit": MAX_LIMIT,
            },
            timeout=30,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        last_open = batch[-1][0]
        cursor = last_open + 60_000
        if len(batch) < MAX_LIMIT:
            break
        time.sleep(sleep_s)

    if not rows:
        raise ValueError(f"No candles returned for {asset.value} ({symbol})")

    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ])
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.set_index("time")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df = df[["open", "high", "low", "close", "volume"]]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    export = df.reset_index()
    time_col = export.columns[0]
    ts = pd.to_datetime(export[time_col], utc=True)
    unix = ts.map(lambda t: int(t.timestamp())).astype(int)
    export = export.drop(columns=[time_col])
    export.insert(0, "time", unix)
    export.to_csv(out, index=False)
    return out


def load_or_fetch(
    asset: Asset,
    *,
    csv_path: Optional[str | Path] = None,
    days: int = 90,
    refresh: bool = False,
) -> DataHandler:
    """Load cached CSV or download fresh 1m data."""
    default_path = Path("data") / f"{asset.value}_1m.csv"
    path = Path(csv_path) if csv_path else default_path

    if path.exists() and not refresh:
        return DataHandler.from_tradingview_csv(str(path))

    df = fetch_binance_1m(asset, days=days)
    save_csv(df, path)
    return DataHandler(df)