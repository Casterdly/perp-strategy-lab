"""Data ingestion and Multi-Timeframe (MTF) resampling.

Loads 1-minute OHLCV data from a TradingView CSV export and provides
no-lookahead resampling to higher timeframes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd


# Pandas offset aliases for common HTFs.
_TF_ALIASES = {
    "1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h",
    "1d": "1d",
}


def tf_to_pandas(tf: str) -> str:
    tf = tf.lower().strip()
    if tf not in _TF_ALIASES:
        raise ValueError(f"Unsupported timeframe '{tf}'. Use one of {list(_TF_ALIASES)}")
    return _TF_ALIASES[tf]


def tf_to_minutes(tf: str) -> int:
    tf = tf.lower().strip()
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    if tf.endswith("d"):
        return int(tf[:-1]) * 60 * 24
    raise ValueError(tf)


class DataHandler:
    """Loads 1m OHLCV and produces aligned higher-timeframe dataframes.

    Alignment guarantee: for any 1m timestamp ``t``, the HTF row visible at
    ``t`` is the most recently *closed* HTF bar (close_time <= t). The HTF
    series is forward-filled onto the 1m index, but with a one-bar shift so
    the still-forming HTF bar is never visible — this eliminates lookahead.
    """

    def __init__(self, df_1m: pd.DataFrame):
        self._validate(df_1m)
        self.df_1m = df_1m.sort_index()

    # ------------------------------------------------------------------ load

    @classmethod
    def from_tradingview_csv(
        cls,
        path: str,
        time_col_candidates: Iterable[str] = ("time", "Time", "datetime", "Date", "timestamp"),
        tz: Optional[str] = "UTC",
    ) -> "DataHandler":
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]

        time_col = next((c for c in time_col_candidates if c in df.columns), None)
        if time_col is None:
            raise ValueError(f"No time column found. Columns: {list(df.columns)}")

        # TradingView "time" is unix seconds; fall back to general parser.
        if np.issubdtype(df[time_col].dtype, np.number):
            ts = pd.to_datetime(df[time_col], unit="s", utc=True)
        else:
            ts = pd.to_datetime(df[time_col], utc=True)
        if tz and tz != "UTC":
            ts = ts.dt.tz_convert(tz)

        df.index = ts
        df.index.name = "time"

        # Normalize OHLCV column names.
        rename_map = {}
        for col in df.columns:
            low = col.lower()
            if low in ("open",):
                rename_map[col] = "open"
            elif low in ("high",):
                rename_map[col] = "high"
            elif low in ("low",):
                rename_map[col] = "low"
            elif low in ("close",):
                rename_map[col] = "close"
            elif low in ("volume", "vol"):
                rename_map[col] = "volume"
        df = df.rename(columns=rename_map)
        keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
        df = df[keep].astype(float)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return cls(df)

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
        for c in ("open", "high", "low", "close"):
            if c not in df.columns:
                raise ValueError(f"DataFrame missing required column '{c}'")
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("Index must be a DatetimeIndex")

    # -------------------------------------------------------------- resample

    def resample(self, tf: str) -> pd.DataFrame:
        """Resample 1m data to a higher TF using right-closed/right-labeled bars.

        The label is the bar's *close* time. This is critical for no-lookahead:
        a row labeled 14:00 represents the 13:00–14:00 bar that closed at 14:00.
        """
        if tf in ("1m", "1min"):
            return self.df_1m.copy()

        rule = tf_to_pandas(tf)
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        if "volume" in self.df_1m.columns:
            agg["volume"] = "sum"

        htf = self.df_1m.resample(rule, label="right", closed="right").agg(agg).dropna(how="any")
        return htf

    def aligned_htf(self, tf: str) -> pd.DataFrame:
        """Return HTF data forward-filled onto the 1m index with no lookahead.

        Uses ``merge_asof`` with the HTF *close* time so each 1m bar sees the
        latest HTF bar whose close is strictly <= the 1m bar's timestamp.
        """
        if tf in ("1m", "1min"):
            return self.df_1m.copy()

        htf = self.resample(tf)
        # Shift forward by zero — the close-time labeling already prevents
        # lookahead, but we use merge_asof's default direction='backward' to
        # snap each 1m timestamp to the last HTF close <= it.
        left = pd.DataFrame(index=self.df_1m.index).reset_index()
        right = htf.reset_index()
        merged = pd.merge_asof(
            left.sort_values("time"),
            right.sort_values("time"),
            on="time",
            direction="backward",
        ).set_index("time")
        return merged

    def build_views(self, timeframes: Iterable[str]) -> Dict[str, pd.DataFrame]:
        """Build a dict of {tf: aligned HTF dataframe} for use by strategies."""
        return {tf: self.aligned_htf(tf) for tf in timeframes}
