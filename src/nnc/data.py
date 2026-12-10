"""Market and macroeconomic data loading with total-return alignment."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

from .config import DEFAULT_CONFIG, FundConfig


@dataclass
class MarketData:
    """Aligned daily market & macro dataset (dividend-adjusted total returns)."""

    prices: pd.DataFrame      # Tradeable asset adjusted close prices
    volumes: pd.DataFrame     # Tradeable asset daily share volumes
    benchmark: pd.Series      # S&P 500 Total Return series
    macro: pd.DataFrame       # Macro indicator series (^VIX, ^TNX, ^IRX, HYG, LQD)


def _extract_field(raw: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    """Extract a single OHLCV field from yfinance multi-index or single-index output."""
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if field in raw.columns.get_level_values(0):
            df = raw[field].copy()
        elif field in raw.columns.get_level_values(1):
            df = raw.xs(field, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
    else:
        if field in raw.columns:
            col_name = tickers[0] if len(tickers) == 1 else field
            df = raw[[field]].rename(columns={field: col_name})
        else:
            return pd.DataFrame()
    return df.sort_index()


def load_market_data(
    config: FundConfig = DEFAULT_CONFIG,
    start_date: str = "2013-01-01",
    end_date: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    refresh: bool = False,
) -> MarketData:
    """Download and align dividend-adjusted prices, volumes, benchmark, and macro series."""
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        prices_path = cache_dir / "prices.parquet"
        volumes_path = cache_dir / "volumes.parquet"
        bench_path = cache_dir / "benchmark.parquet"
        macro_path = cache_dir / "macro.parquet"
        if (
            not refresh
            and prices_path.exists()
            and volumes_path.exists()
            and bench_path.exists()
            and macro_path.exists()
        ):
            return MarketData(
                prices=pd.read_parquet(prices_path),
                volumes=pd.read_parquet(volumes_path),
                benchmark=pd.read_parquet(bench_path)["benchmark"],
                macro=pd.read_parquet(macro_path),
            )

    tradeable = config.tradeable_tickers
    all_tickers = list(
        dict.fromkeys(
            tradeable
            + [config.benchmark_ticker, config.benchmark_fallback]
            + config.macro_tickers
        )
    )

    raw = yf.download(
        tickers=all_tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    closes = _extract_field(raw, "Close", all_tickers)
    volumes = _extract_field(raw, "Volume", all_tickers)

    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    volumes.index = pd.to_datetime(volumes.index).tz_localize(None)

    # Select benchmark: prefer ^SP500TR, fallback to dividend-adjusted SPY
    if config.benchmark_ticker in closes.columns and closes[config.benchmark_ticker].dropna().shape[0] > 252:
        benchmark = closes[config.benchmark_ticker].copy()
    else:
        benchmark = closes[config.benchmark_fallback].copy()

    # Align tradeable assets on common valid trading days
    available_tradeable = [t for t in tradeable if t in closes.columns]
    prices = closes[available_tradeable].ffill(limit=3)
    vols = volumes[[t for t in available_tradeable if t in volumes.columns]].ffill(limit=3)

    # Macro indicators
    available_macro = [t for t in config.macro_tickers if t in closes.columns]
    macro = closes[available_macro].ffill(limit=5)

    # Align all frames to dates where benchmark & at least one asset are valid
    # (keep staggered IPO dates intact as NaN prior to listing)
    valid_idx = prices.dropna(how="all").index.intersection(benchmark.dropna().index)
    prices = prices.loc[valid_idx]
    # Drop tickers that failed to download completely
    valid_cols = [c for c in prices.columns if prices[c].dropna().shape[0] > 63]
    prices = prices[valid_cols]
    vols = vols.reindex(index=valid_idx, columns=valid_cols).fillna(0.0)
    benchmark = benchmark.loc[valid_idx]
    benchmark.name = "benchmark"
    macro = macro.reindex(valid_idx).ffill().bfill()

    if cache_dir is not None:
        prices.to_parquet(cache_dir / "prices.parquet")
        vols.to_parquet(cache_dir / "volumes.parquet")
        benchmark.to_frame("benchmark").to_parquet(cache_dir / "benchmark.parquet")
        macro.to_parquet(cache_dir / "macro.parquet")

    return MarketData(prices=prices, volumes=vols, benchmark=benchmark, macro=macro)
