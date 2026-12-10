"""Leak-free cross-sectional, microstructure, and macroeconomic feature engineering."""

from typing import Tuple

import numpy as np
import pandas as pd

from .data import MarketData

FEATURE_COLUMNS = [
    "ret_5d",
    "ret_21d",
    "ret_63d",
    "ret_126d",
    "ret_252d",
    "mom_21d_vol_adj",
    "mom_63d_vol_adj",
    "vol_21d",
    "vol_63d",
    "downside_vol_21d",
    "vol_ratio_21_63",
    "dist_sma50",
    "dist_sma200",
    "rsi_14",
    "beta_63d",
    "corr_bench_63d",
    "dollar_vol_z21",
    "amihud_21d",
    "rank_ret_21d",
    "rank_ret_63d",
    "rank_vol_21d",
    "vix_level",
    "vix_z63",
    "yield_curve_10y_3m",
    "credit_spread_21d",
    "bench_vol_21d",
    "bench_dist_sma200",
]


def _compute_rsi(prices: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    delta = prices.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def build_feature_panel(
    market_data: MarketData,
    forward_horizon: int = 21,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Build (date, ticker) feature panel and forward excess-return targets.

    Returns:
        features_df: MultiIndex (date, ticker) DataFrame of strictly lagged features.
        target_series: MultiIndex (date, ticker) Series of forward `forward_horizon`-day
            excess return over the S&P 500 Total Return benchmark (NaN for the most
            recent `forward_horizon` dates where future returns are not yet observed).
    """
    prices = market_data.prices
    volumes = market_data.volumes
    bench = market_data.benchmark
    macro = market_data.macro

    daily_ret = prices.pct_change()
    bench_ret = bench.pct_change()

    # Asset-level technical, risk, and microstructure features
    ret_5d = prices.pct_change(5)
    ret_21d = prices.pct_change(21)
    ret_63d = prices.pct_change(63)
    ret_126d = prices.pct_change(126)
    ret_252d = prices.pct_change(252)

    ann = np.sqrt(252.0)
    vol_21d = daily_ret.rolling(21).std() * ann
    vol_63d = daily_ret.rolling(63).std() * ann
    downside_vol_21d = daily_ret.clip(upper=0.0).rolling(21).std() * ann
    vol_ratio_21_63 = vol_21d / vol_63d.replace(0.0, np.nan)

    mom_21d_vol_adj = ret_21d / vol_21d.replace(0.0, np.nan)
    mom_63d_vol_adj = ret_63d / vol_63d.replace(0.0, np.nan)

    sma50 = prices.rolling(50).mean()
    sma200 = prices.rolling(200).mean()
    dist_sma50 = (prices / sma50) - 1.0
    dist_sma200 = (prices / sma200) - 1.0
    rsi_14 = _compute_rsi(prices, 14) / 100.0

    # Rolling beta & correlation to S&P 500
    bench_var_63 = bench_ret.rolling(63).var().replace(0.0, np.nan)
    cov_63 = daily_ret.rolling(63).cov(bench_ret)
    beta_63d = cov_63.div(bench_var_63, axis=0)
    corr_bench_63d = daily_ret.rolling(63).corr(bench_ret)

    # Microstructure / liquidity proxies
    dollar_vol = (prices * volumes).replace(0.0, np.nan)
    dv_mean = dollar_vol.rolling(21).mean()
    dv_std = dollar_vol.rolling(21).std().replace(0.0, np.nan)
    dollar_vol_z21 = ((dollar_vol - dv_mean) / dv_std).fillna(0.0)
    amihud_21d = ((daily_ret.abs() / (dollar_vol / 1e6)).rolling(21).mean()).fillna(0.0)

    # Cross-sectional ranks per date
    rank_ret_21d = ret_21d.rank(axis=1, pct=True)
    rank_ret_63d = ret_63d.rank(axis=1, pct=True)
    rank_vol_21d = vol_21d.rank(axis=1, pct=True)

    # Macro regime features (indexed by date)
    vix = macro["^VIX"] if "^VIX" in macro.columns else pd.Series(20.0, index=prices.index)
    vix_z63 = ((vix - vix.rolling(63).mean()) / vix.rolling(63).std().replace(0.0, np.nan)).fillna(0.0)
    tnx = macro["^TNX"] if "^TNX" in macro.columns else pd.Series(4.0, index=prices.index)
    irx = macro["^IRX"] if "^IRX" in macro.columns else pd.Series(3.5, index=prices.index)
    yield_curve = tnx - irx

    if "HYG" in macro.columns and "LQD" in macro.columns:
        credit_spread_21d = macro["HYG"].pct_change(21) - macro["LQD"].pct_change(21)
    else:
        credit_spread_21d = pd.Series(0.0, index=prices.index)

    bench_vol_21d = bench_ret.rolling(21).std() * ann
    bench_dist_sma200 = (bench / bench.rolling(200).mean()) - 1.0

    # Assemble panel
    asset_frames = {
        "ret_5d": ret_5d,
        "ret_21d": ret_21d,
        "ret_63d": ret_63d,
        "ret_126d": ret_126d,
        "ret_252d": ret_252d,
        "mom_21d_vol_adj": mom_21d_vol_adj,
        "mom_63d_vol_adj": mom_63d_vol_adj,
        "vol_21d": vol_21d,
        "vol_63d": vol_63d,
        "downside_vol_21d": downside_vol_21d,
        "vol_ratio_21_63": vol_ratio_21_63,
        "dist_sma50": dist_sma50,
        "dist_sma200": dist_sma200,
        "rsi_14": rsi_14,
        "beta_63d": beta_63d,
        "corr_bench_63d": corr_bench_63d,
        "dollar_vol_z21": dollar_vol_z21,
        "amihud_21d": amihud_21d,
        "rank_ret_21d": rank_ret_21d,
        "rank_ret_63d": rank_ret_63d,
        "rank_vol_21d": rank_vol_21d,
    }

    stacked = {name: df.stack(future_stack=True) for name, df in asset_frames.items()}
    panel = pd.DataFrame(stacked)
    panel.index.names = ["date", "ticker"]

    # Broadcast date-level macro features onto (date, ticker)
    macro_df = pd.DataFrame(
        {
            "vix_level": vix,
            "vix_z63": vix_z63,
            "yield_curve_10y_3m": yield_curve,
            "credit_spread_21d": credit_spread_21d,
            "bench_vol_21d": bench_vol_21d,
            "bench_dist_sma200": bench_dist_sma200,
        },
        index=prices.index,
    )
    dates_idx = panel.index.get_level_values("date")
    for col in macro_df.columns:
        panel[col] = macro_df[col].reindex(dates_idx).to_numpy()

    panel = panel[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    # Drop rows where the asset was not yet listed (ret_21d is NaN)
    listed_mask = panel["ret_21d"].notna()
    panel = panel.loc[listed_mask]

    # Forward target: H-day asset return minus H-day benchmark return
    fwd_asset_ret = prices.shift(-forward_horizon) / prices - 1.0
    fwd_bench_ret = bench.shift(-forward_horizon) / bench - 1.0
    fwd_excess = fwd_asset_ret.sub(fwd_bench_ret, axis=0)
    target = fwd_excess.stack(future_stack=True)
    target.index.names = ["date", "ticker"]
    target.name = "target_excess_ret"
    target = target.reindex(panel.index)

    return panel, target
