"""Dynamic uncertainty-aware portfolio optimizer and risk decomposition."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .config import DEFAULT_CONFIG, FundConfig
from .model import AssetPrediction


@dataclass
class OptimizationResult:
    """Optimal portfolio weights and quantitative risk decomposition."""

    weights: Dict[str, float]
    expected_portfolio_excess_return: float
    expected_portfolio_vol: float
    portfolio_beta: float
    risk_contributions: Dict[str, float]
    turnover: float


def optimize_portfolio(
    predictions: Dict[str, AssetPrediction],
    trailing_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    prev_weights: Optional[Dict[str, float]] = None,
    regime: str = "neutral_transitional",
    config: FundConfig = DEFAULT_CONFIG,
) -> OptimizationResult:
    """Solve for optimal weights given expected returns, uncertainty, covariance, and turnover."""
    # Filter to tickers with predictions and sufficient trailing return history
    raw_window = trailing_returns.tail(126)
    tickers = [
        t for t in raw_window.columns
        if t in predictions and raw_window[t].dropna().shape[0] >= 63
    ]
    n = len(tickers)
    if n == 0:
        raise ValueError("No overlapping tickers with sufficient history between predictions and trailing_returns.")

    # Estimate annualized covariance via Ledoit-Wolf shrinkage
    ret_window = raw_window[tickers].fillna(0.0)
    if len(ret_window) >= 30:
        lw = LedoitWolf().fit(ret_window.to_numpy())
        cov = lw.covariance_ * 252.0
    else:
        cov = np.eye(n) * 0.04

    # Annualize 21-day expected excess returns & uncertainty
    ann_factor = 252.0 / max(config.forward_horizon_days, 1)
    mu = np.array([predictions[t].expected_excess_return * ann_factor for t in tickers])
    unc = np.array([predictions[t].uncertainty * np.sqrt(ann_factor) for t in tickers])

    # Uncertainty-adjusted expected return
    mu_adj = mu - config.uncertainty_penalty * unc

    # Dynamic risk aversion adjustment by macro regime (no fixed asset-class caps)
    risk_aversion = config.risk_aversion
    if regime == "high_vol_stress":
        risk_aversion *= 1.4
    elif regime == "risk_on_expansion":
        risk_aversion *= 0.85

    w_prev = np.array([prev_weights.get(t, 0.0) if prev_weights else 0.0 for t in tickers])
    if w_prev.sum() == 0:
        w_prev = np.ones(n) / n

    # Bounds: cap single-stock concentration, defensive ETFs, and idle cash (BIL)
    def _upper_bound(ticker: str) -> float:
        if ticker == "BIL":
            return config.max_cash_weight
        if ticker in config.defensive_tickers:
            return config.max_defensive_weight
        return config.max_stock_weight

    bounds = [(0.0, _upper_bound(t)) for t in tickers]

    # Dynamic hedge sleeve & aggressive equity sleeve based on market regime
    equity_idx = [i for i, t in enumerate(tickers) if t in config.equity_tickers]
    hedge_idx = [i for i, t in enumerate(tickers) if t in config.defensive_tickers and t != "BIL"]

    if regime == "high_vol_stress":
        min_hedge = 0.25
        min_eq = 0.55
    elif regime == "risk_on_expansion":
        min_hedge = 0.10
        min_eq = 0.80
    else:
        min_hedge = 0.15
        min_eq = config.min_stock_weight

    def objective(w: np.ndarray) -> float:
        port_ret = float(w @ mu_adj)
        port_var = float(w @ cov @ w)
        turnover_cost = config.turnover_penalty * float(np.sum(np.abs(w - w_prev)))
        # Minimize negative utility
        return -(port_ret - 0.5 * risk_aversion * port_var - turnover_cost)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if hedge_idx:
        constraints.append({"type": "ineq", "fun": lambda w: np.sum(w[hedge_idx]) - min_hedge})
    if equity_idx:
        constraints.append({"type": "ineq", "fun": lambda w: np.sum(w[equity_idx]) - min_eq})

    res = minimize(
        objective,
        x0=w_prev,
        method="SLSQP",
        bounds=bounds,
        constraints=tuple(constraints),
        options={"maxiter": 300, "ftol": 1e-9},
    )

    w_opt = np.clip(res.x if res.success else w_prev, 0.0, 1.0)
    w_opt = np.where(w_opt < config.min_weight_threshold, 0.0, w_opt)
    if w_opt.sum() > 0:
        w_opt = w_opt / w_opt.sum()
    else:
        # Fallback to cash equivalent if all weights pruned
        w_opt = np.array([1.0 if t == "BIL" else 0.0 for t in tickers])
        if w_opt.sum() == 0:
            w_opt = np.ones(n) / n

    # Risk decomposition
    port_vol = float(np.sqrt(max(w_opt @ cov @ w_opt, 1e-10)))
    mrc = (cov @ w_opt) / port_vol
    rc = (w_opt * mrc) / port_vol  # Fractional risk contribution summing to 1.0

    # Portfolio beta to S&P 500
    aligned_bench = benchmark_returns.reindex(ret_window.index).dropna()
    aligned_assets = ret_window.reindex(aligned_bench.index)
    if len(aligned_bench) >= 20 and aligned_bench.var() > 0:
        port_series = aligned_assets.to_numpy() @ w_opt
        port_beta = float(np.cov(port_series, aligned_bench.to_numpy())[0, 1] / aligned_bench.var())
    else:
        port_beta = 1.0

    turnover = 0.5 * float(np.sum(np.abs(w_opt - w_prev))) if prev_weights else 1.0

    return OptimizationResult(
        weights={t: round(float(w_opt[i]), 6) for i, t in enumerate(tickers) if w_opt[i] > 0.0},
        expected_portfolio_excess_return=round(float(w_opt @ mu), 6),
        expected_portfolio_vol=round(port_vol, 6),
        portfolio_beta=round(port_beta, 4),
        risk_contributions={t: round(float(rc[i]), 4) for i, t in enumerate(tickers) if w_opt[i] > 0.0},
        turnover=round(turnover, 4),
    )
