"""Strict walk-forward out-of-sample backtester with transaction costs."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, FundConfig
from .data import MarketData
from .features import build_feature_panel
from .metrics import compute_performance_metrics
from .model import NNCAlphaModel, detect_market_regime
from .optimizer import optimize_portfolio


@dataclass
class BacktestResult:
    """Out-of-sample walk-forward backtest results."""

    fund_nav: pd.Series
    bench_nav: pd.Series
    metrics: Dict[str, object]
    rebalance_log: List[Dict[str, object]]
    final_model: NNCAlphaModel


def run_walk_forward_backtest(
    market_data: MarketData,
    config: FundConfig = DEFAULT_CONFIG,
    start_oos_date: Optional[str] = None,
) -> BacktestResult:
    """Run expanding-window walk-forward backtest with strict embargo against lookahead."""
    panel, target = build_feature_panel(market_data, forward_horizon=config.forward_horizon_days)
    prices = market_data.prices
    daily_returns = prices.pct_change().fillna(0.0)
    bench_prices = market_data.benchmark
    bench_daily_ret = bench_prices.pct_change().fillna(0.0)

    all_dates = prices.index
    if start_oos_date is not None:
        start_idx = int(all_dates.searchsorted(pd.Timestamp(start_oos_date)))
    else:
        start_idx = max(252 * 3, 252 + config.forward_horizon_days + 50)

    if start_idx >= len(all_dates) - 5:
        raise ValueError("Insufficient history for walk-forward out-of-sample backtest.")

    nav = config.initial_capital
    bench_nav_val = config.initial_capital
    fund_nav_history: Dict[pd.Timestamp, float] = {all_dates[start_idx]: nav}
    bench_nav_history: Dict[pd.Timestamp, float] = {all_dates[start_idx]: bench_nav_val}

    current_weights: Dict[str, float] = {}
    model: Optional[NNCAlphaModel] = None
    last_train_idx = -9999
    rebalance_log: List[Dict[str, object]] = []

    panel_dates = panel.index.get_level_values("date")

    for i in range(start_idx, len(all_dates)):
        date = all_dates[i]

        # Apply daily return from i-1 -> i if not the very first OOS day
        if i > start_idx and current_weights:
            day_ret = sum(
                w * float(daily_returns.loc[date, t])
                for t, w in current_weights.items()
                if t in daily_returns.columns
            )
            nav *= 1.0 + day_ret
            bench_nav_val *= 1.0 + float(bench_daily_ret.loc[date])
            fund_nav_history[date] = nav
            bench_nav_history[date] = bench_nav_val

        # Check if we should retrain (strict embargo: only targets observed by `date`)
        if model is None or (i - last_train_idx) >= config.retrain_interval_days:
            embargo_cutoff_idx = max(0, i - config.forward_horizon_days)
            embargo_date = all_dates[embargo_cutoff_idx]
            train_mask = panel_dates <= embargo_date
            if int(train_mask.sum()) >= config.min_train_rows:
                model = NNCAlphaModel(random_state=42)
                model.fit(panel.loc[train_mask], target.loc[train_mask])
                last_train_idx = i

        # Check if we should rebalance
        if model is not None and (i == start_idx or (i - start_idx) % config.rebalance_frequency_days == 0):
            X_date = panel.xs(date, level="date")
            preds = model.predict_cross_section(X_date)
            regime_info = detect_market_regime(X_date)
            trailing_ret = daily_returns.iloc[max(0, i - 126) : i + 1]
            trailing_bench = bench_daily_ret.iloc[max(0, i - 126) : i + 1]

            opt = optimize_portfolio(
                predictions=preds,
                trailing_returns=trailing_ret,
                benchmark_returns=trailing_bench,
                prev_weights=current_weights,
                regime=str(regime_info["regime"]),
                config=config,
            )

            # Deduct transaction costs on traded notional
            all_t = set(current_weights) | set(opt.weights)
            gross_turnover = sum(abs(opt.weights.get(t, 0.0) - current_weights.get(t, 0.0)) for t in all_t)
            tx_cost = nav * gross_turnover * (config.transaction_cost_bps / 10_000.0)
            nav -= tx_cost
            fund_nav_history[date] = nav
            current_weights = dict(opt.weights)

            rebalance_log.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "nav": round(nav, 2),
                    "regime": regime_info["regime"],
                    "turnover": opt.turnover,
                    "tx_cost": round(tx_cost, 2),
                    "weights": opt.weights,
                    "expected_excess_return": opt.expected_portfolio_excess_return,
                    "expected_vol": opt.expected_portfolio_vol,
                    "beta": opt.portfolio_beta,
                }
            )

    fund_series = pd.Series(fund_nav_history).sort_index()
    bench_series = pd.Series(bench_nav_history).sort_index()
    metrics = compute_performance_metrics(fund_series, bench_series)

    assert model is not None
    return BacktestResult(
        fund_nav=fund_series,
        bench_nav=bench_series,
        metrics=metrics,
        rebalance_log=rebalance_log,
        final_model=model,
    )
