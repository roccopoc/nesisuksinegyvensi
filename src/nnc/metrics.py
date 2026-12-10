"""Benchmark-relative performance and risk metrics (Section 4 of NNC Mandate)."""

from typing import Dict, Optional

import numpy as np
import pandas as pd


def _max_drawdown(nav: pd.Series) -> float:
    if nav.empty:
        return 0.0
    running_max = nav.cummax()
    dd = nav / running_max - 1.0
    return float(dd.min())


def _rolling_excess(fund_nav: pd.Series, bench_nav: pd.Series, window: int) -> Optional[float]:
    if len(fund_nav) <= window:
        return None
    f_ret = float(fund_nav.iloc[-1] / fund_nav.iloc[-1 - window] - 1.0)
    b_ret = float(bench_nav.iloc[-1] / bench_nav.iloc[-1 - window] - 1.0)
    return f_ret - b_ret


def compute_performance_metrics(
    fund_nav: pd.Series,
    bench_nav: pd.Series,
    risk_free_rate_annual: float = 0.0,
) -> Dict[str, Optional[float]]:
    """Compute all required absolute and S&P 500 benchmark-relative metrics."""
    idx = fund_nav.index.intersection(bench_nav.index)
    fund = fund_nav.loc[idx].astype(float)
    bench = bench_nav.loc[idx].astype(float)

    if len(fund) < 2:
        return {
            "total_fund_return": 0.0,
            "sp500_total_return": 0.0,
            "excess_return": 0.0,
            "rolling_30d_excess_return": None,
            "rolling_90d_excess_return": None,
            "rolling_12m_excess_return": None,
            "annualized_alpha": 0.0,
            "beta": 1.0,
            "tracking_error": 0.0,
            "information_ratio": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown": 0.0,
            "sp500_max_drawdown": 0.0,
            "cagr_fund": 0.0,
            "cagr_sp500": 0.0,
        }

    f_ret = fund.pct_change().dropna()
    b_ret = bench.pct_change().dropna()
    rf_daily = risk_free_rate_annual / 252.0

    total_fund_ret = float(fund.iloc[-1] / fund.iloc[0] - 1.0)
    total_bench_ret = float(bench.iloc[-1] / bench.iloc[0] - 1.0)
    excess_ret = total_fund_ret - total_bench_ret

    n_days = len(f_ret)
    years = max(n_days / 252.0, 1.0 / 252.0)
    cagr_fund = float((fund.iloc[-1] / fund.iloc[0]) ** (1.0 / years) - 1.0)
    cagr_bench = float((bench.iloc[-1] / bench.iloc[0]) ** (1.0 / years) - 1.0)

    # Beta & Annualized Alpha (CAPM)
    b_var = float(b_ret.var())
    if b_var > 1e-12:
        beta = float(np.cov(f_ret, b_ret)[0, 1] / b_var)
    else:
        beta = 1.0
    daily_alpha = float((f_ret - rf_daily).mean() - beta * (b_ret - rf_daily).mean())
    ann_alpha = daily_alpha * 252.0

    # Tracking Error & Information Ratio
    active_ret = f_ret - b_ret
    tracking_error = float(active_ret.std() * np.sqrt(252.0))
    info_ratio = float((active_ret.mean() * 252.0) / tracking_error) if tracking_error > 1e-10 else 0.0

    # Sharpe & Sortino
    f_std = float(f_ret.std() * np.sqrt(252.0))
    sharpe = float(((f_ret - rf_daily).mean() * 252.0) / f_std) if f_std > 1e-10 else 0.0

    downside = (f_ret - rf_daily).clip(upper=0.0)
    downside_std = float(np.sqrt((downside ** 2).mean()) * np.sqrt(252.0))
    sortino = float(((f_ret - rf_daily).mean() * 252.0) / downside_std) if downside_std > 1e-10 else 0.0

    return {
        "total_fund_return": round(total_fund_ret, 6),
        "sp500_total_return": round(total_bench_ret, 6),
        "excess_return": round(excess_ret, 6),
        "rolling_30d_excess_return": (
            round(r30, 6) if (r30 := _rolling_excess(fund, bench, 21)) is not None else None
        ),
        "rolling_90d_excess_return": (
            round(r90, 6) if (r90 := _rolling_excess(fund, bench, 63)) is not None else None
        ),
        "rolling_12m_excess_return": (
            round(r12, 6) if (r12 := _rolling_excess(fund, bench, 252)) is not None else None
        ),
        "annualized_alpha": round(ann_alpha, 6),
        "beta": round(beta, 4),
        "tracking_error": round(tracking_error, 6),
        "information_ratio": round(info_ratio, 4),
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "max_drawdown": round(_max_drawdown(fund), 6),
        "sp500_max_drawdown": round(_max_drawdown(bench), 6),
        "cagr_fund": round(cagr_fund, 6),
        "cagr_sp500": round(cagr_bench, 6),
    }
