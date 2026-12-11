"""Stateful $100,000 paper-trading ledger and JSON feed publisher for pocius.fun."""

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .config import DEFAULT_CONFIG, FundConfig
from .data import MarketData
from .features import build_feature_panel
from .metrics import compute_performance_metrics
from .model import AssetPrediction, NNCAlphaModel, detect_market_regime
from .optimizer import OptimizationResult, optimize_portfolio


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_rationale(
    opt: OptimizationResult,
    preds: Dict[str, AssetPrediction],
    regime_info: Dict[str, object],
    model: NNCAlphaModel,
    config: FundConfig,
) -> Dict[str, object]:
    """Generate structured quantitative rationale required by Sections 2 & 6 of readme.md."""
    sorted_holdings = sorted(opt.weights.items(), key=lambda kv: kv[1], reverse=True)
    top_positions = []
    for ticker, w in sorted_holdings:
        p = preds[ticker]
        top_positions.append(
            {
                "ticker": ticker,
                "name": config.asset_names.get(ticker, ticker),
                "weight": w,
                "expected_excess_return_21d": round(p.expected_excess_return, 6),
                "confidence_interval_80pct": [round(p.q10, 6), round(p.q90, 6)],
                "uncertainty": round(p.uncertainty, 6),
                "ridge_pred_21d": round(p.ridge_pred, 6),
                "gbm_pred_21d": round(p.gbm_pred, 6),
                "nn_pred_21d": round(p.nn_pred, 6),
                "risk_contribution": opt.risk_contributions.get(ticker, 0.0),
                "top_drivers": p.top_drivers,
            }
        )

    defensive_weight = sum(w for t, w in opt.weights.items() if t in config.defensive_tickers)
    equity_weight = sum(w for t, w in opt.weights.items() if t in config.equity_tickers)

    invalidation_triggers = [
        f"VIX spikes above {max(28.0, float(regime_info['vix_level']) + 6.0):.1f} indicating tail-risk regime shift",
        "21-day realized portfolio volatility exceeds 1.5x target ex-ante volatility",
        "S&P 500 breaks below 200-day moving average with widening HYG/LQD credit spreads",
    ]

    return {
        "model_used": model.model_name,
        "train_samples": model.train_rows_,
        "regime": regime_info,
        "allocation_summary": {
            "equity_weight": round(equity_weight, 4),
            "defensive_and_cash_weight": round(defensive_weight, 4),
            "expected_annual_excess_return": opt.expected_portfolio_excess_return,
            "expected_annual_volatility": opt.expected_portfolio_vol,
            "ex_ante_beta": opt.portfolio_beta,
            "turnover": opt.turnover,
        },
        "positions": top_positions,
        "global_feature_importance": model.global_feature_importance(),
        "invalidation_risks": invalidation_triggers,
    }


def run_paper_update(
    market_data: MarketData,
    output_dir: Path,
    model_path: Optional[Path] = None,
    config: FundConfig = DEFAULT_CONFIG,
    retrain: bool = False,
    force_rebalance: bool = False,
) -> Dict[str, object]:
    """Update the $100,000 simulated fund to the latest market date and publish JSON feeds."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "ledger_state.json"

    panel, target = build_feature_panel(market_data, forward_horizon=config.forward_horizon_days)
    prices = market_data.prices
    daily_returns = prices.pct_change().fillna(0.0)
    bench = market_data.benchmark
    bench_daily_ret = bench.pct_change().fillna(0.0)

    latest_date = prices.index[-1]
    latest_date_str = latest_date.strftime("%Y-%m-%d")

    # Load or train model (retrain automatically if cross-OS pickle load fails)
    model: Optional[NNCAlphaModel] = None
    if model_path is not None and model_path.exists() and not retrain:
        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
        except Exception:
            model = None

    if model is None or retrain:
        embargo_idx = max(0, len(prices.index) - 1 - config.forward_horizon_days)
        embargo_date = prices.index[embargo_idx]
        panel_dates = panel.index.get_level_values("date")
        train_mask = panel_dates <= embargo_date
        model = NNCAlphaModel(random_state=42)
        model.fit(panel.loc[train_mask], target.loc[train_mask])
        if model_path is not None:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            with open(model_path, "wb") as f:
                pickle.dump(model, f)

    # Load or initialize immutable paper ledger
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "inception_date": latest_date_str,
            "initial_capital": config.initial_capital,
            "current_weights": {},
            "last_rebalance_date": None,
            "nav_history": [],
            "decisions": [],
        }

    # Advance NAV from last recorded date up to latest_date
    nav_history: List[Dict[str, object]] = state["nav_history"]
    current_weights: Dict[str, float] = state["current_weights"]

    if not nav_history:
        nav = config.initial_capital
        bench_nav_val = config.initial_capital
        nav_history.append(
            {
                "date": latest_date_str,
                "fund_nav": round(nav, 2),
                "sp500_nav": round(bench_nav_val, 2),
            }
        )
    else:
        last_recorded_str = nav_history[-1]["date"]
        nav = float(nav_history[-1]["fund_nav"])
        bench_nav_val = float(nav_history[-1]["sp500_nav"])
        # Refresh today's live intraday mark-to-market if running hourly on the same date
        if latest_date_str == last_recorded_str and len(nav_history) >= 2 and current_weights:
            prev_nav = float(nav_history[-2]["fund_nav"])
            prev_bench_nav = float(nav_history[-2]["sp500_nav"])
            today_dt = pd.Timestamp(latest_date_str)
            day_ret = sum(
                w * float(daily_returns.loc[today_dt, t])
                for t, w in current_weights.items()
                if t in daily_returns.columns
            )
            nav = prev_nav * (1.0 + day_ret)
            bench_nav_val = prev_bench_nav * (1.0 + float(bench_daily_ret.loc[today_dt]))
            nav_history[-1]["fund_nav"] = round(nav, 2)
            nav_history[-1]["sp500_nav"] = round(bench_nav_val, 2)
        else:
            new_dates = prices.index[prices.index > pd.Timestamp(last_recorded_str)]
            for dt in new_dates:
                day_ret = sum(
                    w * float(daily_returns.loc[dt, t])
                    for t, w in current_weights.items()
                    if t in daily_returns.columns
                )
                nav *= 1.0 + day_ret
                bench_nav_val *= 1.0 + float(bench_daily_ret.loc[dt])
                nav_history.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "fund_nav": round(nav, 2),
                        "sp500_nav": round(bench_nav_val, 2),
                    }
                )

    # Run latest cross-sectional inference
    X_latest = panel.xs(latest_date, level="date")
    preds = model.predict_cross_section(X_latest)
    regime_info = detect_market_regime(X_latest)

    # Determine if rebalance is due
    last_reb_str = state["last_rebalance_date"]
    days_since_reb = (
        999
        if last_reb_str is None
        else int((latest_date - pd.Timestamp(last_reb_str)).days)
    )
    should_rebalance = force_rebalance or (not current_weights) or (days_since_reb >= 7)

    trailing_ret = daily_returns.tail(126)
    trailing_bench = bench_daily_ret.tail(126)
    opt = optimize_portfolio(
        predictions=preds,
        trailing_returns=trailing_ret,
        benchmark_returns=trailing_bench,
        prev_weights=current_weights,
        regime=str(regime_info["regime"]),
        config=config,
    )

    if should_rebalance and last_reb_str != latest_date_str:
        all_t = set(current_weights) | set(opt.weights)
        gross_turnover = sum(abs(opt.weights.get(t, 0.0) - current_weights.get(t, 0.0)) for t in all_t)
        tx_cost = nav * gross_turnover * (config.transaction_cost_bps / 10_000.0)
        nav -= tx_cost
        nav_history[-1]["fund_nav"] = round(nav, 2)
        current_weights = dict(opt.weights)
        state["current_weights"] = current_weights
        state["last_rebalance_date"] = latest_date_str

        rationale = _build_rationale(opt, preds, regime_info, model, config)
        state["decisions"].append(
            {
                "date": latest_date_str,
                "nav_after_cost": round(nav, 2),
                "tx_cost": round(tx_cost, 2),
                "rationale": rationale,
            }
        )

    # Save immutable ledger state
    _write_json(state_path, state)

    # Compute full Section 4 metrics
    ts_df = pd.DataFrame(nav_history)
    ts_df["date_dt"] = pd.to_datetime(ts_df["date"])
    fund_series = pd.Series(ts_df["fund_nav"].to_numpy(), index=ts_df["date_dt"])
    bench_series = pd.Series(ts_df["sp500_nav"].to_numpy(), index=ts_df["date_dt"])
    metrics = compute_performance_metrics(fund_series, bench_series)

    # Publish clean frontend JSON files for pocius.fun
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary_payload = {
        "fund_name": "Nesisuksi Negyvensi Capital (NNC)",
        "last_updated_utc": now_utc,
        "latest_market_date": latest_date_str,
        "inception_date": state["inception_date"],
        "initial_capital": config.initial_capital,
        "current_nav": round(nav, 2),
        "sp500_nav": round(bench_nav_val, 2),
        "regime": regime_info,
        "model": {
            "name": model.model_name,
            "train_samples": model.train_rows_,
            "global_feature_importance": model.global_feature_importance(),
        },
        "metrics": metrics,
    }
    _write_json(output_dir / "summary.json", summary_payload)

    timeseries_payload = [
        {
            "date": row["date"],
            "fund_nav": row["fund_nav"],
            "sp500_nav": row["sp500_nav"],
            "excess_return_pct": round(((row["fund_nav"] / row["sp500_nav"]) - 1.0) * 100.0, 4),
        }
        for row in nav_history
    ]
    _write_json(output_dir / "timeseries.json", timeseries_payload)

    holdings_payload = []
    for ticker, w in sorted(current_weights.items(), key=lambda kv: kv[1], reverse=True):
        p = preds.get(ticker)
        holdings_payload.append(
            {
                "ticker": ticker,
                "name": config.asset_names.get(ticker, ticker),
                "weight": w,
                "dollar_value": round(nav * w, 2),
                "expected_excess_return_21d": round(p.expected_excess_return, 6) if p else 0.0,
                "confidence_interval_80pct": [round(p.q10, 6), round(p.q90, 6)] if p else [0.0, 0.0],
                "uncertainty": round(p.uncertainty, 6) if p else 0.0,
                "risk_contribution": opt.risk_contributions.get(ticker, 0.0),
                "top_drivers": p.top_drivers if p else [],
            }
        )
    _write_json(output_dir / "holdings.json", holdings_payload)
    _write_json(output_dir / "decisions.json", list(reversed(state["decisions"])))

    return summary_payload
