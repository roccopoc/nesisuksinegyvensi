"""End-to-end tests for NNC feature engineering, ML model, optimizer, backtest, and paper ledger."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnc.backtest import run_walk_forward_backtest
from nnc.config import FundConfig
from nnc.data import MarketData
from nnc.features import FEATURE_COLUMNS, build_feature_panel
from nnc.metrics import compute_performance_metrics
from nnc.model import NNCAlphaModel, detect_market_regime
from nnc.optimizer import optimize_portfolio
from nnc.paper_trader import run_paper_update


def _make_synthetic_market_data(n_days: int = 420) -> MarketData:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    tickers = ["QQQ", "XLK", "XLF", "TLT", "GLD", "BIL"]

    bench_ret = rng.normal(0.0004, 0.01, size=n_days)
    bench = pd.Series(100.0 * np.cumprod(1.0 + bench_ret), index=dates, name="benchmark")

    prices_dict = {}
    vols_dict = {}
    for idx, t in enumerate(tickers):
        beta = 0.02 if t == "BIL" else (-0.2 if t == "TLT" else 0.9 + 0.1 * idx)
        drift = 0.00015 if t == "BIL" else 0.00045
        idio = rng.normal(drift, 0.001 if t == "BIL" else 0.009, size=n_days)
        r = beta * bench_ret + idio
        prices_dict[t] = 100.0 * np.cumprod(1.0 + r)
        vols_dict[t] = rng.integers(500_000, 5_000_000, size=n_days).astype(float)

    prices = pd.DataFrame(prices_dict, index=dates)
    volumes = pd.DataFrame(vols_dict, index=dates)
    macro = pd.DataFrame(
        {
            "^VIX": 18.0 + rng.normal(0, 2.5, size=n_days).cumsum() * 0.05,
            "^TNX": np.full(n_days, 4.1),
            "^IRX": np.full(n_days, 4.5),
            "HYG": 75.0 * np.cumprod(1.0 + rng.normal(0.0001, 0.004, size=n_days)),
            "LQD": 105.0 * np.cumprod(1.0 + rng.normal(0.0001, 0.003, size=n_days)),
        },
        index=dates,
    )
    return MarketData(prices=prices, volumes=volumes, benchmark=bench, macro=macro)


def test_feature_panel_and_model_roundtrip():
    data = _make_synthetic_market_data(420)
    panel, target = build_feature_panel(data, forward_horizon=21)
    assert list(panel.columns) == FEATURE_COLUMNS
    # Last 21 days must have NaN targets (no lookahead)
    last_date = data.prices.index[-1]
    assert target.xs(last_date, level="date").isna().all()

    model = NNCAlphaModel(random_state=42)
    model.fit(panel, target)
    X_latest = panel.xs(last_date, level="date")
    preds = model.predict_cross_section(X_latest)
    assert set(preds.keys()) == set(data.prices.columns)
    for pred in preds.values():
        assert pred.q10 <= pred.q50 <= pred.q90
        assert pred.uncertainty > 0.0
        assert len(pred.top_drivers) == 3

    regime = detect_market_regime(X_latest)
    assert regime["regime"] in {"risk_on_expansion", "neutral_transitional", "high_vol_stress"}


def test_optimizer_constraints_and_backtest_and_paper_ledger(tmp_path: Path):
    data = _make_synthetic_market_data(450)
    cfg = FundConfig(
        equity_tickers=["QQQ", "XLK", "XLF"],
        defensive_tickers=["TLT", "GLD", "BIL"],
        min_train_rows=300,
        retrain_interval_days=63,
    )

    bt = run_walk_forward_backtest(
        data,
        config=cfg,
        start_oos_date=data.prices.index[300].strftime("%Y-%m-%d"),
    )
    assert len(bt.fund_nav) > 50
    assert "sharpe_ratio" in bt.metrics
    assert "information_ratio" in bt.metrics

    out_dir = tmp_path / "data"
    model_path = tmp_path / "models" / "nnc_model.pkl"
    summary = run_paper_update(
        market_data=data,
        output_dir=out_dir,
        model_path=model_path,
        config=cfg,
        retrain=True,
        force_rebalance=True,
    )
    assert summary["initial_capital"] == 100_000.0
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "timeseries.json").exists()
    assert (out_dir / "holdings.json").exists()
    assert (out_dir / "decisions.json").exists()

    holdings = json.loads((out_dir / "holdings.json").read_text(encoding="utf-8"))
    total_w = sum(h["weight"] for h in holdings)
    assert abs(total_w - 1.0) < 1e-4

    # Verify metrics function directly
    m = compute_performance_metrics(bt.fund_nav, bt.bench_nav)
    assert isinstance(m["total_fund_return"], float)
