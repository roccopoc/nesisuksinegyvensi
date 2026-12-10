"""CLI to run strict walk-forward out-of-sample backtest for NNC."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnc.backtest import run_walk_forward_backtest
from nnc.config import DEFAULT_CONFIG
from nnc.data import load_market_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NNC walk-forward backtest.")
    parser.add_argument("--start-date", default="2015-01-01", help="Data download start date.")
    parser.add_argument("--oos-start", default="2019-01-01", help="Out-of-sample evaluation start date.")
    parser.add_argument("--refresh", action="store_true", help="Refresh cached market data.")
    args = parser.parse_args()

    cache_dir = ROOT / ".cache" / "market_data"
    print(f"Loading market data from {args.start_date}...")
    data = load_market_data(
        config=DEFAULT_CONFIG,
        start_date=args.start_date,
        cache_dir=cache_dir,
        refresh=args.refresh,
    )
    print(f"Loaded {len(data.prices)} trading days across {data.prices.shape[1]} tradeable ETFs.")

    result = run_walk_forward_backtest(
        market_data=data,
        config=DEFAULT_CONFIG,
        start_oos_date=args.oos_start,
    )

    print("\n=== NNC WALK-FORWARD OUT-OF-SAMPLE RESULTS ===")
    for k, v in result.metrics.items():
        print(f"  {k:28s}: {v}")

    out_dir = ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "backtest_metrics.json").write_text(
        json.dumps(result.metrics, indent=2), encoding="utf-8"
    )
    ts = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "fund_nav": round(float(f), 2),
            "sp500_nav": round(float(b), 2),
        }
        for dt, f, b in zip(result.fund_nav.index, result.fund_nav.values, result.bench_nav.values)
    ]
    (out_dir / "backtest_timeseries.json").write_text(json.dumps(ts, indent=2), encoding="utf-8")
    print(f"\nSaved backtest outputs to {out_dir}")


if __name__ == "__main__":
    main()
