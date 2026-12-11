"""CLI for continuous scheduled paper-trading updates and pocius.fun JSON publishing."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnc.broker_alpaca import sync_portfolio_to_alpaca
from nnc.config import DEFAULT_CONFIG
from nnc.data import load_market_data
from nnc.paper_trader import run_paper_update


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily/scheduled NNC paper fund update.")
    parser.add_argument("--start-date", default="2016-01-01", help="Historical window start date.")
    parser.add_argument("--retrain", action="store_true", help="Force retraining the ML ensemble.")
    parser.add_argument("--force-rebalance", action="store_true", help="Force portfolio rebalance today.")
    parser.add_argument("--execute-alpaca", action="store_true", help="Sync target weights to Alpaca Paper API.")
    parser.add_argument("--alpaca-dry-run", action="store_true", help="Preview Alpaca orders without submitting.")
    parser.add_argument("--output-dir", default=str(ROOT / "data"), help="Directory for JSON feeds.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    data = load_market_data(config=DEFAULT_CONFIG, start_date=args.start_date, refresh=True)
    summary = run_paper_update(
        market_data=data,
        output_dir=out_dir,
        model_path=ROOT / "models" / "nnc_model.pkl",
        config=DEFAULT_CONFIG,
        retrain=args.retrain,
        force_rebalance=args.force_rebalance,
    )

    if args.execute_alpaca or args.alpaca_dry_run:
        holdings = json.loads((out_dir / "holdings.json").read_text(encoding="utf-8"))
        target_weights = {h["ticker"]: float(h["weight"]) for h in holdings}
        broker_result = sync_portfolio_to_alpaca(
            target_weights=target_weights,
            dry_run=args.alpaca_dry_run,
        )
        summary["alpaca_execution"] = broker_result

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
