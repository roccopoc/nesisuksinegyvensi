"""CLI for continuous scheduled paper-trading updates and pocius.fun JSON publishing."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnc.config import DEFAULT_CONFIG
from nnc.data import load_market_data
from nnc.paper_trader import run_paper_update


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily/scheduled NNC paper fund update.")
    parser.add_argument("--start-date", default="2016-01-01", help="Historical window start date.")
    parser.add_argument("--retrain", action="store_true", help="Force retraining the ML ensemble.")
    parser.add_argument("--force-rebalance", action="store_true", help="Force portfolio rebalance today.")
    parser.add_argument("--output-dir", default=str(ROOT / "data"), help="Directory for JSON feeds.")
    args = parser.parse_args()

    data = load_market_data(config=DEFAULT_CONFIG, start_date=args.start_date, refresh=True)
    summary = run_paper_update(
        market_data=data,
        output_dir=Path(args.output_dir),
        model_path=ROOT / "models" / "nnc_model.pkl",
        config=DEFAULT_CONFIG,
        retrain=args.retrain,
        force_rebalance=args.force_rebalance,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
