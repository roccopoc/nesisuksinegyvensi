"""Configuration and investment universe for Nesisuksi Negyvensi Capital (NNC)."""

from dataclasses import dataclass, field
from typing import Dict, List

NASDAQ_100_TICKERS: List[str] = [
    "AAPL", "ABNB", "ADBE", "ADI", "ADP", "ADSK", "AEP", "AMAT", "AMD", "AMGN",
    "AMZN", "ANSS", "APP", "ARM", "ASML", "AVGO", "AXON", "AZN", "BIIB", "BKNG",
    "BKR", "CCEP", "CDNS", "CDW", "CEG", "CHTR", "CMCSA", "COST", "CPRT", "CRWD",
    "CSCO", "CSGP", "CSX", "CTAS", "CTSH", "DASH", "DDOG", "DXCM", "EA", "EXC",
    "FANG", "FAST", "FTNT", "GEHC", "GFS", "GILD", "GOOG", "GOOGL", "HON", "IDXX",
    "INTC", "INTU", "ISRG", "KDP", "KHC", "KLAC", "LIN", "LRCX", "LULU", "MAR",
    "MCHP", "MDB", "MDLZ", "MELI", "META", "MNST", "MRVL", "MSFT", "MSTR", "MU",
    "NFLX", "NVDA", "NXPI", "ODFL", "ON", "ORLY", "PANW", "PAYX", "PCAR", "PDD",
    "PEP", "PLTR", "PYPL", "QCOM", "REGN", "ROP", "ROST", "SBUX", "SNPS", "TEAM",
    "TMUS", "TSLA", "TTD", "TTWO", "TXN", "VRSK", "VRTX", "WBD", "WDAY", "XEL",
    "ZS",
]


@dataclass(frozen=True)
class FundConfig:
    """Core configuration for NNC quantitative strategy and paper fund."""

    initial_capital: float = 100_000.0
    benchmark_ticker: str = "^SP500TR"
    benchmark_fallback: str = "SPY"

    # Nasdaq-100 individual equities
    equity_tickers: List[str] = field(default_factory=lambda: list(NASDAQ_100_TICKERS))

    # Defensive, hedging, and cash-equivalent instruments (Section 3)
    defensive_tickers: List[str] = field(
        default_factory=lambda: [
            "TLT",   # 20+ Year Treasury
            "IEF",   # 7-10 Year Treasury
            "SHY",   # 1-3 Year Treasury
            "GLD",   # Gold
            "XLP",   # Consumer Staples (defensive equity)
            "XLU",   # Utilities (defensive equity)
            "BIL",   # 1-3 Month T-Bill (cash equivalent)
        ]
    )

    # Macro & market-regime indicators
    macro_tickers: List[str] = field(
        default_factory=lambda: [
            "^VIX",  # Implied equity volatility
            "^TNX",  # 10-Year US Treasury Yield
            "^IRX",  # 13-Week US T-Bill Yield
            "HYG",   # High Yield Corporate Bonds
            "LQD",   # Investment Grade Corporate Bonds
        ]
    )

    asset_names: Dict[str, str] = field(
        default_factory=lambda: {
            "TLT": "iShares 20+ Year Treasury",
            "IEF": "iShares 7-10 Year Treasury",
            "SHY": "iShares 1-3 Year Treasury",
            "GLD": "SPDR Gold Shares",
            "XLP": "Consumer Staples Select",
            "XLU": "Utilities Select Sector",
            "BIL": "SPDR 1-3 Month T-Bill (Cash)",
        }
    )

    # Modeling & Optimization parameters
    forward_horizon_days: int = 21
    rebalance_frequency_days: int = 5  # Weekly rebalance check
    transaction_cost_bps: float = 5.0  # 5 bps per dollar traded
    max_stock_weight: float = 0.12     # Cap single-stock concentration at 12%
    max_defensive_weight: float = 0.35 # Cap single defensive ETF at 35% (BIL cash up to 100%)
    min_weight_threshold: float = 0.01 # Prune tiny <1% positions
    risk_aversion: float = 2.5
    uncertainty_penalty: float = 0.75
    turnover_penalty: float = 0.0025
    min_train_rows: int = 252 * 3  # Minimum 3 years of daily history before first OOS trade
    retrain_interval_days: int = 63  # Quarterly walk-forward retraining

    @property
    def tradeable_tickers(self) -> List[str]:
        return self.equity_tickers + self.defensive_tickers


DEFAULT_CONFIG = FundConfig()
