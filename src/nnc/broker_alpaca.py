"""Alpaca Paper Trading REST API client for automated portfolio execution."""

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

DEFAULT_PAPER_URL = "https://paper-api.alpaca.markets"


@dataclass
class AlpacaCredentials:
    api_key: str
    secret_key: str
    base_url: str = DEFAULT_PAPER_URL

    @classmethod
    def from_env(cls) -> Optional["AlpacaCredentials"]:
        api_key = os.environ.get("ALPACA_API_KEY", "").strip()
        secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
        base_url = os.environ.get("ALPACA_BASE_URL", DEFAULT_PAPER_URL).strip() or DEFAULT_PAPER_URL
        if not api_key or not secret_key:
            return None
        return cls(api_key=api_key, secret_key=secret_key, base_url=base_url.rstrip("/"))


class AlpacaPaperClient:
    """Minimal, dependency-free Alpaca Paper Trading v2 REST client."""

    def __init__(self, creds: AlpacaCredentials):
        self.creds = creds

    def _request(self, method: str, path: str, body: Optional[dict] = None) -> object:
        url = f"{self.creds.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("APCA-API-KEY-ID", self.creds.api_key)
        req.add_header("APCA-API-SECRET-KEY", self.creds.secret_key)
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def get_clock(self) -> dict:
        return self._request("GET", "/v2/clock")  # type: ignore[return-value]

    def get_account(self) -> dict:
        return self._request("GET", "/v2/account")  # type: ignore[return-value]

    def get_positions(self) -> List[dict]:
        return self._request("GET", "/v2/positions")  # type: ignore[return-value]

    def close_position(self, symbol: str) -> dict:
        return self._request("DELETE", f"/v2/positions/{symbol}")  # type: ignore[return-value]

    def submit_notional_order(self, symbol: str, notional_usd: float, side: str) -> dict:
        payload = {
            "symbol": symbol,
            "notional": str(round(notional_usd, 2)),
            "side": side,
            "type": "market",
            "time_in_force": "day",
        }
        return self._request("POST", "/v2/orders", body=payload)  # type: ignore[return-value]


def compute_rebalance_orders(
    target_weights: Dict[str, float],
    current_positions: Dict[str, float],
    account_equity: float,
    min_order_usd: float = 25.0,
) -> Dict[str, object]:
    """Compute sells, closes, and buys needed to reach target portfolio weights."""
    closes: List[str] = []
    sells: List[Dict[str, object]] = []
    buys: List[Dict[str, object]] = []

    for sym, cur_val in current_positions.items():
        if target_weights.get(sym, 0.0) <= 0.0 and cur_val > 0.0:
            closes.append(sym)

    for sym, w in target_weights.items():
        if w <= 0.0:
            continue
        target_usd = account_equity * w
        cur_usd = current_positions.get(sym, 0.0)
        delta = target_usd - cur_usd
        if abs(delta) < min_order_usd:
            continue
        if delta < 0:
            sells.append({"symbol": sym, "notional": round(abs(delta), 2), "side": "sell"})
        else:
            buys.append({"symbol": sym, "notional": round(delta, 2), "side": "buy"})

    return {"closes": closes, "sells": sells, "buys": buys}


def sync_portfolio_to_alpaca(
    target_weights: Dict[str, float],
    dry_run: bool = False,
    min_order_usd: float = 25.0,
) -> Dict[str, object]:
    """Sync target weights to an Alpaca Paper Trading account if credentials are present."""
    creds = AlpacaCredentials.from_env()
    if creds is None:
        return {"status": "skipped", "reason": "ALPACA_API_KEY / ALPACA_SECRET_KEY not set"}

    client = AlpacaPaperClient(creds)
    try:
        clock = client.get_clock()
        if not clock.get("is_open", False) and not dry_run:
            return {"status": "skipped", "reason": "market_closed", "next_open": clock.get("next_open")}

        account = client.get_account()
        equity = float(account["equity"])
        positions = {p["symbol"]: float(p["market_value"]) for p in client.get_positions()}
    except urllib.error.HTTPError as e:
        return {
            "status": "error",
            "http_status": e.code,
            "reason": e.read().decode("utf-8", errors="ignore"),
        }
    except Exception as e:
        return {"status": "error", "reason": str(e)}

    plan = compute_rebalance_orders(
        target_weights=target_weights,
        current_positions=positions,
        account_equity=equity * 0.99,  # 1% buffer for market-order slippage
        min_order_usd=min_order_usd,
    )

    if dry_run:
        return {"status": "dry_run", "equity": equity, "plan": plan}

    executed: List[dict] = []
    errors: List[dict] = []

    for sym in plan["closes"]:
        try:
            res = client.close_position(sym)
            executed.append({"action": "close", "symbol": sym, "id": res.get("id")})
        except urllib.error.HTTPError as e:
            errors.append({"action": "close", "symbol": sym, "error": e.read().decode("utf-8", errors="ignore")})

    for order in plan["sells"] + plan["buys"]:
        try:
            res = client.submit_notional_order(
                symbol=str(order["symbol"]),
                notional_usd=float(order["notional"]),
                side=str(order["side"]),
            )
            executed.append(
                {
                    "action": order["side"],
                    "symbol": order["symbol"],
                    "notional": order["notional"],
                    "id": res.get("id"),
                }
            )
        except urllib.error.HTTPError as e:
            errors.append(
                {
                    "action": order["side"],
                    "symbol": order["symbol"],
                    "error": e.read().decode("utf-8", errors="ignore"),
                }
            )

    return {
        "status": "executed",
        "equity": equity,
        "orders_submitted": len(executed),
        "executed": executed,
        "errors": errors,
    }
