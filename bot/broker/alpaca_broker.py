"""
Alpaca broker adapter.

Sign up at https://alpaca.markets (free). Use paper trading to test without
real money. When ready for live trading, switch ALPACA_BASE_URL to
https://api.alpaca.markets and fund your account.

Install: pip install alpaca-py
"""

from __future__ import annotations

import os
from typing import Optional

from bot.broker.base import BrokerBase, Order


class AlpacaBroker(BrokerBase):
    """
    Wraps alpaca-py for paper and live equity trading.
    Requires ALPACA_API_KEY and ALPACA_SECRET_KEY in environment / .env.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        paper: bool = True,
    ) -> None:
        try:
            from alpaca.trading.client import TradingClient
        except ImportError as exc:
            raise ImportError("Run: pip install alpaca-py") from exc

        self._api_key = api_key or os.environ.get("ALPACA_API_KEY", "")
        self._secret_key = secret_key or os.environ.get("ALPACA_SECRET_KEY", "")

        if not self._api_key or not self._secret_key:
            raise ValueError(
                "Alpaca credentials missing. Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env"
            )

        self._client = TradingClient(self._api_key, self._secret_key, paper=paper)

    def get_positions(self) -> dict[str, float]:
        positions = self._client.get_all_positions()
        return {p.symbol: float(p.qty) for p in positions}

    def get_cash(self) -> float:
        account = self._client.get_account()
        return float(account.cash)

    def place_order(self, order: Order) -> Order:
        from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        side = OrderSide.BUY if order.side == "buy" else OrderSide.SELL

        if order.order_type == "market":
            req = MarketOrderRequest(
                symbol=order.ticker,
                qty=order.shares,
                side=side,
                time_in_force=TimeInForce.DAY,
            )
        else:
            req = LimitOrderRequest(
                symbol=order.ticker,
                qty=order.shares,
                side=side,
                time_in_force=TimeInForce.DAY,
                limit_price=order.limit_price,
            )

        resp = self._client.submit_order(req)
        order.order_id = str(resp.id)
        order.status = str(resp.status)
        return order

    def cancel_order(self, order_id: str) -> bool:
        try:
            self._client.cancel_order_by_id(order_id)
            return True
        except Exception:
            return False

    def get_portfolio_value(self) -> float:
        account = self._client.get_account()
        return float(account.portfolio_value)

    def list_orders(self) -> list:
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN)
        return self._client.get_orders(req)
