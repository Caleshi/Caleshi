"""
Interactive Brokers broker adapter via ib_insync.

Requirements:
1. Install TWS (Trader Workstation) or IB Gateway from IBKR's website.
2. Enable "Socket clients" in TWS settings (port 7497 for paper, 7496 for live).
3. pip install ib_insync

IBKR has much lower commissions than Alpaca for large volumes and supports
true co-location / direct market access for HFT use cases.
"""

from __future__ import annotations

import os
from typing import Optional

from bot.broker.base import BrokerBase, Order


class IBKRBroker(BrokerBase):
    """
    Wraps ib_insync to trade through Interactive Brokers TWS or IB Gateway.
    Run TWS/IB Gateway first, then create this object to connect.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7497,   # 7497 = paper, 7496 = live
        client_id: int = 1,
    ) -> None:
        try:
            import ib_insync as ibi
        except ImportError as exc:
            raise ImportError("Run: pip install ib_insync") from exc

        self._ibi = ibi
        self._ib = ibi.IB()
        self._ib.connect(host, port, clientId=client_id)

    def _stock(self, ticker: str):
        return self._ibi.Stock(ticker, "SMART", "USD")

    def get_positions(self) -> dict[str, float]:
        return {
            p.contract.symbol: float(p.position)
            for p in self._ib.positions()
        }

    def get_cash(self) -> float:
        values = {v.tag: v.value for v in self._ib.accountValues()}
        return float(values.get("CashBalance", 0))

    def place_order(self, order: Order) -> Order:
        contract = self._stock(order.ticker)
        action = "BUY" if order.side == "buy" else "SELL"

        if order.order_type == "market":
            ib_order = self._ibi.MarketOrder(action, order.shares)
        else:
            ib_order = self._ibi.LimitOrder(action, order.shares, order.limit_price)

        trade = self._ib.placeOrder(contract, ib_order)
        self._ib.sleep(1)
        order.order_id = str(trade.order.orderId)
        order.status = str(trade.orderStatus.status)
        return order

    def cancel_order(self, order_id: str) -> bool:
        for trade in self._ib.trades():
            if str(trade.order.orderId) == order_id:
                self._ib.cancelOrder(trade.order)
                return True
        return False

    def get_portfolio_value(self) -> float:
        values = {v.tag: v.value for v in self._ib.accountValues()}
        return float(values.get("NetLiquidation", 0))

    def disconnect(self) -> None:
        self._ib.disconnect()
