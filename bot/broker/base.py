from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class Order:
    ticker: str
    side: str        # "buy" | "sell"
    shares: float
    order_type: str  # "market" | "limit"
    limit_price: Optional[float] = None
    order_id: Optional[str] = None
    status: Optional[str] = None


class BrokerBase(ABC):
    """Abstract broker interface. Implement this to connect any brokerage."""

    @abstractmethod
    def get_positions(self) -> dict[str, float]:
        """Returns {ticker: shares_held}."""
        ...

    @abstractmethod
    def get_cash(self) -> float:
        """Returns available cash balance."""
        ...

    @abstractmethod
    def place_order(self, order: Order) -> Order:
        """Submit an order and return it with order_id and status filled in."""
        ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order by ID."""
        ...

    @abstractmethod
    def get_portfolio_value(self) -> float:
        """Returns total account value (cash + equity)."""
        ...
