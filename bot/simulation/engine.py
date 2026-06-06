from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import numpy as np

from bot.data.yahoo import YahooDataFetcher
from bot.strategy.base import Signal, Strategy


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    date: datetime
    ticker: str
    action: str          # "BUY" | "SELL"
    shares: int
    price: float
    value: float


@dataclass
class Portfolio:
    tickers: list[str]
    initial_shares: int = 10
    initial_cash: float = 10_000.0

    shares: dict[str, int] = field(init=False)
    cash: float = field(init=False)
    trades: list[Trade] = field(default_factory=list, init=False)
    daily_values: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.shares = {t: self.initial_shares for t in self.tickers}
        self.cash = self.initial_cash

    def total_value(self, prices: dict[str, float]) -> float:
        equity = sum(self.shares[t] * prices.get(t, 0.0) for t in self.tickers)
        return self.cash + equity

    def buy(self, ticker: str, price: float, shares: int = 1) -> bool:
        cost = price * shares
        if self.cash < cost:
            return False
        self.cash -= cost
        self.shares[ticker] = self.shares.get(ticker, 0) + shares
        self.trades.append(Trade(datetime.now(), ticker, "BUY", shares, price, cost))
        return True

    def sell(self, ticker: str, price: float, shares: int = 1) -> bool:
        if self.shares.get(ticker, 0) < shares:
            return False
        self.cash += price * shares
        self.shares[ticker] -= shares
        self.trades.append(Trade(datetime.now(), ticker, "SELL", shares, price, price * shares))
        return True


# ---------------------------------------------------------------------------
# Simulation engine
# ---------------------------------------------------------------------------

class SimulationResult:
    def __init__(
        self,
        tickers: list[str],
        portfolio: Portfolio,
        daily_values: list[dict],
        start_prices: dict[str, float],
        end_prices: dict[str, float],
        start_date: datetime,
        end_date: datetime,
        lag_days: int,
    ) -> None:
        self.tickers = tickers
        self.portfolio = portfolio
        self.daily_values = daily_values
        self.start_prices = start_prices
        self.end_prices = end_prices
        self.start_date = start_date
        self.end_date = end_date
        self.lag_days = lag_days

    @property
    def initial_portfolio_value(self) -> float:
        equity = sum(
            self.portfolio.initial_shares * self.start_prices.get(t, 0.0)
            for t in self.tickers
        )
        return equity + self.portfolio.initial_cash

    @property
    def final_portfolio_value(self) -> float:
        return self.daily_values[-1]["total_value"] if self.daily_values else 0.0

    @property
    def buy_and_hold_value(self) -> float:
        """What the initial 10 shares per ticker would be worth today if never traded."""
        equity = sum(
            self.portfolio.initial_shares * self.end_prices.get(t, 0.0)
            for t in self.tickers
        )
        return equity + self.portfolio.initial_cash

    @property
    def pnl(self) -> float:
        return self.final_portfolio_value - self.initial_portfolio_value

    @property
    def pnl_pct(self) -> float:
        if self.initial_portfolio_value == 0:
            return 0.0
        return (self.pnl / self.initial_portfolio_value) * 100

    @property
    def buy_hold_pnl_pct(self) -> float:
        if self.initial_portfolio_value == 0:
            return 0.0
        return ((self.buy_and_hold_value - self.initial_portfolio_value) / self.initial_portfolio_value) * 100

    @property
    def sharpe_ratio(self) -> float:
        if len(self.daily_values) < 2:
            return 0.0
        values = [d["total_value"] for d in self.daily_values]
        returns = pd.Series(values).pct_change().dropna()
        if returns.std() == 0:
            return 0.0
        return float((returns.mean() / returns.std()) * math.sqrt(252))

    def per_ticker_pnl(self) -> dict[str, dict]:
        result = {}
        for t in self.tickers:
            start_p = self.start_prices.get(t, 0.0)
            end_p = self.end_prices.get(t, 0.0)
            shares_now = self.portfolio.shares.get(t, 0)
            pct = ((end_p - start_p) / start_p * 100) if start_p else 0.0
            result[t] = {
                "start_price": start_p,
                "end_price": end_p,
                "price_change_pct": pct,
                "shares_held": shares_now,
                "current_value": shares_now * end_p,
            }
        return result

    def trade_history(self) -> list[Trade]:
        return self.portfolio.trades

    def as_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.daily_values)


class SimulationEngine:
    """
    Replays historical market data day by day starting from (today - lag_days)
    and runs the given strategy on each ticker.

    Think of it as: "what would have happened if I ran this strategy
    starting N days ago with 10 shares of each stock?"
    """

    def __init__(
        self,
        tickers: list[str],
        strategy: Strategy,
        lag_days: int = 30,
        initial_shares: int = 10,
        initial_cash: float = 10_000.0,
        interval: str = "1d",
        trade_shares: int = 1,
        fetcher=None,
    ) -> None:
        self.tickers = tickers
        self.strategy = strategy
        self.lag_days = lag_days
        self.initial_shares = initial_shares
        self.initial_cash = initial_cash
        self.interval = interval
        self.trade_shares = trade_shares
        self.fetcher = fetcher if fetcher is not None else YahooDataFetcher()

    def run(self, end_date: Optional[datetime] = None) -> SimulationResult:
        end_date = end_date or datetime.now()
        # Extra lookback for moving-average warmup (100 extra days)
        warmup = 100
        start_date = end_date - timedelta(days=self.lag_days + warmup)
        sim_start = end_date - timedelta(days=self.lag_days)

        all_data = self.fetcher.get_multi(self.tickers, start=start_date, end=end_date, interval=self.interval)
        portfolio = Portfolio(self.tickers, self.initial_shares, self.initial_cash)

        # Collect all trading dates across tickers
        all_dates: set[pd.Timestamp] = set()
        for df in all_data.values():
            if not df.empty:
                all_dates.update(df.index[df.index >= pd.Timestamp(sim_start)])
        sorted_dates = sorted(all_dates)

        if not sorted_dates:
            raise RuntimeError("No data returned for the given tickers and date range.")

        # Record starting prices (first simulation date)
        start_prices: dict[str, float] = {}
        for t, df in all_data.items():
            if df.empty:
                continue
            day0 = df[df.index >= pd.Timestamp(sim_start)]
            if not day0.empty:
                start_prices[t] = float(day0["Close"].iloc[0])

        daily_values: list[dict] = []

        for current_date in sorted_dates:
            prices_today: dict[str, float] = {}

            for t in self.tickers:
                df = all_data.get(t)
                if df is None or df.empty:
                    continue
                history = df[df.index <= current_date]
                if len(history) < 2:
                    continue

                price = float(history["Close"].iloc[-1])
                prices_today[t] = price

                signal = self.strategy.generate_signal(history, t)
                trade = portfolio.trades[-1] if portfolio.trades else None

                if signal == Signal.BUY:
                    bought = portfolio.buy(t, price, self.trade_shares)
                    if bought and portfolio.trades:
                        portfolio.trades[-1].date = current_date.to_pydatetime()
                elif signal == Signal.SELL:
                    sold = portfolio.sell(t, price, self.trade_shares)
                    if sold and portfolio.trades:
                        portfolio.trades[-1].date = current_date.to_pydatetime()

            if prices_today:
                daily_values.append({
                    "date": current_date.to_pydatetime(),
                    "total_value": portfolio.total_value(prices_today),
                    "cash": portfolio.cash,
                    **{f"{t}_price": prices_today.get(t, float("nan")) for t in self.tickers},
                    **{f"{t}_shares": portfolio.shares.get(t, 0) for t in self.tickers},
                })

        end_prices: dict[str, float] = {}
        for t, df in all_data.items():
            if not df.empty:
                end_prices[t] = float(df["Close"].iloc[-1])

        return SimulationResult(
            tickers=self.tickers,
            portfolio=portfolio,
            daily_values=daily_values,
            start_prices=start_prices,
            end_prices=end_prices,
            start_date=sim_start,
            end_date=end_date,
            lag_days=self.lag_days,
        )
