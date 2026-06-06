"""
Synthetic market data generator for offline testing and demos.
Generates realistic-looking OHLCV data using geometric Brownian motion.
"""

from __future__ import annotations

import random
import math
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

# Approximate starting prices for common tickers
SEED_PRICES: dict[str, float] = {
    "AAPL": 195.0, "MSFT": 420.0, "GOOGL": 175.0, "AMZN": 185.0,
    "TSLA": 250.0, "META": 510.0, "NVDA": 870.0, "JPM": 200.0,
    "BRK-B": 415.0, "SPY": 520.0,
}
DEFAULT_SEED_PRICE = 100.0


def _trading_days(start: datetime, end: datetime) -> list[datetime]:
    days = []
    current = start
    while current <= end:
        if current.weekday() < 5:  # Mon–Fri
            days.append(current)
        current += timedelta(days=1)
    return days


def generate_ohlcv(
    ticker: str,
    start: datetime,
    end: datetime,
    mu: float = 0.0002,       # daily drift (~5% annual)
    sigma: float = 0.018,     # daily volatility (~18% annual)
    seed: int | None = None,
) -> pd.DataFrame:
    if seed is not None:
        np.random.seed(seed + hash(ticker) % 1000)

    days = _trading_days(start, end)
    if not days:
        return pd.DataFrame()

    s0 = SEED_PRICES.get(ticker, DEFAULT_SEED_PRICE)
    closes = [s0]
    for _ in range(len(days) - 1):
        eps = np.random.normal(mu, sigma)
        closes.append(closes[-1] * math.exp(eps))

    rows = []
    for i, (day, close) in enumerate(zip(days, closes)):
        noise = abs(np.random.normal(0, sigma * 0.5))
        open_p = closes[i - 1] * math.exp(np.random.normal(0, sigma * 0.3)) if i > 0 else close
        high = max(open_p, close) * (1 + abs(np.random.normal(0, noise)))
        low = min(open_p, close) * (1 - abs(np.random.normal(0, noise)))
        volume = int(abs(np.random.normal(50_000_000, 15_000_000)))
        rows.append({
            "Open": round(open_p, 2),
            "High": round(high, 2),
            "Low": round(low, 2),
            "Close": round(close, 2),
            "Volume": volume,
        })

    df = pd.DataFrame(rows, index=pd.DatetimeIndex(days))
    df.index.name = "Date"
    return df


class MockDataFetcher:
    """Drop-in replacement for YahooDataFetcher using synthetic data."""

    def get_history(self, ticker: str, start: datetime, end: datetime | None = None, interval: str = "1d") -> pd.DataFrame:
        end = end or datetime.now()
        return generate_ohlcv(ticker, start, end)

    def get_multi(self, tickers: list[str], start: datetime, end: datetime | None = None, interval: str = "1d") -> dict[str, pd.DataFrame]:
        end = end or datetime.now()
        return {t: generate_ohlcv(t, start, end) for t in tickers}

    def get_current_price(self, ticker: str) -> float | None:
        return SEED_PRICES.get(ticker, DEFAULT_SEED_PRICE)

    def get_current_prices(self, tickers: list[str]) -> dict[str, float]:
        return {t: SEED_PRICES.get(t, DEFAULT_SEED_PRICE) for t in tickers}
