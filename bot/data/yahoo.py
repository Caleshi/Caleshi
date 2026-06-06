import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


class YahooDataFetcher:
    """Fetches OHLCV market data from Yahoo Finance via yfinance."""

    def get_history(
        self,
        ticker: str,
        start: datetime,
        end: Optional[datetime] = None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        end = end or datetime.now()
        data = yf.download(ticker, start=start, end=end, interval=interval, progress=False, auto_adjust=True)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        return data

    def get_multi(
        self,
        tickers: list[str],
        start: datetime,
        end: Optional[datetime] = None,
        interval: str = "1d",
    ) -> dict[str, pd.DataFrame]:
        end = end or datetime.now()
        raw = yf.download(tickers, start=start, end=end, interval=interval, progress=False, auto_adjust=True, group_by="ticker")
        result: dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            if len(tickers) == 1:
                df = raw.copy()
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
            else:
                df = raw[ticker].copy() if ticker in raw else pd.DataFrame()
            result[ticker] = df
        return result

    def get_current_price(self, ticker: str) -> Optional[float]:
        try:
            info = yf.Ticker(ticker).fast_info
            return float(info.last_price)
        except Exception:
            return None

    def get_current_prices(self, tickers: list[str]) -> dict[str, float]:
        prices: dict[str, float] = {}
        for t in tickers:
            p = self.get_current_price(t)
            if p is not None:
                prices[t] = p
        return prices
