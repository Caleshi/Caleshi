from abc import ABC, abstractmethod
from enum import Enum
import pandas as pd


class Signal(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class Strategy(ABC):
    """
    Base class for all trading strategies.

    To plug in your own formula, subclass this and implement generate_signal().
    The method receives all historical OHLCV data up to (and including) the
    current simulation day, so you can use any lookback window you need.
    """

    @abstractmethod
    def generate_signal(self, data: pd.DataFrame, ticker: str) -> Signal:
        """
        Args:
            data: DataFrame with columns Open, High, Low, Close, Volume
                  indexed by date, up to the current day.
            ticker: The ticker symbol being evaluated.
        Returns:
            Signal.BUY, Signal.SELL, or Signal.HOLD
        """
        ...


# ---------------------------------------------------------------------------
# Built-in example strategies
# ---------------------------------------------------------------------------

class SMACrossover(Strategy):
    """
    Golden/death cross on two simple moving averages.
    Replace or extend this with your own formula when ready.
    """

    def __init__(self, short_window: int = 20, long_window: int = 50):
        self.short_window = short_window
        self.long_window = long_window

    def generate_signal(self, data: pd.DataFrame, ticker: str) -> Signal:
        if len(data) < self.long_window + 1:
            return Signal.HOLD

        close = data["Close"]
        sma_short = close.rolling(self.short_window).mean()
        sma_long = close.rolling(self.long_window).mean()

        prev_short, curr_short = sma_short.iloc[-2], sma_short.iloc[-1]
        prev_long, curr_long = sma_long.iloc[-2], sma_long.iloc[-1]

        if prev_short <= prev_long and curr_short > curr_long:
            return Signal.BUY
        if prev_short >= prev_long and curr_short < curr_long:
            return Signal.SELL
        return Signal.HOLD


class RSIStrategy(Strategy):
    """
    Buy when RSI crosses above oversold threshold, sell when overbought.
    Useful as a second reference strategy to compare against yours.
    """

    def __init__(self, period: int = 14, oversold: float = 30.0, overbought: float = 70.0):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought

    def _rsi(self, close: pd.Series) -> float:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(self.period).mean()
        loss = (-delta.clip(upper=0)).rolling(self.period).mean()
        rs = gain / loss.replace(0, float("nan"))
        return float(100 - 100 / (1 + rs.iloc[-1]))

    def generate_signal(self, data: pd.DataFrame, ticker: str) -> Signal:
        if len(data) < self.period + 2:
            return Signal.HOLD
        close = data["Close"]
        rsi_now = self._rsi(close)
        rsi_prev = self._rsi(close.iloc[:-1])
        if rsi_prev <= self.oversold < rsi_now:
            return Signal.BUY
        if rsi_prev >= self.overbought > rsi_now:
            return Signal.SELL
        return Signal.HOLD


class CustomStrategy(Strategy):
    """
    Placeholder for your personal formula.

    Edit the generate_signal method below with your logic.
    You have access to the full OHLCV DataFrame for each ticker.

    Example variables available:
        data["Close"]   — closing prices (pd.Series)
        data["Open"]    — open prices
        data["High"]    — highs
        data["Low"]     — lows
        data["Volume"]  — volume
    """

    def generate_signal(self, data: pd.DataFrame, ticker: str) -> Signal:
        # ---------------------------------------------------------------
        # PASTE YOUR FORMULA HERE
        # Return Signal.BUY, Signal.SELL, or Signal.HOLD
        # ---------------------------------------------------------------
        return Signal.HOLD


STRATEGIES: dict[str, type[Strategy]] = {
    "sma_crossover": SMACrossover,
    "rsi": RSIStrategy,
    "custom": CustomStrategy,
}


def build_strategy(name: str, **kwargs: object) -> Strategy:
    import inspect
    cls = STRATEGIES.get(name)
    if cls is None:
        raise ValueError(f"Unknown strategy '{name}'. Available: {list(STRATEGIES)}")
    valid = inspect.signature(cls.__init__).parameters
    filtered = {k: v for k, v in kwargs.items() if k in valid}
    return cls(**filtered)
