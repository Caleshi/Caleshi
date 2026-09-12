from abc import ABC, abstractmethod
from enum import Enum
from itertools import permutations
import math

import numpy as np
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


class SFCPStrategy(Strategy):
    """
    Shannon–Fisher Causality Plane (SFCP) strategy.

    Based on: Fernandes et al. (2025), "The battle of informational efficiency:
    Cryptocurrencies vs. classical assets", Physica A 664, 130427.

    The method computes two information-theoretic quantities on a rolling window
    of closing prices:

    1. Permutation Entropy (Hs) — Bandt & Pompe (2002)
       Words of length m are extracted from the price series. Each word is
       mapped to its rank-ordering (ordinal pattern). The probability of each
       of the m! patterns is estimated by relative frequency. Then:
           Hs = −Σ p_i log(p_i) / log(m!)      ∈ [0, 1]
       Hs = 1 → fully random (efficient market)
       Hs = 0 → perfectly predictable (one dominant pattern)

    2. Fisher Information Measure (Fs) — discrete normalized form
           Fs = F0 · Σ_{i=1}^{m!−1} (√p_{i+1} − √p_i)²    ∈ [0, 1]
       where F0 = 0.5, and probabilities are sorted in lexicographic order.
       Fs = 0 → maximum disorder; Fs high → sharp changes in pattern distribution

    3. Informational Efficiency  Is = Hs − Fs

    Signal modes
    ------------
    mode="absolute":
        BUY  when Hs ≥ buy_threshold  (market close to random walk)
        SELL when Hs ≤ sell_threshold (market becoming predictable/speculative)
        Reference (Fernandes et al., Table 2): BTC Hs≈0.976, Gold Hs≈0.864

    mode="crossover":
        Compute Hs on two windows: fast (short) and slow (long).
        BUY  when Hs_fast crosses above Hs_slow (entropy rising = randomising)
        SELL when Hs_fast crosses below Hs_slow (entropy falling = structuring)
        This is adaptive and robust to window-size calibration.

    Parameters
    ----------
    m              : embedding dimension, typically 4–6 (paper uses 5)
    window         : lookback days for "absolute" mode (default: 252)
    fast_window    : short lookback for "crossover" mode (default: 30)
    slow_window    : long  lookback for "crossover" mode (default: 90)
    buy_threshold  : Hs ≥ this  → BUY  (absolute mode only)
    sell_threshold : Hs ≤ this  → SELL (absolute mode only)
    mode           : "crossover" (default) or "absolute"
    """

    def __init__(
        self,
        m: int = 5,
        window: int = 60,
        lag: int = 15,
        buy_threshold: float = 0.92,
        sell_threshold: float = 0.82,
        mode: str = "crossover",
    ) -> None:
        if m < 2:
            raise ValueError("embedding dimension m must be ≥ 2")
        if mode not in ("absolute", "crossover"):
            raise ValueError("mode must be 'absolute' or 'crossover'")
        self.m = m
        self.window = window
        self.lag = lag
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.mode = mode

        # Pre-build the lexicographic ordering of all m! ordinal patterns
        self._patterns: list[tuple] = sorted(permutations(range(m)))
        self._pattern_index: dict[tuple, int] = {p: i for i, p in enumerate(self._patterns)}
        self._n_patterns = math.factorial(m)
        self._log_n = math.log(self._n_patterns)

    # ------------------------------------------------------------------
    # Core SFCP computations
    # ------------------------------------------------------------------

    def _ordinal_pattern(self, word: np.ndarray) -> tuple:
        return tuple(np.argsort(np.argsort(word)))

    def _permutation_distribution(self, prices: np.ndarray) -> np.ndarray:
        """
        Estimate ordinal-pattern probabilities from a price series.
        Returns a probability vector of length m! in lexicographic order.
        """
        counts = np.zeros(self._n_patterns, dtype=float)
        for t in range(len(prices) - self.m + 1):
            pat = self._ordinal_pattern(prices[t: t + self.m])
            idx = self._pattern_index.get(pat)
            if idx is not None:
                counts[idx] += 1
        total = counts.sum()
        return counts / total if total > 0 else np.ones(self._n_patterns) / self._n_patterns

    def _permutation_entropy(self, probs: np.ndarray) -> float:
        """Normalised Hs ∈ [0, 1]."""
        p = probs[probs > 0]
        return float(-np.sum(p * np.log(p))) / self._log_n

    def _fisher_information(self, probs: np.ndarray) -> float:
        """Normalised Fs ∈ [0, 1].  F0 = 0.5 (paper Eq. 7)."""
        sqrt_p = np.sqrt(probs)
        return float(0.5 * np.sum(np.diff(sqrt_p) ** 2))

    def compute_sfcp(self, prices: np.ndarray) -> tuple[float, float, float]:
        """
        Returns (Hs, Fs, Is) for the given price window.
        Is = Hs − Fs  is the informational efficiency score.
        """
        probs = self._permutation_distribution(prices)
        hs = self._permutation_entropy(probs)
        fs = self._fisher_information(probs)
        return hs, fs, hs - fs

    # ------------------------------------------------------------------
    # Signal generation
    # ------------------------------------------------------------------

    def generate_signal(self, data: pd.DataFrame, ticker: str) -> Signal:
        prices = data["Close"].values

        if self.mode == "absolute":
            # Need window + m points to form ordinal patterns
            if len(prices) < self.window + self.m:
                return Signal.HOLD
            hs, _, _ = self.compute_sfcp(prices[-self.window:])
            if hs >= self.buy_threshold:
                return Signal.BUY
            if hs <= self.sell_threshold:
                return Signal.SELL
            return Signal.HOLD

        # mode == "crossover": entropy momentum
        #
        # Compare Hs computed on the same-length window TODAY vs LAG days ago.
        # Both windows are the same size, so Hs is on equal footing.
        # Rising entropy (randomising market)  → BUY
        # Falling entropy (structuring market) → SELL
        #
        # Requires: window + lag + m + 1 total observations
        min_needed = self.window + self.lag + self.m + 1
        if len(prices) < min_needed:
            return Signal.HOLD

        # Today
        hs_curr, _, _ = self.compute_sfcp(prices[-self.window:])
        # One step back (for crossover detection)
        hs_curr_prev, _, _ = self.compute_sfcp(prices[-self.window - 1:-1])

        # Same window starting `lag` days ago
        hs_lagged, _, _ = self.compute_sfcp(prices[-self.window - self.lag: -self.lag])
        hs_lagged_prev, _, _ = self.compute_sfcp(prices[-self.window - self.lag - 1: -self.lag - 1])

        # Entropy crossed from below → market becoming MORE random → BUY
        if hs_curr_prev <= hs_lagged_prev and hs_curr > hs_lagged:
            return Signal.BUY
        # Entropy crossed from above → market becoming LESS random → SELL
        if hs_curr_prev >= hs_lagged_prev and hs_curr < hs_lagged:
            return Signal.SELL
        return Signal.HOLD


class CustomStrategy(Strategy):
    """
    Placeholder for your personal formula.
    Edit generate_signal with your own logic.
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
    "sfcp": SFCPStrategy,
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
