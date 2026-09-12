#!/usr/bin/env python3
"""
Caleshi Trading Bot
-------------------
Usage:
    python main.py simulate              # run N-day lag simulation
    python main.py live                  # connect to real/paper broker account
    python main.py prices                # show current prices for configured tickers
    python main.py strategies            # list available strategies

Global options apply to all commands. Per-command options override config.yaml.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
import yaml
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f) or {}
    return {}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.group()
@click.version_option("1.0.0", prog_name="caleshi-bot")
def cli() -> None:
    """Caleshi Trading Bot — simulation, backtesting, and live trading."""


@cli.command()
@click.option("--tickers", "-t", default=None, help="Comma-separated tickers, e.g. AAPL,MSFT,TSLA")
@click.option("--lag", "-n", default=None, type=int, help="Days behind real market (default: config lag_days)")
@click.option("--shares", default=None, type=int, help="Initial shares per ticker (default: 10)")
@click.option("--cash", default=None, type=float, help="Starting cash (default: 10000)")
@click.option("--strategy", "-s", default=None, help="Strategy name: sma_crossover | rsi | custom")
@click.option("--interval", default=None, help="Data interval: 1d | 1h | 5m (default: 1d)")
@click.option("--trade-shares", default=1, type=int, help="Shares to buy/sell per signal (default: 1)")
@click.option("--mock", is_flag=True, help="Use synthetic data instead of Yahoo Finance (for offline testing)")
@click.option("--plot", is_flag=True, help="Show portfolio value chart")
def simulate(
    tickers: Optional[str],
    lag: Optional[int],
    shares: Optional[int],
    cash: Optional[float],
    strategy: Optional[str],
    interval: Optional[str],
    trade_shares: int,
    mock: bool,
    plot: bool,
) -> None:
    """Run a simulation as if you started trading N days ago."""
    from bot.data.yahoo import YahooDataFetcher
    from bot.data.mock import MockDataFetcher
    from bot.simulation.engine import SimulationEngine
    from bot.strategy.base import build_strategy, STRATEGIES
    from bot.display import print_simulation_report

    cfg = load_config()
    sim_cfg = cfg.get("simulation", {})
    strat_cfg = cfg.get("strategy", {})

    ticker_list = [t.strip().upper() for t in tickers.split(",")] if tickers else cfg.get("tickers", ["AAPL", "MSFT", "GOOGL"])
    lag_days = lag if lag is not None else sim_cfg.get("lag_days", 30)
    initial_shares = shares if shares is not None else sim_cfg.get("initial_shares", 10)
    initial_cash = cash if cash is not None else sim_cfg.get("initial_cash", 10_000.0)
    strategy_name = strategy or strat_cfg.get("name", "sma_crossover")
    data_interval = interval or sim_cfg.get("interval", "1d")

    fetcher = MockDataFetcher() if mock else YahooDataFetcher()
    data_source = "synthetic (mock)" if mock else "Yahoo Finance"

    console.print(f"[bold blue]Simulation[/bold blue]")
    console.print(f"  Tickers   : {', '.join(ticker_list)}")
    console.print(f"  Lag       : {lag_days} days")
    console.print(f"  Shares    : {initial_shares} per ticker")
    console.print(f"  Cash      : ${initial_cash:,.0f}")
    console.print(f"  Strategy  : {strategy_name}")
    console.print(f"  Interval  : {data_interval}")
    console.print(f"  Data      : {data_source}")
    console.print()

    # Build strategy with config kwargs (excluding 'name')
    strat_kwargs = {k: v for k, v in strat_cfg.items() if k != "name"}
    strat = build_strategy(strategy_name, **strat_kwargs)

    engine = SimulationEngine(
        tickers=ticker_list,
        strategy=strat,
        lag_days=lag_days,
        initial_shares=initial_shares,
        initial_cash=initial_cash,
        interval=data_interval,
        trade_shares=trade_shares,
        fetcher=fetcher,
    )

    with console.status("[cyan]Fetching market data and running simulation...[/cyan]"):
        result = engine.run()

    print_simulation_report(result)

    if plot:
        _plot_simulation(result)


@cli.command()
@click.option("--broker", default=None, help="Broker: alpaca | ibkr (default: config)")
@click.option("--paper", is_flag=True, default=None, help="Force paper trading mode")
@click.option("--tickers", "-t", default=None, help="Comma-separated tickers, e.g. AAPL,MSFT")
@click.option("--strategy", "-s", default=None, help="Strategy name")
@click.option("--interval", default="1h", help="Check interval: 1m | 5m | 15m | 1h | 1d")
@click.option("--dry-run", is_flag=True, help="Print signals but do not place orders")
def live(
    broker: Optional[str],
    paper: Optional[bool],
    tickers: Optional[str],
    strategy: Optional[str],
    interval: str,
    dry_run: bool,
) -> None:
    """Connect to your broker and run the strategy live."""
    from bot.data.yahoo import YahooDataFetcher
    from bot.strategy.base import build_strategy, Signal
    from bot.broker.base import Order
    from bot.display import print_live_status, console

    cfg = load_config()
    broker_cfg = cfg.get("broker", {})
    strat_cfg = cfg.get("strategy", {})

    broker_name = broker or broker_cfg.get("name", "alpaca")
    use_paper = paper if paper is not None else broker_cfg.get("paper", True)
    ticker_list = [t.strip().upper() for t in tickers.split(",")] if tickers else cfg.get("tickers", ["AAPL", "MSFT"])
    strategy_name = strategy or strat_cfg.get("name", "sma_crossover")

    mode_label = "[yellow]PAPER[/yellow]" if use_paper else "[red]LIVE[/red]"
    console.print(f"[bold green]Live Trading[/bold green] — mode: {mode_label}")
    if dry_run:
        console.print("[yellow]DRY RUN: signals will be printed but no orders placed.[/yellow]")
    console.print(f"  Broker   : {broker_name}")
    console.print(f"  Tickers  : {', '.join(ticker_list)}")
    console.print(f"  Strategy : {strategy_name}")
    console.print()

    strat_kwargs = {k: v for k, v in strat_cfg.items() if k != "name"}
    strat = build_strategy(strategy_name, **strat_kwargs)
    fetcher = YahooDataFetcher()

    # Connect broker
    broker_obj = _connect_broker(broker_name, cfg, use_paper)
    if broker_obj is None:
        return

    positions = broker_obj.get_positions()
    cash = broker_obj.get_cash()
    portfolio_value = broker_obj.get_portfolio_value()
    print_live_status(positions, cash, portfolio_value)

    console.print("[dim]Press Ctrl+C to stop.[/dim]\n")

    from datetime import timedelta
    interval_seconds = _interval_to_seconds(interval)

    try:
        while True:
            now = datetime.now()
            console.print(f"[dim]{now.strftime('%H:%M:%S')}[/dim] Checking signals...")

            for ticker in ticker_list:
                start = now - timedelta(days=200)
                data = fetcher.get_history(ticker, start=start, end=now, interval="1d")
                if data.empty:
                    continue
                signal = strat.generate_signal(data, ticker)

                if signal == Signal.HOLD:
                    continue

                price = fetcher.get_current_price(ticker) or float(data["Close"].iloc[-1])
                console.print(
                    f"  [bold]{ticker}[/bold] → "
                    f"[{'green' if signal == Signal.BUY else 'red'}]{signal.value}[/] "
                    f"@ ${price:.2f}"
                )

                if not dry_run:
                    order = Order(
                        ticker=ticker,
                        side="buy" if signal == Signal.BUY else "sell",
                        shares=1,
                        order_type="market",
                    )
                    try:
                        order = broker_obj.place_order(order)
                        console.print(f"    Order placed: {order.order_id} ({order.status})")
                    except Exception as exc:
                        console.print(f"    [red]Order failed: {exc}[/red]")

            time.sleep(interval_seconds)

    except KeyboardInterrupt:
        console.print("\n[bold]Stopped.[/bold]")


@cli.command()
@click.option("--tickers", "-t", default=None, help="Comma-separated tickers, e.g. AAPL,MSFT")
def prices(tickers: Optional[str]) -> None:
    """Show current prices for your tickers."""
    from bot.data.yahoo import YahooDataFetcher
    from rich.table import Table
    from rich import box as rbox

    cfg = load_config()
    ticker_list = [t.strip().upper() for t in tickers.split(",")] if tickers else cfg.get("tickers", ["AAPL"])

    fetcher = YahooDataFetcher()
    with console.status("[cyan]Fetching prices...[/cyan]"):
        price_map = fetcher.get_current_prices(ticker_list)

    table = Table(title="Current Prices", box=rbox.ROUNDED)
    table.add_column("Ticker", style="bold")
    table.add_column("Price", justify="right")

    for t in ticker_list:
        p = price_map.get(t)
        table.add_row(t, f"${p:.2f}" if p else "N/A")

    console.print(table)


@cli.command()
def strategies() -> None:
    """List available trading strategies."""
    from bot.strategy.base import STRATEGIES

    console.print("[bold]Available Strategies[/bold]\n")
    descriptions = {
        "sma_crossover": "Golden/death cross on two SMAs (default short=20, long=50)",
        "rsi":           "RSI overbought/oversold signals (default period=14)",
        "sfcp":          "Shannon–Fisher Causality Plane (Fernandes et al. 2025) — BUY on high entropy, SELL on low",
        "custom":        "Your formula — edit bot/strategy/base.py → CustomStrategy",
    }
    for name, cls in STRATEGIES.items():
        console.print(f"  [cyan]{name}[/cyan]  —  {descriptions.get(name, '')}")
    console.print()
    console.print("Set strategy in [bold]config.yaml[/bold] under [bold]strategy.name[/bold]")
    console.print("or pass [bold]-s <name>[/bold] to any command.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _connect_broker(name: str, cfg: dict, paper: bool):
    if name == "alpaca":
        try:
            from bot.broker.alpaca_broker import AlpacaBroker
            alpaca_cfg = cfg.get("alpaca", {})
            return AlpacaBroker(
                api_key=os.environ.get("ALPACA_API_KEY") or alpaca_cfg.get("api_key"),
                secret_key=os.environ.get("ALPACA_SECRET_KEY") or alpaca_cfg.get("secret_key"),
                paper=paper,
            )
        except Exception as exc:
            console.print(f"[red]Failed to connect to Alpaca: {exc}[/red]")
            return None

    if name == "ibkr":
        try:
            from bot.broker.ibkr_broker import IBKRBroker
            ibkr_cfg = cfg.get("ibkr", {})
            return IBKRBroker(
                host=ibkr_cfg.get("host", "127.0.0.1"),
                port=ibkr_cfg.get("port", 7497),
                client_id=ibkr_cfg.get("client_id", 1),
            )
        except Exception as exc:
            console.print(f"[red]Failed to connect to IBKR: {exc}[/red]")
            return None

    console.print(f"[red]Unknown broker '{name}'. Use: alpaca | ibkr[/red]")
    return None


def _interval_to_seconds(interval: str) -> int:
    mapping = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "1d": 86400}
    return mapping.get(interval, 3600)


def _plot_simulation(result) -> None:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        df = result.as_dataframe()
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(df["date"], df["total_value"], label="Strategy", color="royalblue", linewidth=2)
        ax.axhline(result.initial_portfolio_value, color="gray", linestyle="--", label="Initial Value")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.xticks(rotation=45)
        ax.set_title(f"Portfolio Value — {result.lag_days}-day Simulation")
        ax.set_xlabel("Date")
        ax.set_ylabel("Portfolio Value ($)")
        ax.legend()
        plt.tight_layout()
        plt.show()
    except ImportError:
        console.print("[yellow]Install matplotlib to use --plot: pip install matplotlib[/yellow]")


if __name__ == "__main__":
    cli()
