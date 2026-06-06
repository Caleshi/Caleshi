"""Rich terminal display helpers."""

from __future__ import annotations

from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from rich.text import Text

from bot.simulation.engine import SimulationResult

console = Console()


def _color(value: float) -> str:
    return "green" if value >= 0 else "red"


def _pct(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.2f}%"


def _money(value: float) -> str:
    return f"${value:,.2f}"


def print_simulation_report(result: SimulationResult) -> None:
    console.print()
    console.print(Panel(
        f"[bold]Simulation Report[/bold]\n"
        f"Period: [cyan]{result.start_date.strftime('%Y-%m-%d')}[/cyan] → "
        f"[cyan]{result.end_date.strftime('%Y-%m-%d')}[/cyan]  "
        f"([yellow]{result.lag_days} days[/yellow])",
        border_style="blue",
    ))

    # --- Summary table ---
    summary = Table(box=box.ROUNDED, show_header=True, header_style="bold cyan")
    summary.add_column("Metric", style="bold")
    summary.add_column("Value", justify="right")

    iv = result.initial_portfolio_value
    fv = result.final_portfolio_value
    bh = result.buy_and_hold_value
    pnl = result.pnl
    pnl_pct = result.pnl_pct
    bh_pct = result.buy_hold_pnl_pct
    sr = result.sharpe_ratio

    summary.add_row("Initial Portfolio Value", _money(iv))
    summary.add_row(
        "Final Portfolio Value",
        Text(_money(fv), style=_color(pnl)),
    )
    summary.add_row(
        "Strategy P&L",
        Text(f"{_money(pnl)} ({_pct(pnl_pct)})", style=_color(pnl)),
    )
    summary.add_row(
        "Buy & Hold P&L",
        Text(_pct(bh_pct), style=_color(bh_pct)),
    )
    alpha = pnl_pct - bh_pct
    summary.add_row(
        "Alpha vs Buy & Hold",
        Text(_pct(alpha), style=_color(alpha)),
    )
    summary.add_row("Sharpe Ratio (annualised)", f"{sr:.3f}")
    summary.add_row("Total Trades", str(len(result.trade_history())))
    summary.add_row("Cash Remaining", _money(result.portfolio.cash))

    console.print(summary)
    console.print()

    # --- Per-ticker table ---
    ticker_table = Table(
        title="Per-Ticker Summary",
        box=box.SIMPLE_HEAVY,
        show_header=True,
        header_style="bold magenta",
    )
    ticker_table.add_column("Ticker")
    ticker_table.add_column("Start Price", justify="right")
    ticker_table.add_column("End Price", justify="right")
    ticker_table.add_column("Price Δ", justify="right")
    ticker_table.add_column("Shares Held", justify="right")
    ticker_table.add_column("Current Value", justify="right")

    for t, info in result.per_ticker_pnl().items():
        pct = info["price_change_pct"]
        ticker_table.add_row(
            f"[bold]{t}[/bold]",
            _money(info["start_price"]),
            _money(info["end_price"]),
            Text(_pct(pct), style=_color(pct)),
            str(info["shares_held"]),
            _money(info["current_value"]),
        )

    console.print(ticker_table)
    console.print()

    # --- Trade history ---
    trades = result.trade_history()
    if trades:
        trade_table = Table(
            title=f"Trade History ({len(trades)} trades)",
            box=box.SIMPLE,
            show_header=True,
            header_style="bold yellow",
        )
        trade_table.add_column("Date")
        trade_table.add_column("Ticker")
        trade_table.add_column("Action")
        trade_table.add_column("Shares", justify="right")
        trade_table.add_column("Price", justify="right")
        trade_table.add_column("Value", justify="right")

        for tr in trades[-50:]:  # cap at last 50 trades for readability
            date_str = tr.date.strftime("%Y-%m-%d") if isinstance(tr.date, datetime) else str(tr.date)
            color = "green" if tr.action == "BUY" else "red"
            trade_table.add_row(
                date_str,
                tr.ticker,
                Text(tr.action, style=color),
                str(tr.shares),
                _money(tr.price),
                _money(tr.value),
            )

        if len(trades) > 50:
            console.print(f"[dim](showing last 50 of {len(trades)} trades)[/dim]")
        console.print(trade_table)
    else:
        console.print("[dim]No trades executed during simulation.[/dim]")

    console.print()


def print_live_status(positions: dict[str, float], cash: float, portfolio_value: float) -> None:
    console.print(Panel("[bold green]Live Account Status[/bold green]", border_style="green"))

    table = Table(box=box.ROUNDED)
    table.add_column("Ticker", style="bold")
    table.add_column("Shares", justify="right")

    for ticker, shares in positions.items():
        table.add_row(ticker, f"{shares:.4f}")

    console.print(table)
    console.print(f"Cash: [cyan]{_money(cash)}[/cyan]")
    console.print(f"Total Portfolio Value: [bold cyan]{_money(portfolio_value)}[/bold cyan]")
    console.print()
