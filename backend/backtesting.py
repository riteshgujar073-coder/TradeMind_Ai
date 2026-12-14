"""
Historical Strategy Backtesting Module for TradeMind AI.
Evaluates rule-based strategies against historical OHLCV data and benchmarks against Buy-and-Hold.
Clearly notes that historical performance does not guarantee future results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from technical_analysis import add_all_indicators

BACKTEST_DISCLAIMER = (
    "Historical Simulation Disclaimer: Backtest results reflect simulated execution on past price data "
    "with simplified assumptions (closing-price fills, optional transaction cost %). Past performance "
    "does NOT guarantee future returns."
)

AVAILABLE_STRATEGIES = {
    "EMA 20 / EMA 50 Crossover": "Buys when EMA 20 crosses above EMA 50; exits when EMA 20 crosses below EMA 50.",
    "RSI Mean Reversion (30 / 70)": "Buys when RSI(14) crosses back above 30 (oversold recovery); exits when RSI exceeds 70.",
    "MACD Signal Crossover": "Buys when MACD crosses above Signal line; exits when MACD crosses below Signal line.",
    "Bollinger Band Mean Reversion": "Buys when price closes below Lower Bollinger Band; exits when price reaches Mid/Upper Band.",
}


@dataclass
class BacktestResult:
    symbol: str
    strategy_name: str
    start_date: str
    end_date: str
    initial_capital: float
    final_capital: float
    strategy_return_pct: float
    benchmark_return_pct: float
    alpha_pct: float
    max_drawdown_pct: float
    benchmark_max_drawdown_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    signals_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    trades_log: list[dict[str, Any]] = field(default_factory=list)
    is_valid: bool = True
    error_message: str = ""
    disclaimer: str = BACKTEST_DISCLAIMER


def _max_drawdown(equity_series: pd.Series) -> float:
    if equity_series.empty:
        return 0.0
    rolling_max = equity_series.cummax()
    drawdown = (equity_series - rolling_max) / rolling_max.replace(0.0, np.nan)
    return round(float(drawdown.min() * 100.0), 2) if pd.notna(drawdown.min()) else 0.0


def run_backtest(
    df: pd.DataFrame,
    symbol: str,
    strategy_name: str,
    initial_capital: float = 100000.0,
    cost_per_side_pct: float = 0.001,
) -> BacktestResult:
    """
    Run a long-only historical backtest on an OHLCV DataFrame.
    """
    if df is None or df.empty or len(df) < 35:
        return BacktestResult(
            symbol=symbol,
            strategy_name=strategy_name,
            start_date="",
            end_date="",
            initial_capital=initial_capital,
            final_capital=initial_capital,
            strategy_return_pct=0.0,
            benchmark_return_pct=0.0,
            alpha_pct=0.0,
            max_drawdown_pct=0.0,
            benchmark_max_drawdown_pct=0.0,
            total_trades=0,
            winning_trades=0,
            losing_trades=0,
            win_rate_pct=0.0,
            is_valid=False,
            error_message="Insufficient historical bars (need at least 35 trading bars) to run backtest.",
        )

    data = add_all_indicators(df).copy()
    data = data.dropna(subset=["Close"]).copy()

    # Generate boolean buy/sell trigger series
    buy_signal = pd.Series(False, index=data.index)
    sell_signal = pd.Series(False, index=data.index)

    if strategy_name == "EMA 20 / EMA 50 Crossover":
        prev_ema20 = data["EMA_20"].shift(1)
        prev_ema50 = data["EMA_50"].shift(1)
        buy_signal = (prev_ema20 <= prev_ema50) & (data["EMA_20"] > data["EMA_50"])
        sell_signal = (prev_ema20 >= prev_ema50) & (data["EMA_20"] < data["EMA_50"])

    elif strategy_name == "RSI Mean Reversion (30 / 70)":
        prev_rsi = data["RSI_14"].shift(1)
        buy_signal = (prev_rsi <= 30) & (data["RSI_14"] > 30)
        sell_signal = (prev_rsi < 70) & (data["RSI_14"] >= 70)

    elif strategy_name == "MACD Signal Crossover":
        prev_macd = data["MACD"].shift(1)
        prev_sig = data["MACD_Signal"].shift(1)
        buy_signal = (prev_macd <= prev_sig) & (data["MACD"] > data["MACD_Signal"])
        sell_signal = (prev_macd >= prev_sig) & (data["MACD"] < data["MACD_Signal"])

    elif strategy_name == "Bollinger Band Mean Reversion":
        buy_signal = data["Close"] < data["BB_Lower"]
        sell_signal = data["Close"] >= data["BB_Mid"]

    else:
        return BacktestResult(
            symbol=symbol,
            strategy_name=strategy_name,
            start_date="",
            end_date="",
            initial_capital=initial_capital,
            final_capital=initial_capital,
            strategy_return_pct=0.0,
            benchmark_return_pct=0.0,
            alpha_pct=0.0,
            max_drawdown_pct=0.0,
            benchmark_max_drawdown_pct=0.0,
            total_trades=0,
            winning_trades=0,
            losing_trades=0,
            win_rate_pct=0.0,
            is_valid=False,
            error_message=f"Unknown strategy: {strategy_name}",
        )

    cash = float(initial_capital)
    shares = 0.0
    entry_price = 0.0
    entry_date = ""
    entry_cost = 0.0

    equity_values: list[float] = []
    signal_rows: list[dict[str, Any]] = []
    trades_log: list[dict[str, Any]] = []

    for idx, row in data.iterrows():
        price = float(row["Close"])
        date_str = pd.Timestamp(idx).strftime("%Y-%m-%d")

        if shares == 0.0 and bool(buy_signal.loc[idx]):
            # Enter long position using all cash minus transaction cost
            gross_invest = cash / (1.0 + cost_per_side_pct)
            shares = gross_invest / price
            entry_cost = cash - gross_invest
            cash = 0.0
            entry_price = price
            entry_date = date_str
            signal_rows.append({"Date": idx, "Price": price, "Action": "BUY"})

        elif shares > 0.0 and bool(sell_signal.loc[idx]):
            gross_proceeds = shares * price
            exit_cost = gross_proceeds * cost_per_side_pct
            net_proceeds = gross_proceeds - exit_cost
            trade_pnl = net_proceeds - (shares * entry_price + entry_cost)
            trade_pnl_pct = ((price - entry_price) / entry_price) * 100.0
            trades_log.append(
                {
                    "Entry Date": entry_date,
                    "Exit Date": date_str,
                    "Entry Price": round(entry_price, 2),
                    "Exit Price": round(price, 2),
                    "Quantity": round(shares, 2),
                    "Net PnL (₹)": round(trade_pnl, 2),
                    "Return (%)": round(trade_pnl_pct, 2),
                    "Status": "Closed",
                }
            )
            cash = net_proceeds
            shares = 0.0
            signal_rows.append({"Date": idx, "Price": price, "Action": "SELL"})

        equity = cash + (shares * price)
        equity_values.append(equity)

    # Mark open trade at end of period without forcing artificial exit in closed trades stats,
    # while still reflecting mark-to-market equity in final_capital.
    final_price = float(data["Close"].iloc[-1])
    final_capital = cash + (shares * final_price)
    if shares > 0.0:
        open_pnl = (shares * final_price) - (shares * entry_price + entry_cost)
        open_pct = ((final_price - entry_price) / entry_price) * 100.0
        trades_log.append(
            {
                "Entry Date": entry_date,
                "Exit Date": pd.Timestamp(data.index[-1]).strftime("%Y-%m-%d") + " (Open)",
                "Entry Price": round(entry_price, 2),
                "Exit Price": round(final_price, 2),
                "Quantity": round(shares, 2),
                "Net PnL (₹)": round(open_pnl, 2),
                "Return (%)": round(open_pct, 2),
                "Status": "Open MTM",
            }
        )

    first_price = float(data["Close"].iloc[0])
    benchmark_curve = (data["Close"] / first_price) * initial_capital

    equity_df = pd.DataFrame(
        {
            "Strategy Equity": equity_values,
            "Buy & Hold Benchmark": benchmark_curve.values,
        },
        index=data.index,
    )

    strategy_return = ((final_capital - initial_capital) / initial_capital) * 100.0
    benchmark_return = ((final_price - first_price) / first_price) * 100.0
    alpha = strategy_return - benchmark_return

    closed_trades = [t for t in trades_log if t["Status"] == "Closed"]
    eval_trades = closed_trades if closed_trades else trades_log
    winning = sum(1 for t in eval_trades if t["Net PnL (₹)"] > 0)
    losing = sum(1 for t in eval_trades if t["Net PnL (₹)"] <= 0)
    total_eval = len(eval_trades)
    win_rate = (winning / total_eval) * 100.0 if total_eval > 0 else 0.0

    signals_df = pd.DataFrame(signal_rows)

    return BacktestResult(
        symbol=symbol,
        strategy_name=strategy_name,
        start_date=pd.Timestamp(data.index[0]).strftime("%Y-%m-%d"),
        end_date=pd.Timestamp(data.index[-1]).strftime("%Y-%m-%d"),
        initial_capital=round(initial_capital, 2),
        final_capital=round(final_capital, 2),
        strategy_return_pct=round(strategy_return, 2),
        benchmark_return_pct=round(benchmark_return, 2),
        alpha_pct=round(alpha, 2),
        max_drawdown_pct=_max_drawdown(equity_df["Strategy Equity"]),
        benchmark_max_drawdown_pct=_max_drawdown(equity_df["Buy & Hold Benchmark"]),
        total_trades=len(trades_log),
        winning_trades=winning,
        losing_trades=losing,
        win_rate_pct=round(win_rate, 2),
        equity_curve=equity_df,
        signals_df=signals_df,
        trades_log=trades_log,
        is_valid=True,
    )

