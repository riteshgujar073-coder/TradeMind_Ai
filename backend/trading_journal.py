"""
Trading Journal & Performance Analytics Module for TradeMind AI.
Manages trade log persistence via SQLite and computes win rate, total/avg P&L,
profit factor, and structured insights for AI mistake analysis.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import database as db


def record_trade(
    symbol: str,
    company_name: str,
    side: str,
    entry_price: float,
    exit_price: float | None,
    quantity: float,
    stop_loss: float | None,
    target_price: float | None,
    trade_date: str,
    exit_date: str | None = None,
    strategy: str = "",
    notes: str = "",
) -> int:
    return db.add_journal_entry(
        symbol=symbol,
        company_name=company_name,
        side=side,
        entry_price=entry_price,
        exit_price=exit_price,
        quantity=quantity,
        stop_loss=stop_loss,
        target_price=target_price,
        trade_date=trade_date,
        exit_date=exit_date,
        strategy=strategy,
        notes=notes,
    )


def remove_trade(entry_id: int) -> None:
    db.delete_journal_entry(entry_id)


def get_journal_analytics() -> dict[str, Any]:
    """Compute journal metrics across all recorded trades."""
    entries = db.get_journal_entries()
    if not entries:
        return {
            "df": pd.DataFrame(),
            "total_trades": 0,
            "closed_trades": 0,
            "open_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate_pct": 0.0,
            "total_pnl": 0.0,
            "avg_pnl": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "profit_factor": None,
            "trades_without_sl": 0,
        }

    df = pd.DataFrame(entries)
    closed_df = df[df["status"] == "CLOSED"].copy()
    open_df = df[df["status"] == "OPEN"].copy()

    total_trades = len(df)
    closed_count = len(closed_df)
    open_count = len(open_df)

    trades_without_sl = int(df["stop_loss"].isna().sum() + (df["stop_loss"] == 0).sum())

    if closed_count == 0:
        return {
            "df": df,
            "total_trades": total_trades,
            "closed_trades": 0,
            "open_trades": open_count,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate_pct": 0.0,
            "total_pnl": 0.0,
            "avg_pnl": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "profit_factor": None,
            "trades_without_sl": trades_without_sl,
        }

    pnls = closed_df["pnl"].astype(float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]

    win_count = int(len(wins))
    loss_count = int(len(losses))
    win_rate = (win_count / closed_count) * 100.0
    total_pnl = float(pnls.sum())
    avg_pnl = float(pnls.mean())
    avg_win = float(wins.mean()) if win_count > 0 else 0.0
    avg_loss = float(losses.mean()) if loss_count > 0 else 0.0

    gross_profit = float(wins.sum()) if win_count > 0 else 0.0
    gross_loss = abs(float(losses.sum())) if loss_count > 0 else 0.0
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else None

    return {
        "df": df,
        "total_trades": total_trades,
        "closed_trades": closed_count,
        "open_trades": open_count,
        "winning_trades": win_count,
        "losing_trades": loss_count,
        "win_rate_pct": round(win_rate, 2),
        "total_pnl": round(total_pnl, 2),
        "avg_pnl": round(avg_pnl, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "profit_factor": profit_factor,
        "trades_without_sl": trades_without_sl,
    }

