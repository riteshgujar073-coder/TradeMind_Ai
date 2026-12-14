"""
Portfolio Management business logic for TradeMind AI.
Calculates live/latest valuations, unrealized P&L, percentage returns, and portfolio allocation
on top of SQLite persistence.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import database as db
from market_data import get_stock_quote_and_info, normalize_indian_symbol


def add_buy_position(
    symbol: str,
    company_name: str,
    quantity: float,
    price: float,
    exchange: str = "NSE",
    fees: float = 0.0,
    tx_date: str | None = None,
    notes: str = "",
) -> None:
    norm = normalize_indian_symbol(symbol)
    db.upsert_portfolio_buy(
        symbol=norm,
        company_name=company_name,
        quantity=quantity,
        price=price,
        exchange=exchange,
        fees=fees,
        tx_date=tx_date,
        notes=notes,
    )


def sell_position(
    symbol: str,
    quantity: float,
    price: float,
    fees: float = 0.0,
    tx_date: str | None = None,
    notes: str = "",
) -> None:
    norm = normalize_indian_symbol(symbol)
    db.record_portfolio_sell(
        symbol=norm,
        quantity=quantity,
        price=price,
        fees=fees,
        tx_date=tx_date,
        notes=notes,
    )


def evaluate_portfolio(demo_mode: bool = False) -> dict[str, Any]:
    """
    Load all portfolio holdings from SQLite, fetch latest available prices,
    and calculate unrealized P&L, percentage returns, and allocation weights.
    """
    holdings = db.get_portfolio_holdings()
    if not holdings:
        return {
            "holdings_df": pd.DataFrame(),
            "total_invested": 0.0,
            "total_current_value": 0.0,
            "total_unrealized_pnl": 0.0,
            "total_return_pct": 0.0,
            "priced_count": 0,
            "missing_prices": [],
        }

    rows: list[dict[str, Any]] = []
    total_invested = 0.0
    total_current = 0.0
    priced_count = 0
    missing_prices: list[str] = []

    for h in holdings:
        sym = h["symbol"]
        qty = float(h["quantity"])
        avg_buy = float(h["avg_buy_price"])
        invested = qty * avg_buy
        total_invested += invested

        quote = get_stock_quote_and_info(sym, demo_mode=demo_mode)
        latest = quote.get("latest_price")
        if latest is not None:
            current_val = qty * float(latest)
            unrealized = current_val - invested
            ret_pct = (unrealized / invested) * 100.0 if invested > 0 else 0.0
            total_current += current_val
            priced_count += 1
            price_ts = quote.get("data_timestamp", "N/A")
        else:
            # Do not fabricate price; carry invested cost in current value only as N/A note
            current_val = invested
            unrealized = 0.0
            ret_pct = 0.0
            total_current += invested
            missing_prices.append(sym)
            price_ts = "Unavailable"

        rows.append({
            "Symbol": sym,
            "Company": h["company_name"],
            "Exchange": h["exchange"],
            "Quantity": round(qty, 4),
            "Avg Buy (₹)": round(avg_buy, 2),
            "Latest Price (₹)": round(float(latest), 2) if latest is not None else None,
            "Invested (₹)": round(invested, 2),
            "Current Value (₹)": round(current_val, 2),
            "Unrealized P&L (₹)": round(unrealized, 2),
            "Return (%)": round(ret_pct, 2),
            "Price Timestamp": price_ts,
        })

    df = pd.DataFrame(rows)
    if total_current > 0 and not df.empty:
        df["Allocation (%)"] = ((df["Current Value (₹)"] / total_current) * 100.0).round(2)
    else:
        df["Allocation (%)"] = 0.0

    total_pnl = total_current - total_invested
    total_ret = (total_pnl / total_invested) * 100.0 if total_invested > 0 else 0.0

    return {
        "holdings_df": df,
        "total_invested": round(total_invested, 2),
        "total_current_value": round(total_current, 2),
        "total_unrealized_pnl": round(total_pnl, 2),
        "total_return_pct": round(total_ret, 2),
        "priced_count": priced_count,
        "missing_prices": missing_prices,
    }

