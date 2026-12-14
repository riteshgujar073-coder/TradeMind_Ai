"""
Price & Indicator Alert System for TradeMind AI.
Evaluates user-configured price and RSI alerts against latest available market data
on user refresh or configured polling interval.
"""

from __future__ import annotations

from typing import Any

import database as db
from market_data import get_company_name, get_stock_history, normalize_indian_symbol
from technical_analysis import compute_rsi

CONDITION_LABELS = {
    "PRICE_ABOVE": "Price crosses above (₹)",
    "PRICE_BELOW": "Price falls below (₹)",
    "RSI_ABOVE": "RSI (14) crosses above",
    "RSI_BELOW": "RSI (14) falls below",
}


def create_alert(
    symbol: str,
    condition_type: str,
    threshold_value: float,
    notes: str = "",
) -> int:
    if condition_type not in CONDITION_LABELS:
        raise ValueError(f"Unsupported alert condition: {condition_type}")
    norm = normalize_indian_symbol(symbol)
    name = get_company_name(norm)
    return db.add_alert(
        symbol=norm,
        company_name=name,
        condition_type=condition_type,
        threshold_value=float(threshold_value),
        notes=notes,
    )


def evaluate_active_alerts(demo_mode: bool = False) -> dict[str, Any]:
    """
    Check all active alerts against the latest available OHLCV & RSI values.
    Does not claim continuous real-time tick streaming unless a live feed is attached.
    """
    active = db.get_alerts(active_only=True)
    newly_triggered: list[dict[str, Any]] = []
    checked_count = 0
    errors: list[str] = []

    # Group by symbol to minimize market data fetches
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for alert in active:
        by_symbol.setdefault(alert["symbol"], []).append(alert)

    for sym, sym_alerts in by_symbol.items():
        hist = get_stock_history(sym, timeframe="3 Months", demo_mode=demo_mode)
        df = hist.get("df")
        if df is None or df.empty:
            errors.append(f"{sym}: {hist.get('error', 'Data unavailable')}")
            continue

        latest_price = float(df["Close"].iloc[-1])
        rsi_series = compute_rsi(df["Close"].astype(float), 14)
        latest_rsi = float(rsi_series.iloc[-1]) if not rsi_series.empty else None

        for alert in sym_alerts:
            checked_count += 1
            cond = alert["condition_type"]
            threshold = float(alert["threshold_value"])
            observed: float | None = None
            is_hit = False

            if cond == "PRICE_ABOVE":
                observed = round(latest_price, 2)
                is_hit = latest_price >= threshold
            elif cond == "PRICE_BELOW":
                observed = round(latest_price, 2)
                is_hit = latest_price <= threshold
            elif cond == "RSI_ABOVE" and latest_rsi is not None:
                observed = round(latest_rsi, 2)
                is_hit = latest_rsi >= threshold
            elif cond == "RSI_BELOW" and latest_rsi is not None:
                observed = round(latest_rsi, 2)
                is_hit = latest_rsi <= threshold

            db.update_alert_status(alert["id"], observed, is_hit)
            if is_hit:
                triggered_copy = dict(alert)
                triggered_copy["observed_value"] = observed
                triggered_copy["data_timestamp"] = hist.get("data_timestamp", "N/A")
                newly_triggered.append(triggered_copy)

    return {
        "checked_count": checked_count,
        "newly_triggered": newly_triggered,
        "all_alerts": db.get_alerts(active_only=False),
        "errors": errors,
    }

