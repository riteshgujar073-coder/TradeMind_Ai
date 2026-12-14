"""
AI Risk Management System for TradeMind AI.
Calculates position sizing, max risk amount, risk-to-reward ratio, daily loss limits,
Indian market statutory transaction costs, lot-size constraints, and risk warnings.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import INDIAN_CHARGES_SCHEDULE


@dataclass
class RiskCalculationResult:
    capital: float
    risk_pct: float
    max_risk_amount: float
    entry_price: float
    stop_loss_price: float
    target_price: float | None
    side: str
    risk_per_share: float
    raw_quantity: int
    lot_size: int
    recommended_quantity: int
    recommended_lots: int
    position_value: float
    capital_utilization_pct: float
    actual_risk_amount: float
    actual_risk_pct: float
    potential_profit_gross: float | None
    estimated_charges: float
    potential_profit_net: float | None
    risk_reward_ratio: float | None
    daily_loss_limit_amount: float
    max_trades_before_daily_limit: int
    warnings: list[str] = field(default_factory=list)
    is_valid: bool = True
    error_message: str = ""


def estimate_indian_transaction_costs(
    buy_value: float,
    sell_value: float,
    trade_segment: str = "Equity Delivery (CNC)",
) -> dict[str, float]:
    """
    Estimate approximate Indian NSE equity statutory and brokerage costs.
    Uses standard indicative NSE cash delivery/intraday schedules.
    """
    schedule = INDIAN_CHARGES_SCHEDULE.get(
        trade_segment, INDIAN_CHARGES_SCHEDULE["Equity Delivery (CNC)"]
    )
    turnover = buy_value + sell_value
    brokerage = 0.0
    if schedule["brokerage_pct"] > 0:
        cap = schedule.get("brokerage_cap", float("inf"))
        buy_brok = min(buy_value * schedule["brokerage_pct"], cap)
        sell_brok = min(sell_value * schedule["brokerage_pct"], cap)
        brokerage = buy_brok + sell_brok

    if trade_segment == "Equity Delivery (CNC)":
        stt = turnover * schedule["stt_pct"]
    else:
        # Intraday STT applies only on sell side
        stt = sell_value * schedule["stt_pct"]

    exchange_txn = turnover * schedule["exchange_txn_pct"]
    sebi = turnover * schedule["sebi_pct"]
    stamp_duty = buy_value * schedule["stamp_duty_buy_pct"]
    gst = (brokerage + exchange_txn) * schedule["gst_on_brokerage_txn"]
    total = brokerage + stt + exchange_txn + sebi + stamp_duty + gst

    return {
        "brokerage": round(brokerage, 2),
        "stt": round(stt, 2),
        "exchange_txn": round(exchange_txn, 2),
        "sebi": round(sebi, 2),
        "stamp_duty": round(stamp_duty, 2),
        "gst": round(gst, 2),
        "total_charges": round(total, 2),
    }


def calculate_position_risk(
    capital: float,
    risk_pct: float,
    entry_price: float,
    stop_loss_price: float,
    target_price: float | None = None,
    side: str = "LONG",
    lot_size: int = 1,
    daily_loss_limit_pct: float = 3.0,
    trade_segment: str = "Equity Delivery (CNC)",
    allow_leverage: bool = False,
) -> RiskCalculationResult:
    """
    Calculate position size, risk metrics, estimated Indian market charges, and safety warnings.
    """
    warnings: list[str] = []
    side = side.upper()
    lot_size = max(1, int(lot_size))

    if capital <= 0:
        return RiskCalculationResult(
            capital=capital, risk_pct=risk_pct, max_risk_amount=0.0,
            entry_price=entry_price, stop_loss_price=stop_loss_price, target_price=target_price,
            side=side, risk_per_share=0.0, raw_quantity=0, lot_size=lot_size,
            recommended_quantity=0, recommended_lots=0, position_value=0.0,
            capital_utilization_pct=0.0, actual_risk_amount=0.0, actual_risk_pct=0.0,
            potential_profit_gross=None, estimated_charges=0.0, potential_profit_net=None,
            risk_reward_ratio=None, daily_loss_limit_amount=0.0, max_trades_before_daily_limit=0,
            is_valid=False, error_message="Trading capital must be greater than zero.",
        )

    if entry_price <= 0 or stop_loss_price <= 0:
        return RiskCalculationResult(
            capital=capital, risk_pct=risk_pct, max_risk_amount=0.0,
            entry_price=entry_price, stop_loss_price=stop_loss_price, target_price=target_price,
            side=side, risk_per_share=0.0, raw_quantity=0, lot_size=lot_size,
            recommended_quantity=0, recommended_lots=0, position_value=0.0,
            capital_utilization_pct=0.0, actual_risk_amount=0.0, actual_risk_pct=0.0,
            potential_profit_gross=None, estimated_charges=0.0, potential_profit_net=None,
            risk_reward_ratio=None, daily_loss_limit_amount=0.0, max_trades_before_daily_limit=0,
            is_valid=False, error_message="Entry price and stop-loss price must be positive.",
        )

    if side == "LONG" and stop_loss_price >= entry_price:
        return RiskCalculationResult(
            capital=capital, risk_pct=risk_pct, max_risk_amount=0.0,
            entry_price=entry_price, stop_loss_price=stop_loss_price, target_price=target_price,
            side=side, risk_per_share=0.0, raw_quantity=0, lot_size=lot_size,
            recommended_quantity=0, recommended_lots=0, position_value=0.0,
            capital_utilization_pct=0.0, actual_risk_amount=0.0, actual_risk_pct=0.0,
            potential_profit_gross=None, estimated_charges=0.0, potential_profit_net=None,
            risk_reward_ratio=None, daily_loss_limit_amount=0.0, max_trades_before_daily_limit=0,
            is_valid=False, error_message="For a LONG trade, stop-loss must be strictly below entry price.",
        )

    if side == "SHORT" and stop_loss_price <= entry_price:
        return RiskCalculationResult(
            capital=capital, risk_pct=risk_pct, max_risk_amount=0.0,
            entry_price=entry_price, stop_loss_price=stop_loss_price, target_price=target_price,
            side=side, risk_per_share=0.0, raw_quantity=0, lot_size=lot_size,
            recommended_quantity=0, recommended_lots=0, position_value=0.0,
            capital_utilization_pct=0.0, actual_risk_amount=0.0, actual_risk_pct=0.0,
            potential_profit_gross=None, estimated_charges=0.0, potential_profit_net=None,
            risk_reward_ratio=None, daily_loss_limit_amount=0.0, max_trades_before_daily_limit=0,
            is_valid=False, error_message="For a SHORT trade, stop-loss must be strictly above entry price.",
        )

    if side == "SHORT" and trade_segment == "Equity Delivery (CNC)":
        warnings.append(
            "SEBI/NSE Equity Cash Delivery does not permit overnight short selling for retail traders; "
            "shorting stocks in cash segment is restricted to Intraday (MIS) or F&O."
        )

    max_risk_amount = capital * (risk_pct / 100.0)
    risk_per_share = abs(entry_price - stop_loss_price)
    stop_distance_pct = (risk_per_share / entry_price) * 100.0

    raw_quantity = int(max_risk_amount // risk_per_share)

    # Cap by available capital unless intraday margin/leverage explicitly acknowledged
    max_affordable_qty = int(capital // entry_price)
    if not allow_leverage and raw_quantity > max_affordable_qty:
        warnings.append(
            f"Risk-based quantity ({raw_quantity} shares) exceeds available cash capital (max {max_affordable_qty} shares). "
            "Quantity capped to available capital."
        )
        capped_qty = max_affordable_qty
    else:
        capped_qty = raw_quantity

    # Apply lot size rounding
    if lot_size > 1:
        recommended_lots = capped_qty // lot_size
        recommended_quantity = recommended_lots * lot_size
        if recommended_quantity == 0:
            warnings.append(
                f"With lot size {lot_size}, minimum 1 lot requires ₹{lot_size * risk_per_share:,.2f} risk "
                f"(and ₹{lot_size * entry_price:,.2f} notional), which exceeds your ₹{max_risk_amount:,.2f} risk budget or capital."
            )
    else:
        recommended_lots = capped_qty
        recommended_quantity = capped_qty

    if recommended_quantity == 0 and lot_size == 1:
        warnings.append(
            f"Max risk (₹{max_risk_amount:,.2f}) is smaller than 1 share's stop-loss risk (₹{risk_per_share:,.2f}) "
            f"or capital cannot afford 1 share (₹{entry_price:,.2f})."
        )

    position_value = recommended_quantity * entry_price
    capital_utilization_pct = (position_value / capital) * 100.0 if capital > 0 else 0.0
    actual_risk_amount = recommended_quantity * risk_per_share
    actual_risk_pct = (actual_risk_amount / capital) * 100.0 if capital > 0 else 0.0

    # Target & R:R
    potential_profit_gross = None
    potential_profit_net = None
    risk_reward_ratio = None

    if target_price is not None and target_price > 0:
        valid_target = (target_price > entry_price) if side == "LONG" else (target_price < entry_price)
        if not valid_target:
            warnings.append(
                "Target price is not on the profitable side of entry price; check your target input."
            )
        else:
            reward_per_share = abs(target_price - entry_price)
            risk_reward_ratio = round(reward_per_share / risk_per_share, 2)
            potential_profit_gross = round(recommended_quantity * reward_per_share, 2)
            if risk_reward_ratio < 1.5:
                warnings.append(
                    f"Risk-to-Reward ratio is 1:{risk_reward_ratio:.2f}. Many disciplined traders prefer at least 1:1.5 or 1:2."
                )

    # Transaction costs
    exit_val_for_cost = (
        recommended_quantity * target_price
        if (target_price and target_price > 0)
        else position_value
    )
    buy_val = position_value if side == "LONG" else exit_val_for_cost
    sell_val = exit_val_for_cost if side == "LONG" else position_value
    charges = estimate_indian_transaction_costs(buy_val, sell_val, trade_segment)
    estimated_charges = charges["total_charges"] if recommended_quantity > 0 else 0.0

    if potential_profit_gross is not None:
        potential_profit_net = round(potential_profit_gross - estimated_charges, 2)
        if potential_profit_net <= 0 and recommended_quantity > 0:
            warnings.append(
                "Estimated statutory charges & brokerage exceed the projected gross profit!"
            )

    # Daily loss limit & risk discipline warnings
    daily_loss_limit_amount = round(capital * (daily_loss_limit_pct / 100.0), 2)
    max_trades_before_daily_limit = (
        int(daily_loss_limit_amount // max(actual_risk_amount, max_risk_amount))
        if max(actual_risk_amount, max_risk_amount) > 0
        else 0
    )

    if risk_pct > 2.0:
        warnings.append(
            f"Risk per trade ({risk_pct:.1f}%) exceeds the commonly recommended 1%–2% capital preservation threshold."
        )
    if stop_distance_pct < 0.4:
        warnings.append(
            f"Stop-loss distance ({stop_distance_pct:.2f}%) is very tight and prone to routine intraday noise."
        )
    if capital_utilization_pct > 100.0:
        warnings.append(
            f"Position value utilizes {capital_utilization_pct:.1f}% of capital (requires intraday leverage/margin, increasing risk)."
        )
    if actual_risk_amount > daily_loss_limit_amount:
        warnings.append(
            f"Single trade risk (₹{actual_risk_amount:,.2f}) exceeds your daily loss limit (₹{daily_loss_limit_amount:,.2f})."
        )

    return RiskCalculationResult(
        capital=round(capital, 2),
        risk_pct=round(risk_pct, 2),
        max_risk_amount=round(max_risk_amount, 2),
        entry_price=round(entry_price, 2),
        stop_loss_price=round(stop_loss_price, 2),
        target_price=round(target_price, 2) if target_price else None,
        side=side,
        risk_per_share=round(risk_per_share, 2),
        raw_quantity=raw_quantity,
        lot_size=lot_size,
        recommended_quantity=recommended_quantity,
        recommended_lots=recommended_lots,
        position_value=round(position_value, 2),
        capital_utilization_pct=round(capital_utilization_pct, 2),
        actual_risk_amount=round(actual_risk_amount, 2),
        actual_risk_pct=round(actual_risk_pct, 2),
        potential_profit_gross=potential_profit_gross,
        estimated_charges=round(estimated_charges, 2),
        potential_profit_net=potential_profit_net,
        risk_reward_ratio=risk_reward_ratio,
        daily_loss_limit_amount=daily_loss_limit_amount,
        max_trades_before_daily_limit=max_trades_before_daily_limit,
        warnings=warnings,
        is_valid=True,
    )

