"""
Rule-Based + AI-Explained Buy / Sell Signal Generator for TradeMind AI.
Produces transparent BUY, SELL, HOLD, or WAIT signals only when sufficient data exists.
Never guarantees profits; clearly separates factual market indicators from analytical interpretation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from technical_analysis import TechnicalSummary, add_all_indicators, analyze_technicals

EDUCATIONAL_DISCLAIMER = (
    "Educational Analysis Only — Not Investment Advice: TradeMind AI signals are generated from "
    "rule-based technical calculations and AI commentary on historical/delayed market data. "
    "They do not guarantee future price performance or profits. Consult a SEBI-registered financial "
    "advisor before making live investment decisions."
)


@dataclass
class TradeSignal:
    symbol: str
    company_name: str
    signal: str                  # BUY | SELL | HOLD | WAIT | INSUFFICIENT_DATA
    current_price: float | None
    entry_zone: str
    entry_low: float | None
    entry_high: float | None
    target_1: float | None
    target_2: float | None
    stop_loss: float | None
    risk_reward_ratio: float | None
    confidence_score: int        # Transparent alignment score 0-100
    timeframe: str
    reasons: list[str] = field(default_factory=list)
    score_breakdown: dict[str, int] = field(default_factory=dict)
    technical_summary: TechnicalSummary | None = None
    data_sufficient: bool = True
    disclaimer: str = EDUCATIONAL_DISCLAIMER
    ai_explanation: str = ""
    signal_label: str = "WAIT"
    supporting_evidence: list[str] = field(default_factory=list)
    contradictory_evidence: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    validity_conditions: list[str] = field(default_factory=list)


def generate_signal(
    df: pd.DataFrame,
    symbol: str,
    company_name: str,
    timeframe: str = "Daily (6M–1Y)",
    min_bars: int = 35,
) -> TradeSignal:
    """
    Generate a transparent rule-based trading signal (BUY, SELL, HOLD, WAIT)
    combining EMA trend, RSI, MACD, Bollinger Bands, VWAP, Volume, and Support/Resistance.
    """
    if df is None or df.empty or len(df) < min_bars:
        bar_count = 0 if df is None else len(df)
        return TradeSignal(
            symbol=symbol,
            company_name=company_name,
            signal="INSUFFICIENT_DATA",
            current_price=round(float(df["Close"].iloc[-1]), 2) if (df is not None and not df.empty) else None,
            entry_zone="N/A — Insufficient Data",
            entry_low=None,
            entry_high=None,
            target_1=None,
            target_2=None,
            stop_loss=None,
            risk_reward_ratio=None,
            confidence_score=0,
            timeframe=timeframe,
            reasons=[
                f"Only {bar_count} price bars available; at least {min_bars} bars are required to evaluate EMA 50, MACD, RSI, and support/resistance reliably."
            ],
            data_sufficient=False,
        )

    ind_df = add_all_indicators(df)
    summary = analyze_technicals(df)
    last = ind_df.iloc[-1]
    price = float(last["Close"])
    atr = float(last["ATR_14"]) if pd.notna(last["ATR_14"]) else price * 0.02
    atr = max(atr, price * 0.005)

    ema20 = summary.metrics.get("ema_20")
    ema50 = summary.metrics.get("ema_50")
    ema200 = summary.metrics.get("ema_200")
    rsi = summary.metrics.get("rsi_14")
    macd = summary.metrics.get("macd")
    macd_sig = summary.metrics.get("macd_signal")
    vwap = summary.metrics.get("vwap")
    vol_ratio = summary.metrics.get("vol_ratio")

    score = 0
    breakdown: dict[str, int] = {}
    reasons: list[str] = []

    # 1. Trend Alignment (up to +/- 30 points)
    trend_pts = 0
    if ema20 and ema50:
        if price > ema20 > ema50:
            trend_pts += 22
            reasons.append(f"Price (₹{price:,.2f}) is in a bullish structure above EMA 20 (₹{ema20:,.2f}) and EMA 50 (₹{ema50:,.2f}).")
        elif price < ema20 < ema50:
            trend_pts -= 22
            reasons.append(f"Price (₹{price:,.2f}) is in a bearish structure below EMA 20 (₹{ema20:,.2f}) and EMA 50 (₹{ema50:,.2f}).")
        elif price > ema50:
            trend_pts += 10
            reasons.append(f"Price holds above EMA 50 (₹{ema50:,.2f}), keeping medium-term bias constructive.")
        else:
            trend_pts -= 10
            reasons.append(f"Price trades below EMA 50 (₹{ema50:,.2f}), reflecting medium-term overhead pressure.")

    if len(ind_df) >= 150 and ema200:
        if price > ema200:
            trend_pts += 8
            reasons.append(f"Long-term trend filter positive: price above EMA 200 (₹{ema200:,.2f}).")
        else:
            trend_pts -= 8
            reasons.append(f"Long-term trend filter cautious: price below EMA 200 (₹{ema200:,.2f}).")
    breakdown["Trend (EMAs)"] = trend_pts
    score += trend_pts

    # 2. Momentum — MACD (up to +/- 25 points)
    macd_pts = 0
    if macd is not None and macd_sig is not None:
        if summary.macd_signal == "Bullish Crossover":
            macd_pts = 25
            reasons.append("MACD bullish crossover detected (MACD crossed above Signal line).")
        elif summary.macd_signal == "Bearish Crossover":
            macd_pts = -25
            reasons.append("MACD bearish crossover detected (MACD crossed below Signal line).")
        elif macd > macd_sig:
            macd_pts = 14
            reasons.append(f"MACD ({macd:.2f}) remains above Signal ({macd_sig:.2f}), confirming positive momentum.")
        else:
            macd_pts = -14
            reasons.append(f"MACD ({macd:.2f}) remains below Signal ({macd_sig:.2f}), confirming negative momentum.")
    breakdown["Momentum (MACD)"] = macd_pts
    score += macd_pts

    # 3. RSI Condition (up to +/- 20 points)
    rsi_pts = 0
    if rsi is not None:
        if 50 <= rsi <= 68:
            rsi_pts = 16
            reasons.append(f"RSI ({rsi:.1f}) sits in the healthy bullish zone without overbought exhaustion.")
        elif rsi < 30:
            rsi_pts = 10
            reasons.append(f"RSI ({rsi:.1f}) is oversold (<30); rebound potential exists, though trend confirmation is needed.")
        elif rsi > 72:
            rsi_pts = -8
            reasons.append(f"RSI ({rsi:.1f}) is overbought (>72), increasing risk of a short-term pullback.")
        elif 30 <= rsi < 45:
            rsi_pts = -14
            reasons.append(f"RSI ({rsi:.1f}) shows weak buying momentum below 45.")
        else:
            reasons.append(f"RSI ({rsi:.1f}) is neutral (45–50), lacking strong directional conviction.")
    breakdown["RSI (14)"] = rsi_pts
    score += rsi_pts

    # 4. VWAP & Volume Confirmation (up to +/- 20 points)
    vol_vwap_pts = 0
    if vwap is not None:
        if price >= vwap:
            vol_vwap_pts += 8
            reasons.append(f"Price holds above VWAP (₹{vwap:,.2f}), showing buyer support.")
        else:
            vol_vwap_pts -= 8
            reasons.append(f"Price trades below VWAP (₹{vwap:,.2f}), showing volume-weighted supply.")

    if vol_ratio is not None:
        if vol_ratio >= 1.3:
            # Amplify direction of trend/momentum
            vol_vwap_pts += 10 if score >= 0 else -10
            reasons.append(f"Volume is elevated at {vol_ratio:.2f}x the 20-period average, validating the move.")
        elif vol_ratio < 0.7:
            reasons.append(f"Volume is muted ({vol_ratio:.2f}x average), reducing breakout conviction.")
    breakdown["VWAP & Volume"] = vol_vwap_pts
    score += vol_vwap_pts

    # Conflict check: if strong bullish and bearish components both exist with narrow spread -> WAIT
    pos_factors = [k for k, v in breakdown.items() if v >= 10]
    neg_factors = [k for k, v in breakdown.items() if v <= -10]
    has_material_conflict = bool(pos_factors and neg_factors and abs(score) < 38)

    # Determine Signal Category & Transparent Factor Alignment
    abs_score = min(100, abs(score))
    confidence = int(min(92, max(25, 40 + abs_score * 0.6)))

    nearest_sup = summary.support_levels[0] if summary.support_levels else round(price - 1.5 * atr, 2)
    nearest_res = summary.resistance_levels[0] if summary.resistance_levels else round(price + 2.0 * atr, 2)

    if has_material_conflict:
        signal = "WAIT"
        reasons.append(
            f"Material indicator conflict detected ({', '.join(pos_factors)} bullish vs {', '.join(neg_factors)} bearish). "
            "Generating WAIT instead of forcing a directional call."
        )
        entry_low = round(nearest_sup, 2)
        entry_high = round(nearest_sup + 0.5 * atr, 2)
        stop_loss = round(max(0.01, nearest_sup - 1.2 * atr), 2)
        risk = max(entry_high - stop_loss, 0.5)
        target_1 = round(nearest_res if nearest_res > entry_high else entry_high + 1.5 * risk, 2)
        target_2 = round(target_1 + 1.2 * risk, 2)
        confidence = 40
    elif score >= 32:
        # Check if overextended RSI > 75 -> WAIT for pullback instead of chasing
        if rsi is not None and rsi > 75:
            signal = "WAIT"
            reasons.append("Overall trend is bullish, but RSI > 75 warns against chasing; waiting for a pullback offers better risk-reward.")
            entry_low = round(ema20 if ema20 and ema20 < price else price - 1.0 * atr, 2)
            entry_high = round(price - 0.2 * atr, 2)
            stop_loss = round(min(nearest_sup, entry_low - 1.2 * atr), 2)
            target_1 = round(price + 1.8 * atr, 2)
            target_2 = round(price + 3.0 * atr, 2)
        else:
            signal = "BUY"
            entry_low = round(max(price - 0.6 * atr, nearest_sup), 2)
            entry_high = round(price + 0.25 * atr, 2)
            if entry_low > entry_high:
                entry_low = round(price - 0.5 * atr, 2)
            stop_loss = round(min(nearest_sup - 0.4 * atr, price - 1.5 * atr), 2)
            if stop_loss >= entry_low:
                stop_loss = round(entry_low - 1.2 * atr, 2)
            risk = max(price - stop_loss, 0.5)
            target_1 = round(max(nearest_res if nearest_res > price + risk else price + 1.8 * risk, price + 1.5 * risk), 2)
            target_2 = round(price + 2.8 * risk, 2)

    elif score <= -32:
        signal = "SELL"
        entry_low = round(price - 0.25 * atr, 2)
        entry_high = round(price + 0.6 * atr, 2)
        stop_loss = round(max(nearest_res + 0.4 * atr, price + 1.5 * atr), 2)
        if stop_loss <= entry_high:
            stop_loss = round(entry_high + 1.2 * atr, 2)
        risk = max(stop_loss - price, 0.5)
        target_1 = round(max(0.01, min(nearest_sup if nearest_sup < price - risk else price - 1.8 * risk, price - 1.5 * risk)), 2)
        target_2 = round(max(0.01, price - 2.8 * risk), 2)

    elif 12 <= score < 32:
        signal = "HOLD"
        reasons.append("Moderate positive bias without full multi-indicator alignment; holding existing positions with trailing stops is preferable to aggressive new entries.")
        entry_low = round(price - 0.8 * atr, 2)
        entry_high = round(price, 2)
        stop_loss = round(min(nearest_sup, price - 1.5 * atr), 2)
        risk = max(price - stop_loss, 0.5)
        target_1 = round(price + 1.5 * risk, 2)
        target_2 = round(price + 2.5 * risk, 2)
        confidence = int(min(68, max(38, 45 + score * 0.6)))
    else:
        signal = "WAIT"
        reasons.append("Signals are mixed or range-bound; waiting for a confirmed breakout above resistance or bounce from support protects capital.")
        entry_low = round(nearest_sup, 2)
        entry_high = round(nearest_sup + 0.5 * atr, 2)
        stop_loss = round(max(0.01, nearest_sup - 1.2 * atr), 2)
        risk = max(entry_high - stop_loss, 0.5)
        target_1 = round(nearest_res if nearest_res > entry_high else entry_high + 1.5 * risk, 2)
        target_2 = round(target_1 + 1.2 * risk, 2)
        confidence = int(min(62, max(30, 50 - abs_score * 0.2)))

    # Calculate R:R based on mid-entry or current price
    ref_entry = price if signal in ("BUY", "SELL", "HOLD") else (entry_low + entry_high) / 2.0
    if stop_loss and target_1:
        risk_dist = abs(ref_entry - stop_loss)
        reward_dist = abs(target_1 - ref_entry)
        rr = round(reward_dist / max(risk_dist, 1e-6), 2)
    else:
        rr = None

    entry_zone = f"₹{entry_low:,.2f} – ₹{entry_high:,.2f}"
    label_map = {
        "BUY": "BUY SETUP",
        "SELL": "SELL SETUP",
        "HOLD": "HOLD",
        "WAIT": "WAIT",
        "INSUFFICIENT_DATA": "INSUFFICIENT_DATA",
    }

    bullish_ev = [r for r in reasons if any(k in r.lower() for k in ["bullish", "above", "positive", "healthy", "elevated", "rebound"])]
    bearish_ev = [r for r in reasons if any(k in r.lower() for k in ["bearish", "below", "overhead", "weak", "overbought", "muted", "conflict"])]
    if signal == "SELL":
        supporting_ev, contradictory_ev = bearish_ev, bullish_ev
    else:
        supporting_ev, contradictory_ev = bullish_ev, bearish_ev

    risks = [
        f"ATR(14) volatility is ₹{atr:,.2f} ({(atr / max(price, 1e-6)) * 100:.2f}% of price); intraday swings can trigger tight stops.",
        "Delayed/EOD market data: verify live bid-ask spread, corporate announcements, and index trend before acting.",
    ]
    if vol_ratio is not None and vol_ratio < 0.8:
        risks.append(f"Sub-average volume ({vol_ratio:.2f}x) reduces breakout reliability.")
    if rsi is not None and rsi >= 68:
        risks.append(f"RSI(14) at {rsi:.1f} is approaching overbought territory.")

    validity_conditions = [
        f"Setup remains valid while price respects stop-loss level ₹{stop_loss:,.2f}.",
        f"Invalidated on a decisive daily close {'below' if signal != 'SELL' else 'above'} ₹{stop_loss:,.2f} or adverse earnings/macro shock.",
    ]

    return TradeSignal(
        symbol=symbol,
        company_name=company_name,
        signal=signal,
        signal_label=label_map.get(signal, signal),
        current_price=round(price, 2),
        entry_zone=entry_zone,
        entry_low=entry_low,
        entry_high=entry_high,
        target_1=target_1,
        target_2=target_2,
        stop_loss=stop_loss,
        risk_reward_ratio=rr,
        confidence_score=confidence,
        timeframe=timeframe,
        reasons=reasons,
        score_breakdown=breakdown,
        technical_summary=summary,
        data_sufficient=True,
        supporting_evidence=supporting_ev,
        contradictory_evidence=contradictory_ev,
        risks=risks,
        validity_conditions=validity_conditions,
    )

