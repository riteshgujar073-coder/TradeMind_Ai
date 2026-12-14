"""
Technical Analysis Engine for TradeMind AI.
Computes all 10 required indicators using transparent, deterministic Pandas/NumPy math
and generates multi-indicator market condition interpretations in plain language.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index (RSI)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss is 0 and avg_gain > 0, RSI is 100; when both 0, 50
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return rsi


def compute_ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False).mean()


def compute_sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window=window, min_periods=1).mean()


def compute_macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(
    close: pd.Series, window: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(window=window, min_periods=min(window, 5)).mean()
    std = close.rolling(window=window, min_periods=min(window, 5)).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower


def compute_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Compute Volume Weighted Average Price (VWAP).
    Resets per trading day if intraday timestamps exist; otherwise computes rolling 20-bar VWAP
    on daily/weekly charts so it remains meaningful across multi-month timeframes.
    """
    if "Volume" not in df.columns or df["Volume"].fillna(0).sum() == 0:
        return pd.Series(np.nan, index=df.index)

    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].fillna(0.0).astype(float)

    # Check if index has multiple bars on the same calendar date (intraday)
    dates = pd.to_datetime(df.index).date
    is_intraday = len(dates) > len(set(dates))

    if is_intraday:
        tp_vol = typical_price * vol
        cum_tp_vol = tp_vol.groupby(dates).cumsum()
        cum_vol = vol.groupby(dates).cumsum().replace(0.0, np.nan)
        return cum_tp_vol / cum_vol

    # For daily/weekly bars, use a 20-period rolling VWAP anchor
    window = min(20, max(5, len(df)))
    tp_vol = (typical_price * vol).rolling(window=window, min_periods=1).sum()
    vol_sum = vol.rolling(window=window, min_periods=1).sum().replace(0.0, np.nan)
    return tp_vol / vol_sum


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Average True Range (ATR) for volatility & stop-loss/breakout context."""
    high_low = df["High"] - df["Low"]
    high_prev_close = (df["High"] - df["Close"].shift(1)).abs()
    low_prev_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_prev_close, low_prev_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=min(period, len(df)), adjust=False).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute Wilder's Average Directional Index (ADX), +DI, and -DI."""
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1 / period, min_periods=min(period, len(df)), adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, min_periods=min(period, len(df)), adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, min_periods=min(period, len(df)), adjust=False).mean() / atr

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1 / period, min_periods=min(period, len(df)), adjust=False).mean()
    return adx, plus_di, minus_di


def compute_obv(df: pd.DataFrame) -> pd.Series:
    """Compute On-Balance Volume (OBV)."""
    if "Volume" not in df.columns:
        return pd.Series(0.0, index=df.index)
    close = df["Close"].astype(float)
    vol = df["Volume"].fillna(0.0).astype(float)
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * vol).cumsum()


def compute_fibonacci_levels(df: pd.DataFrame, lookback: int = 90) -> dict[str, Any]:
    """Compute key Fibonacci retracement levels from recent swing high and low."""
    if df is None or df.empty or len(df) < 10:
        return {"available": False, "levels": {}, "swing_high": None, "swing_low": None}

    recent = df.tail(lookback)
    swing_high = float(recent["High"].max())
    swing_low = float(recent["Low"].min())
    diff = swing_high - swing_low
    if diff <= 0:
        return {"available": False, "levels": {}, "swing_high": swing_high, "swing_low": swing_low}

    high_pos = int(np.argmax(recent["High"].values))
    low_pos = int(np.argmin(recent["Low"].values))
    upswing = high_pos >= low_pos

    ratios = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
    levels: dict[str, float] = {}
    for r in ratios:
        price_lvl = (swing_high - diff * r) if upswing else (swing_low + diff * r)
        levels[f"{round(r * 100, 1)}%"] = round(price_lvl, 2)

    return {
        "available": True,
        "direction": "Upswing Retracement" if upswing else "Downswing Bounce",
        "swing_high": round(swing_high, 2),
        "swing_low": round(swing_low, 2),
        "levels": levels,
    }


def detect_candlestick_patterns(df: pd.DataFrame) -> list[dict[str, str]]:
    """Detect common Japanese candlestick patterns on the latest 3 bars."""
    if df is None or len(df) < 3:
        return []

    patterns: list[dict[str, str]] = []
    c1, c2 = df.iloc[-2], df.iloc[-1]

    o1, h1, l1, cl1 = float(c1["Open"]), float(c1["High"]), float(c1["Low"]), float(c1["Close"])
    o2, h2, l2, cl2 = float(c2["Open"]), float(c2["High"]), float(c2["Low"]), float(c2["Close"])

    body2 = abs(cl2 - o2)
    range2 = max(h2 - l2, 1e-6)
    upper_wick2 = h2 - max(o2, cl2)
    lower_wick2 = min(o2, cl2) - l2

    if body2 / range2 <= 0.12:
        patterns.append({"pattern": "Doji", "bias": "Neutral / Indecision", "bar": "Latest"})

    if lower_wick2 >= 2.0 * max(body2, range2 * 0.1) and upper_wick2 <= range2 * 0.2:
        patterns.append({"pattern": "Hammer / Pin Bar", "bias": "Bullish Reversal Watch", "bar": "Latest"})

    if upper_wick2 >= 2.0 * max(body2, range2 * 0.1) and lower_wick2 <= range2 * 0.2:
        patterns.append({"pattern": "Shooting Star", "bias": "Bearish Reversal Watch", "bar": "Latest"})

    # Engulfing
    if cl1 < o1 and cl2 > o2 and o2 <= cl1 and cl2 >= o1 and body2 > abs(cl1 - o1):
        patterns.append({"pattern": "Bullish Engulfing", "bias": "Bullish", "bar": "Latest"})
    elif cl1 > o1 and cl2 < o2 and o2 >= cl1 and cl2 <= o1 and body2 > abs(cl1 - o1):
        patterns.append({"pattern": "Bearish Engulfing", "bias": "Bearish", "bar": "Latest"})

    return patterns


def detect_price_action_patterns(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze swing structure (Higher-High/Higher-Low vs Lower-High/Lower-Low) and compression."""
    if df is None or len(df) < 20:
        return {"structure": "Insufficient Data", "range_compression_pct": None}

    recent = df.tail(40)
    half = len(recent) // 2
    first_half = recent.iloc[:half]
    second_half = recent.iloc[half:]

    fh_high, fh_low = float(first_half["High"].max()), float(first_half["Low"].min())
    sh_high, sh_low = float(second_half["High"].max()), float(second_half["Low"].min())

    if sh_high > fh_high and sh_low > fh_low:
        structure = "Uptrend Structure (Higher Highs & Higher Lows)"
    elif sh_high < fh_high and sh_low < fh_low:
        structure = "Downtrend Structure (Lower Highs & Lower Lows)"
    elif sh_high <= fh_high and sh_low >= fh_low:
        structure = "Symmetrical Consolidation / Coil"
    else:
        structure = "Broadening / Choppy Range"

    last_10_range = float((recent["High"].tail(10).max() - recent["Low"].tail(10).min()) / max(recent["Close"].iloc[-1], 1e-6) * 100.0)
    return {
        "structure": structure,
        "range_compression_pct": round(last_10_range, 2),
    }


def detect_support_resistance(
    df: pd.DataFrame, lookback: int = 90, max_levels: int = 3
) -> dict[str, list[float]]:
    """
    Detect key support and resistance levels using local swing pivots and price clustering.
    """
    if df.empty or len(df) < 10:
        return {"support": [], "resistance": []}

    recent = df.tail(lookback).copy()
    current_price = float(recent["Close"].iloc[-1])
    highs = recent["High"].values
    lows = recent["Low"].values

    swing_highs: list[float] = []
    swing_lows: list[float] = []

    window = 3 if len(recent) >= 20 else 2
    for i in range(window, len(recent) - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            swing_highs.append(float(highs[i]))
        if lows[i] == min(lows[i - window : i + window + 1]):
            swing_lows.append(float(lows[i]))

    # Always include period min/max as fallback structural levels
    if not swing_lows:
        swing_lows.append(float(recent["Low"].min()))
    if not swing_highs:
        swing_highs.append(float(recent["High"].max()))

    def _cluster(levels: list[float], tolerance_pct: float = 0.012) -> list[float]:
        if not levels:
            return []
        sorted_lvls = sorted(levels)
        clusters: list[list[float]] = [[sorted_lvls[0]]]
        for lvl in sorted_lvls[1:]:
            if abs(lvl - clusters[-1][-1]) / max(clusters[-1][-1], 1e-6) <= tolerance_pct:
                clusters[-1].append(lvl)
            else:
                clusters.append([lvl])
        # Sort clusters by touch count descending, then proximity to current price
        clusters.sort(key=lambda c: (-len(c), abs(np.mean(c) - current_price)))
        return [round(float(np.mean(c)), 2) for c in clusters[:max_levels]]

    supports = _cluster([l for l in swing_lows if l <= current_price * 1.002])
    resistances = _cluster([h for h in swing_highs if h >= current_price * 0.998])

    # Ensure nearest levels are ordered logically
    supports = sorted(supports, reverse=True)
    resistances = sorted(resistances)
    return {"support": supports, "resistance": resistances}


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append all required technical indicators (RSI, MACD, EMAs, SMAs, Bollinger, VWAP,
    ATR, ADX, +DI/-DI, OBV, Volume SMA/Ratio) to an OHLCV DataFrame.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    close = out["Close"].astype(float)

    out["RSI_14"] = compute_rsi(close, 14)
    macd_line, signal_line, macd_hist = compute_macd(close)
    out["MACD"] = macd_line
    out["MACD_Signal"] = signal_line
    out["MACD_Hist"] = macd_hist

    out["EMA_20"] = compute_ema(close, 20)
    out["EMA_50"] = compute_ema(close, 50)
    out["EMA_200"] = compute_ema(close, 200)
    out["SMA_20"] = compute_sma(close, 20)
    out["SMA_50"] = compute_sma(close, 50)

    bb_upper, bb_mid, bb_lower = compute_bollinger_bands(close, 20, 2.0)
    out["BB_Upper"] = bb_upper
    out["BB_Mid"] = bb_mid
    out["BB_Lower"] = bb_lower

    out["VWAP"] = compute_vwap(out)
    out["ATR_14"] = compute_atr(out, 14)

    adx, plus_di, minus_di = compute_adx(out, 14)
    out["ADX_14"] = adx
    out["Plus_DI"] = plus_di
    out["Minus_DI"] = minus_di

    obv = compute_obv(out)
    out["OBV"] = obv
    out["OBV_EMA_20"] = obv.ewm(span=20, adjust=False).mean()

    if "Volume" in out.columns:
        out["Vol_SMA_20"] = out["Volume"].rolling(window=20, min_periods=1).mean()
        out["Vol_Ratio"] = out["Volume"] / out["Vol_SMA_20"].replace(0.0, np.nan)
    else:
        out["Vol_SMA_20"] = np.nan
        out["Vol_Ratio"] = np.nan

    return out


@dataclass
class TechnicalSummary:
    latest_price: float
    trend: str                  # Bullish / Bearish / Sideways
    momentum: str               # Accelerating Bullish / Fading / Bearish / Neutral
    rsi_condition: str          # Overbought / Oversold / Bullish Zone / Bearish Zone / Neutral
    rsi_value: float | None
    macd_signal: str            # Bullish Crossover / Bearish Crossover / Above Signal / Below Signal
    ema_alignment: str          # Golden Stack / Death Stack / Mixed
    bollinger_state: str        # Upper Band Breakout / Lower Band Stretch / Squeeze / Normal
    vwap_state: str             # Above VWAP / Below VWAP / Unavailable
    volume_state: str           # High Volume Surge / Above Average / Normal / Low / Unavailable
    breakout_status: str        # Upside Breakout Watch / Breakdown Risk / Range Bound
    support_levels: list[float] = field(default_factory=list)
    resistance_levels: list[float] = field(default_factory=list)
    observations: list[dict[str, str]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def analyze_technicals(df: pd.DataFrame) -> TechnicalSummary:
    """
    Analyze all indicators together to produce a holistic, multi-indicator technical assessment
    with plain-language explanations for every observation.
    """
    if df is None or df.empty or len(df) < 5:
        return TechnicalSummary(
            latest_price=0.0,
            trend="Insufficient Data",
            momentum="Insufficient Data",
            rsi_condition="Unavailable",
            rsi_value=None,
            macd_signal="Unavailable",
            ema_alignment="Unavailable",
            bollinger_state="Unavailable",
            vwap_state="Unavailable",
            volume_state="Unavailable",
            breakout_status="Insufficient Data",
            observations=[
                {
                    "indicator": "Data Availability",
                    "status": "Insufficient Data",
                    "explanation": "At least 5 price bars are needed to compute basic technical indicators.",
                }
            ],
        )

    ind_df = add_all_indicators(df)
    last = ind_df.iloc[-1]
    prev = ind_df.iloc[-2]

    price = float(last["Close"])
    rsi = float(last["RSI_14"]) if pd.notna(last["RSI_14"]) else None
    prev_rsi = float(prev["RSI_14"]) if pd.notna(prev["RSI_14"]) else None
    macd = float(last["MACD"]) if pd.notna(last["MACD"]) else None
    macd_sig = float(last["MACD_Signal"]) if pd.notna(last["MACD_Signal"]) else None
    macd_hist = float(last["MACD_Hist"]) if pd.notna(last["MACD_Hist"]) else None
    prev_macd = float(prev["MACD"]) if pd.notna(prev["MACD"]) else None
    prev_macd_sig = float(prev["MACD_Signal"]) if pd.notna(prev["MACD_Signal"]) else None
    prev_hist = float(prev["MACD_Hist"]) if pd.notna(prev["MACD_Hist"]) else None

    ema20 = float(last["EMA_20"]) if pd.notna(last["EMA_20"]) else None
    ema50 = float(last["EMA_50"]) if pd.notna(last["EMA_50"]) else None
    ema200 = float(last["EMA_200"]) if pd.notna(last["EMA_200"]) else None
    sma20 = float(last["SMA_20"]) if pd.notna(last["SMA_20"]) else None
    sma50 = float(last["SMA_50"]) if pd.notna(last["SMA_50"]) else None
    bb_upper = float(last["BB_Upper"]) if pd.notna(last["BB_Upper"]) else None
    bb_mid = float(last["BB_Mid"]) if pd.notna(last["BB_Mid"]) else None
    bb_lower = float(last["BB_Lower"]) if pd.notna(last["BB_Lower"]) else None
    vwap = float(last["VWAP"]) if pd.notna(last["VWAP"]) else None
    atr = float(last["ATR_14"]) if pd.notna(last["ATR_14"]) else None
    vol_ratio = float(last["Vol_Ratio"]) if pd.notna(last["Vol_Ratio"]) else None

    sr = detect_support_resistance(ind_df)
    observations: list[dict[str, str]] = []

    # 1. Moving Averages & Trend Structure
    bullish_points = 0
    bearish_points = 0
    has_200 = len(ind_df) >= 150 and ema200 is not None

    if ema20 and ema50:
        if price > ema20 > ema50 and (not has_200 or ema50 > ema200):
            ema_alignment = "Bullish Alignment (Price > EMA20 > EMA50)"
            bullish_points += 2
            observations.append({
                "indicator": "EMA Trend Stack (20/50/200)",
                "status": "Bullish",
                "explanation": (
                    f"The price (₹{price:,.2f}) is trading above EMA 20 (₹{ema20:,.2f}) and EMA 50 (₹{ema50:,.2f}). "
                    "When shorter moving averages sit above longer ones, it shows sustained buyer control."
                ),
            })
        elif price < ema20 < ema50 and (not has_200 or ema50 < ema200):
            ema_alignment = "Bearish Alignment (Price < EMA20 < EMA50)"
            bearish_points += 2
            observations.append({
                "indicator": "EMA Trend Stack (20/50/200)",
                "status": "Bearish",
                "explanation": (
                    f"The price (₹{price:,.2f}) is below both EMA 20 (₹{ema20:,.2f}) and EMA 50 (₹{ema50:,.2f}), "
                    "indicating sellers are dominating the short-to-medium trend."
                ),
            })
        else:
            ema_alignment = "Mixed / Transitional"
            if price > ema50:
                bullish_points += 1
            elif price < ema50:
                bearish_points += 1
            observations.append({
                "indicator": "EMA & SMA Moving Averages",
                "status": "Sideways / Mixed",
                "explanation": (
                    f"Price (₹{price:,.2f}) is weaving between EMA 20 (₹{ema20:,.2f}) and EMA 50 (₹{ema50:,.2f}). "
                    "Mixed moving averages usually signal consolidation or an early trend transition."
                ),
            })
    else:
        ema_alignment = "Insufficient Bars"

    # SMA confirmation
    if sma20 and sma50:
        sma_status = "Above SMA 50" if price > sma50 else "Below SMA 50"
        observations.append({
            "indicator": "Simple Moving Averages (SMA 20 & 50)",
            "status": sma_status,
            "explanation": (
                f"SMA 20 is ₹{sma20:,.2f} and SMA 50 is ₹{sma50:,.2f}. "
                + (
                    "Staying above SMA 50 supports a constructive medium-term bias."
                    if price > sma50
                    else "Trading below SMA 50 reflects medium-term overhead supply."
                )
            ),
        })

    # 2. RSI Analysis
    if rsi is not None:
        rsi_slope = (rsi - prev_rsi) if prev_rsi is not None else 0.0
        if rsi >= 70:
            rsi_condition = "Overbought"
            bearish_points += 0  # Overbought isn't automatically bearish in strong uptrends, just caution
            observations.append({
                "indicator": f"RSI (14): {rsi:.1f}",
                "status": "Overbought (>= 70)",
                "explanation": (
                    f"RSI is at {rsi:.1f}, which is in the overbought zone (above 70). "
                    "This means recent buying has been very aggressive and a short-term pause or pullback is possible."
                ),
            })
        elif rsi <= 30:
            rsi_condition = "Oversold"
            observations.append({
                "indicator": f"RSI (14): {rsi:.1f}",
                "status": "Oversold (<= 30)",
                "explanation": (
                    f"RSI is at {rsi:.1f}, inside the oversold zone (below 30). "
                    "Selling pressure may be stretched, creating potential for a technical bounce if support holds."
                ),
            })
        elif rsi > 55:
            rsi_condition = "Bullish Momentum"
            bullish_points += 1
            observations.append({
                "indicator": f"RSI (14): {rsi:.1f}",
                "status": "Bullish Zone",
                "explanation": (
                    f"RSI is {rsi:.1f} ({'rising' if rsi_slope >= 0 else 'easing slightly'}), "
                    "showing healthy upward momentum without being overheated yet."
                ),
            })
        elif rsi < 45:
            rsi_condition = "Bearish Momentum"
            bearish_points += 1
            observations.append({
                "indicator": f"RSI (14): {rsi:.1f}",
                "status": "Bearish Zone",
                "explanation": (
                    f"RSI is {rsi:.1f}, below the neutral 50 midpoint, indicating weak buying interest and bearish pressure."
                ),
            })
        else:
            rsi_condition = "Neutral (45–55)"
            observations.append({
                "indicator": f"RSI (14): {rsi:.1f}",
                "status": "Neutral",
                "explanation": (
                    f"RSI sits near {rsi:.1f} (45–55 neutral band), showing balanced demand and supply."
                ),
            })
    else:
        rsi_condition = "Unavailable"

    # 3. MACD & Momentum Changes
    if macd is not None and macd_sig is not None and macd_hist is not None:
        crossed_up = (
            prev_macd is not None
            and prev_macd_sig is not None
            and prev_macd <= prev_macd_sig
            and macd > macd_sig
        )
        crossed_down = (
            prev_macd is not None
            and prev_macd_sig is not None
            and prev_macd >= prev_macd_sig
            and macd < macd_sig
        )
        hist_expanding_up = prev_hist is not None and macd_hist > prev_hist and macd_hist > 0
        hist_expanding_down = prev_hist is not None and macd_hist < prev_hist and macd_hist < 0

        if crossed_up:
            macd_signal = "Bullish Crossover"
            momentum = "Positive Momentum Shift"
            bullish_points += 2
            expl = "MACD just crossed above its Signal line — a classic early sign of shifting upward momentum."
        elif crossed_down:
            macd_signal = "Bearish Crossover"
            momentum = "Negative Momentum Shift"
            bearish_points += 2
            expl = "MACD just crossed below its Signal line, signaling that upward momentum is fading into weakness."
        elif macd > macd_sig:
            macd_signal = "Bullish (Above Signal)"
            momentum = "Bullish Accelerating" if hist_expanding_up else "Bullish Decelerating"
            bullish_points += 1
            expl = (
                f"MACD ({macd:.2f}) remains above its Signal ({macd_sig:.2f}). "
                + ("Rising histogram bars confirm strengthening momentum." if hist_expanding_up else "Shrinking histogram suggests buying speed is cooling.")
            )
        else:
            macd_signal = "Bearish (Below Signal)"
            momentum = "Bearish Accelerating" if hist_expanding_down else "Bearish Easing"
            bearish_points += 1
            expl = (
                f"MACD ({macd:.2f}) is below its Signal ({macd_sig:.2f}). "
                + ("Deepening negative histogram warns of stronger selling momentum." if hist_expanding_down else "Narrowing negative histogram hints selling pressure may be stabilizing.")
            )

        observations.append({
            "indicator": "MACD (12, 26, 9)",
            "status": macd_signal,
            "explanation": expl,
        })
    else:
        macd_signal = "Unavailable"
        momentum = "Neutral"

    # 4. Bollinger Bands & Volatility / Squeeze
    if bb_upper and bb_mid and bb_lower:
        bb_width_pct = ((bb_upper - bb_lower) / max(bb_mid, 1e-6)) * 100.0
        if price >= bb_upper:
            bollinger_state = "At/Above Upper Band"
            expl = (
                f"Price is pressing above the upper Bollinger Band (₹{bb_upper:,.2f}). "
                "This shows strong momentum or short-term stretch; watch volume to see if it breaks out or pulls back."
            )
        elif price <= bb_lower:
            bollinger_state = "At/Below Lower Band"
            expl = (
                f"Price is testing the lower Bollinger Band (₹{bb_lower:,.2f}). "
                "Selling is stretched relative to recent volatility; watch for stabilization before assuming reversal."
            )
        elif bb_width_pct < 4.5:
            bollinger_state = "Volatility Squeeze"
            expl = (
                f"Bollinger Bands have narrowed (band width {bb_width_pct:.1f}%). "
                "Tight squeezes often precede a sharp directional breakout once price leaves the range."
            )
        else:
            bollinger_state = "Within Normal Bands"
            expl = (
                f"Price is trading comfortably inside the Bollinger Bands (₹{bb_lower:,.2f} – ₹{bb_upper:,.2f}, mid ₹{bb_mid:,.2f})."
            )
        observations.append({
            "indicator": "Bollinger Bands (20, 2)",
            "status": bollinger_state,
            "explanation": expl,
        })
    else:
        bollinger_state = "Unavailable"
        bb_width_pct = None

    # 5. VWAP
    if vwap is not None:
        if price >= vwap:
            vwap_state = "Above VWAP"
            bullish_points += 1
            vwap_expl = (
                f"Price (₹{price:,.2f}) is above VWAP (₹{vwap:,.2f}), meaning buyers on average are in profit and supporting price."
            )
        else:
            vwap_state = "Below VWAP"
            bearish_points += 1
            vwap_expl = (
                f"Price (₹{price:,.2f}) is below VWAP (₹{vwap:,.2f}), showing institutional/volume-weighted supply overhead."
            )
        observations.append({
            "indicator": "VWAP",
            "status": vwap_state,
            "explanation": vwap_expl,
        })
    else:
        vwap_state = "Unavailable (No Volume)"

    # 6. Volume Analysis
    if vol_ratio is not None and pd.notna(last.get("Volume")):
        cur_vol = float(last["Volume"])
        if vol_ratio >= 1.8:
            volume_state = f"High Volume Surge ({vol_ratio:.2f}x avg)"
            vol_expl = (
                f"Trading volume ({cur_vol:,.0f}) is {vol_ratio:.2f}x the 20-period average. "
                "High volume confirms strong institutional or broad trader conviction behind today's move."
            )
        elif vol_ratio >= 1.15:
            volume_state = f"Above Average ({vol_ratio:.2f}x avg)"
            vol_expl = f"Volume is {vol_ratio:.2f}x the 20-period average, showing healthy market participation."
        elif vol_ratio <= 0.65:
            volume_state = f"Low Volume ({vol_ratio:.2f}x avg)"
            vol_expl = (
                f"Volume is light ({vol_ratio:.2f}x average). Moves on thin volume can lack follow-through."
            )
        else:
            volume_state = f"Normal Volume ({vol_ratio:.2f}x avg)"
            vol_expl = f"Volume ({vol_ratio:.2f}x average) is aligned with recent norms."

        observations.append({
            "indicator": "Volume Analysis",
            "status": volume_state,
            "explanation": vol_expl,
        })
    else:
        volume_state = "Unavailable (Index/Zero Vol)"

    # 7. Support, Resistance & Breakout Zone Detection
    nearest_sup = sr["support"][0] if sr["support"] else None
    nearest_res = sr["resistance"][0] if sr["resistance"] else None
    breakout_status = "Range Bound"

    if nearest_res and price >= nearest_res * 0.992:
        if vol_ratio is not None and vol_ratio >= 1.3 and price > nearest_res:
            breakout_status = "Confirmed Breakout Above Resistance"
        else:
            breakout_status = "Testing Resistance / Potential Breakout Zone"
    elif nearest_sup and price <= nearest_sup * 1.008:
        if price < nearest_sup and (vol_ratio is None or vol_ratio >= 1.2):
            breakout_status = "Breakdown Risk Below Support"
        else:
            breakout_status = "Testing Key Support Zone"
    elif bollinger_state == "Volatility Squeeze":
        breakout_status = "Squeeze — Breakout Watch"

    sr_expl_parts = []
    if sr["support"]:
        sr_expl_parts.append("Support zones: " + ", ".join(f"₹{s:,.2f}" for s in sr["support"]))
    if sr["resistance"]:
        sr_expl_parts.append("Resistance zones: " + ", ".join(f"₹{r:,.2f}" for r in sr["resistance"]))
    if sr_expl_parts:
        observations.append({
            "indicator": "Support & Resistance",
            "status": breakout_status,
            "explanation": " | ".join(sr_expl_parts) + ". Watching price reaction with volume near these levels helps avoid false breakouts.",
        })

    # 8. ADX (Trend Strength) & OBV (Volume Accumulation)
    adx_val = float(last["ADX_14"]) if "ADX_14" in ind_df.columns and pd.notna(last["ADX_14"]) else None
    plus_di = float(last["Plus_DI"]) if "Plus_DI" in ind_df.columns and pd.notna(last["Plus_DI"]) else None
    minus_di = float(last["Minus_DI"]) if "Minus_DI" in ind_df.columns and pd.notna(last["Minus_DI"]) else None
    obv_val = float(last["OBV"]) if "OBV" in ind_df.columns and pd.notna(last["OBV"]) else None
    obv_ema = float(last["OBV_EMA_20"]) if "OBV_EMA_20" in ind_df.columns and pd.notna(last["OBV_EMA_20"]) else None

    if adx_val is not None:
        adx_status = "Strong Trend" if adx_val >= 25 else ("Developing Trend" if adx_val >= 18 else "Weak / Sideways Trend")
        di_bias = "+DI > -DI (Bullish)" if (plus_di or 0) > (minus_di or 0) else "-DI > +DI (Bearish)"
        observations.append({
            "indicator": "ADX (14)",
            "status": f"{adx_status} ({adx_val:.1f})",
            "explanation": f"ADX at {adx_val:.1f} indicates {adx_status.lower()}, with directional pressure {di_bias}.",
        })

    obv_trend = "Unavailable"
    if obv_val is not None and obv_ema is not None:
        obv_trend = "Accumulation (OBV > EMA20)" if obv_val >= obv_ema else "Distribution (OBV < EMA20)"
        observations.append({
            "indicator": "OBV (On-Balance Volume)",
            "status": obv_trend,
            "explanation": f"OBV is currently {'above' if obv_val >= obv_ema else 'below'} its 20-bar average, indicating {'net buying' if obv_val >= obv_ema else 'net selling'} volume flow.",
        })

    fib = compute_fibonacci_levels(df)
    candles_detected = detect_candlestick_patterns(df)
    price_action = detect_price_action_patterns(df)
    if candles_detected:
        observations.append({
            "indicator": "Candlestick Pattern",
            "status": ", ".join(c["pattern"] for c in candles_detected),
            "explanation": "Recent bar formation: " + "; ".join(f"{c['pattern']} ({c['bias']})" for c in candles_detected) + ".",
        })
    observations.append({
        "indicator": "Price Action Structure",
        "status": price_action["structure"],
        "explanation": f"Recent swing structure reflects {price_action['structure']}.",
    })

    # Overall Multi-Indicator Trend Verdict
    net_score = bullish_points - bearish_points
    if net_score >= 2:
        trend = "Bullish"
    elif net_score <= -2:
        trend = "Bearish"
    else:
        trend = "Sideways"

    return TechnicalSummary(
        latest_price=round(price, 2),
        trend=trend,
        momentum=momentum,
        rsi_condition=rsi_condition,
        rsi_value=round(rsi, 2) if rsi is not None else None,
        macd_signal=macd_signal,
        ema_alignment=ema_alignment,
        bollinger_state=bollinger_state,
        vwap_state=vwap_state,
        volume_state=volume_state,
        breakout_status=breakout_status,
        support_levels=sr["support"],
        resistance_levels=sr["resistance"],
        observations=observations,
        metrics={
            "ema_20": round(ema20, 2) if ema20 else None,
            "ema_50": round(ema50, 2) if ema50 else None,
            "ema_200": round(ema200, 2) if ema200 else None,
            "sma_20": round(sma20, 2) if sma20 else None,
            "sma_50": round(sma50, 2) if sma50 else None,
            "rsi_14": round(rsi, 2) if rsi is not None else None,
            "macd": round(macd, 2) if macd is not None else None,
            "macd_signal": round(macd_sig, 2) if macd_sig is not None else None,
            "macd_hist": round(macd_hist, 2) if macd_hist is not None else None,
            "bb_upper": round(bb_upper, 2) if bb_upper else None,
            "bb_mid": round(bb_mid, 2) if bb_mid else None,
            "bb_lower": round(bb_lower, 2) if bb_lower else None,
            "vwap": round(vwap, 2) if vwap else None,
            "atr_14": round(atr, 2) if atr else None,
            "adx_14": round(adx_val, 2) if adx_val is not None else None,
            "plus_di": round(plus_di, 2) if plus_di is not None else None,
            "minus_di": round(minus_di, 2) if minus_di is not None else None,
            "obv": round(obv_val, 0) if obv_val is not None else None,
            "obv_trend": obv_trend,
            "vol_ratio": round(vol_ratio, 2) if vol_ratio else None,
            "bullish_score": bullish_points,
            "bearish_score": bearish_points,
            "fibonacci": fib,
            "candlestick_patterns": candles_detected,
            "price_action": price_action,
        },
    )

