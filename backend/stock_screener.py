"""
Stock Screener Module for TradeMind AI.
Screens Indian equities across RSI, EMA 50, MACD crossovers, volume surges, and price momentum.
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd

from config import HISTORY_CACHE_TTL, INDIAN_STOCKS_UNIVERSE
from market_data import YFINANCE_AVAILABLE, _generate_demo_ohlcv, _ist_now_str, get_company_name
from technical_analysis import add_all_indicators

try:
    import yfinance as yf
except ImportError:
    yf = None  # type: ignore

_SCREENER_CACHE: dict[str, tuple[float, Any]] = {}


def _build_screener_row(symbol: str, df: pd.DataFrame) -> dict[str, Any] | None:
    if df is None or df.empty or len(df) < 30:
        return None
    ind = add_all_indicators(df)
    last = ind.iloc[-1]
    prev = ind.iloc[-2]
    prev5 = ind.iloc[-6] if len(ind) >= 6 else ind.iloc[0]

    price = float(last["Close"])
    prev_close = float(prev["Close"])
    chg_1d = ((price - prev_close) / prev_close) * 100.0 if prev_close else 0.0
    chg_5d = ((price - float(prev5["Close"])) / float(prev5["Close"])) * 100.0 if float(prev5["Close"]) else 0.0

    rsi = float(last["RSI_14"]) if pd.notna(last["RSI_14"]) else None
    ema20 = float(last["EMA_20"]) if pd.notna(last["EMA_20"]) else None
    ema50 = float(last["EMA_50"]) if pd.notna(last["EMA_50"]) else None
    macd = float(last["MACD"]) if pd.notna(last["MACD"]) else None
    macd_sig = float(last["MACD_Signal"]) if pd.notna(last["MACD_Signal"]) else None
    p_macd = float(prev["MACD"]) if pd.notna(prev["MACD"]) else None
    p_sig = float(prev["MACD_Signal"]) if pd.notna(prev["MACD_Signal"]) else None
    vol_ratio = float(last["Vol_Ratio"]) if pd.notna(last["Vol_Ratio"]) else 1.0
    volume = int(last["Volume"]) if pd.notna(last.get("Volume")) else 0

    bullish_macd_cross = (
        macd is not None and macd_sig is not None and p_macd is not None and p_sig is not None
        and p_macd <= p_sig and macd > macd_sig
    )
    bearish_macd_cross = (
        macd is not None and macd_sig is not None and p_macd is not None and p_sig is not None
        and p_macd >= p_sig and macd < macd_sig
    )

    return {
        "Symbol": symbol,
        "Company": get_company_name(symbol),
        "Sector": INDIAN_STOCKS_UNIVERSE.get(symbol, ("", "Equity"))[1],
        "Price (₹)": round(price, 2),
        "1D Change (%)": round(chg_1d, 2),
        "5D Momentum (%)": round(chg_5d, 2),
        "RSI (14)": round(rsi, 2) if rsi is not None else None,
        "EMA 20 (₹)": round(ema20, 2) if ema20 is not None else None,
        "EMA 50 (₹)": round(ema50, 2) if ema50 is not None else None,
        "Above EMA 50": bool(ema50 is not None and price > ema50),
        "Bullish MACD Cross": bullish_macd_cross,
        "Bearish MACD Cross": bearish_macd_cross,
        "MACD > Signal": bool(macd is not None and macd_sig is not None and macd > macd_sig),
        "Volume": volume,
        "Vol Ratio": round(vol_ratio, 2),
    }


def fetch_screener_universe(demo_mode: bool = False) -> dict[str, Any]:
    """Compute technical screener snapshot across all stocks in INDIAN_STOCKS_UNIVERSE."""
    cache_key = f"screener:{demo_mode}"
    cached = _SCREENER_CACHE.get(cache_key)
    if cached and time.time() < cached[0]:
        return cached[1]

    symbols = list(INDIAN_STOCKS_UNIVERSE.keys())
    rows: list[dict[str, Any]] = []
    source = "Yahoo Finance (yfinance) — Delayed / Historical Daily"
    data_ts = "N/A"

    if demo_mode:
        source = "DEMO SAMPLE DATA (Simulated — Not Real Market Data)"
        for sym in symbols:
            df = _generate_demo_ohlcv(sym, bars=120, intraday=False)
            data_ts = pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d (Simulated)")
            row = _build_screener_row(sym, df)
            if row:
                rows.append(row)
    elif not YFINANCE_AVAILABLE or yf is None:
        return {
            "df": pd.DataFrame(),
            "source": "Unavailable",
            "data_timestamp": "N/A",
            "fetched_at": _ist_now_str(),
            "is_demo": False,
            "error": "yfinance is not installed.",
        }
    else:
        try:
            raw = yf.download(
                tickers=symbols,
                period="6mo",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=False,
            )
            if raw is None or raw.empty:
                return {
                    "df": pd.DataFrame(),
                    "source": source,
                    "data_timestamp": "N/A",
                    "fetched_at": _ist_now_str(),
                    "is_demo": False,
                    "error": "No screener data returned by Yahoo Finance.",
                }
            for sym in symbols:
                try:
                    sub = raw[sym].dropna(subset=["Close"]) if isinstance(raw.columns, pd.MultiIndex) else raw.dropna(subset=["Close"])
                    if sub.empty:
                        continue
                    data_ts = pd.Timestamp(sub.index[-1]).strftime("%Y-%m-%d (Market Close)")
                    row = _build_screener_row(sym, sub)
                    if row:
                        rows.append(row)
                except Exception:
                    continue
        except Exception as exc:
            return {
                "df": pd.DataFrame(),
                "source": source,
                "data_timestamp": "N/A",
                "fetched_at": _ist_now_str(),
                "is_demo": False,
                "error": f"Screener data download failed: {exc}",
            }

    df_out = pd.DataFrame(rows)
    payload = {
        "df": df_out,
        "source": source,
        "data_timestamp": data_ts,
        "fetched_at": _ist_now_str(),
        "is_demo": demo_mode,
        "error": None if not df_out.empty else "No stocks had sufficient history for screening.",
    }
    _SCREENER_CACHE[cache_key] = (time.time() + HISTORY_CACHE_TTL, payload)
    return payload


def filter_screener_df(
    df: pd.DataFrame,
    selected_filters: list[str],
    match_all: bool = True,
    sector: str = "All",
    vol_threshold: float = 1.5,
) -> pd.DataFrame:
    """Apply user-chosen technical filters to the screener DataFrame."""
    if df is None or df.empty:
        return pd.DataFrame()

    filtered = df.copy()
    if sector and sector != "All":
        filtered = filtered[filtered["Sector"] == sector]

    if not selected_filters or filtered.empty:
        return filtered.reset_index(drop=True)

    masks: list[pd.Series] = []
    for f in selected_filters:
        if f == "RSI below 30 (Oversold)":
            masks.append(filtered["RSI (14)"].notna() & (filtered["RSI (14)"] < 30))
        elif f == "RSI above 70 (Overbought)":
            masks.append(filtered["RSI (14)"].notna() & (filtered["RSI (14)"] > 70))
        elif f == "Price above EMA 50":
            masks.append(filtered["Above EMA 50"] == True)  # noqa: E712
        elif f == "Price below EMA 50":
            masks.append(filtered["Above EMA 50"] == False)  # noqa: E712
        elif f == "Bullish MACD crossover":
            masks.append(filtered["Bullish MACD Cross"] == True)  # noqa: E712
        elif f == "Bearish MACD crossover":
            masks.append(filtered["Bearish MACD Cross"] == True)  # noqa: E712
        elif f == "High trading volume":
            masks.append(filtered["Vol Ratio"] >= vol_threshold)
        elif f == "Positive price momentum":
            masks.append((filtered["1D Change (%)"] > 0) & (filtered["5D Momentum (%)"] > 0))

    if not masks:
        return filtered.reset_index(drop=True)

    combined = masks[0]
    for m in masks[1:]:
        combined = (combined & m) if match_all else (combined | m)

    return filtered[combined].reset_index(drop=True)

