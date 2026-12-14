"""
Market Data Integration for TradeMind AI.
Fetches delayed/historical Indian market data (NSE, BSE, NIFTY 50, BANK NIFTY, SENSEX)
via yfinance with TTL caching, strict timestamp/source provenance, and an explicit
opt-in Demo Sample Mode (never disguised as real/live data).
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import (
    CURRENCY_COMMODITY_BENCHMARKS,
    GLOBAL_INDICES,
    HISTORY_CACHE_TTL,
    INDIAN_INDICES,
    INDIAN_STOCKS_UNIVERSE,
    INFO_CACHE_TTL,
    IST_TIMEZONE,
    MOVERS_CACHE_TTL,
    NSE_CLOSE_HOUR,
    NSE_CLOSE_MINUTE,
    NSE_HOLIDAYS,
    NSE_OPEN_HOUR,
    NSE_OPEN_MINUTE,
    PRE_OPEN_START_HOUR,
    PRE_OPEN_START_MINUTE,
    QUOTE_CACHE_TTL,
    TIMEFRAME_CONFIG,
)
from providers import (
    DATA_STATUS_DELAYED,
    DATA_STATUS_EOD,
    DATA_STATUS_SIMULATED,
    DATA_STATUS_UNAVAILABLE,
)

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    yf = None  # type: ignore
    YFINANCE_AVAILABLE = False

IST = ZoneInfo(IST_TIMEZONE)

# Simple thread-safe-enough in-process TTL cache: key -> (expiry_epoch, value)
_CACHE: dict[str, tuple[float, Any]] = {}


def _cache_get(key: str) -> Any | None:
    entry = _CACHE.get(key)
    if entry is None:
        return None
    expires_at, val = entry
    if time.time() > expires_at:
        _CACHE.pop(key, None)
        return None
    return val


def _cache_set(key: str, val: Any, ttl: int) -> None:
    _CACHE[key] = (time.time() + ttl, val)


def clear_market_cache() -> None:
    _CACHE.clear()


def _ist_now_str() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def get_market_status(now: datetime | None = None) -> dict[str, str]:
    """
    Determine current NSE/BSE cash market status in IST.
    """
    current = now.astimezone(IST) if now else datetime.now(IST)
    today = current.date()
    weekday = current.weekday()  # 0=Mon .. 6=Sun
    hm = (current.hour, current.minute)

    if weekday >= 5:
        return {
            "status": "CLOSED",
            "reason": "Weekend (NSE & BSE closed Saturday–Sunday)",
            "ist_now": current.strftime("%Y-%m-%d %H:%M:%S IST"),
        }
    if today in NSE_HOLIDAYS:
        return {
            "status": "CLOSED",
            "reason": "Exchange Holiday (verify official NSE/BSE holiday circular)",
            "ist_now": current.strftime("%Y-%m-%d %H:%M:%S IST"),
        }
    if (PRE_OPEN_START_HOUR, PRE_OPEN_START_MINUTE) <= hm < (NSE_OPEN_HOUR, NSE_OPEN_MINUTE):
        return {
            "status": "PRE-OPEN",
            "reason": "NSE Pre-Open Call Auction (09:00–09:15 IST)",
            "ist_now": current.strftime("%Y-%m-%d %H:%M:%S IST"),
        }
    if (NSE_OPEN_HOUR, NSE_OPEN_MINUTE) <= hm <= (NSE_CLOSE_HOUR, NSE_CLOSE_MINUTE):
        return {
            "status": "OPEN",
            "reason": "Regular Trading Session (09:15–15:30 IST)",
            "ist_now": current.strftime("%Y-%m-%d %H:%M:%S IST"),
        }
    return {
        "status": "CLOSED",
        "reason": "After Market Hours (Regular session: 09:15–15:30 IST)",
        "ist_now": current.strftime("%Y-%m-%d %H:%M:%S IST"),
    }


def normalize_indian_symbol(raw: str) -> str:
    """Normalize user input into a Yahoo Finance Indian ticker when suffix is missing."""
    sym = raw.strip().upper()
    if not sym:
        return "RELIANCE.NS"
    if sym.startswith("^") or sym.endswith(".NS") or sym.endswith(".BO"):
        return sym
    # Check index aliases
    alias_map = {
        "NIFTY": "^NSEI",
        "NIFTY 50": "^NSEI",
        "NIFTY50": "^NSEI",
        "BANKNIFTY": "^NSEBANK",
        "BANK NIFTY": "^NSEBANK",
        "SENSEX": "^BSESN",
        "INDIAVIX": "^INDIAVIX",
        "INDIA VIX": "^INDIAVIX",
    }
    if sym in alias_map:
        return alias_map[sym]
    return f"{sym}.NS"


def get_company_name(symbol: str) -> str:
    """Look up a friendly company/index name from curated directories."""
    norm = symbol.strip().upper()
    for name, meta in INDIAN_INDICES.items():
        if meta["symbol"] == norm:
            return name
    if norm in INDIAN_STOCKS_UNIVERSE:
        return INDIAN_STOCKS_UNIVERSE[norm][0]
    return norm.replace(".NS", "").replace(".BO", "")


def search_stocks(query: str, limit: int = 15) -> list[dict[str, str]]:
    """
    Search Indian indices and stocks by company name, ticker symbol, or sector.
    Falls back to yfinance.Search (if available) or direct NSE/BSE symbol formatting.
    """
    q = (query or "").strip()
    results: list[dict[str, str]] = []
    seen: set[str] = set()

    # Include indices + universe
    entries: list[dict[str, str]] = []
    for name, meta in INDIAN_INDICES.items():
        entries.append({
            "symbol": meta["symbol"],
            "name": name,
            "sector": "Market Index",
            "exchange": meta["exchange"],
        })
    for sym, (name, sector) in INDIAN_STOCKS_UNIVERSE.items():
        entries.append({
            "symbol": sym,
            "name": name,
            "sector": sector,
            "exchange": "NSE",
        })

    if not q:
        return entries[:limit]

    q_lower = q.lower()
    # Exact ticker prefix / match first, then substring match
    scored: list[tuple[int, dict[str, str]]] = []
    for item in entries:
        sym_clean = item["symbol"].lower().replace(".ns", "").replace(".bo", "")
        name_lower = item["name"].lower()
        sector_lower = item["sector"].lower()
        if sym_clean == q_lower or item["symbol"].lower() == q_lower:
            scored.append((0, item))
        elif sym_clean.startswith(q_lower) or name_lower.startswith(q_lower):
            scored.append((1, item))
        elif q_lower in sym_clean or q_lower in name_lower or q_lower in sector_lower:
            scored.append((2, item))

    scored.sort(key=lambda x: x[0])
    for _, item in scored[:limit]:
        results.append(item)
        seen.add(item["symbol"])

    # If few local matches and yfinance supports Search, try remote search filtered to Indian exchanges
    if len(results) < 5 and YFINANCE_AVAILABLE and hasattr(yf, "Search"):
        try:
            cache_key = f"search:{q_lower}"
            remote = _cache_get(cache_key)
            if remote is None:
                sr = yf.Search(q, max_results=10)
                remote = getattr(sr, "quotes", []) or []
                _cache_set(cache_key, remote, INFO_CACHE_TTL)
            for quote in remote:
                sym = str(quote.get("symbol", "")).upper()
                if not sym or sym in seen:
                    continue
                if sym.endswith(".NS") or sym.endswith(".BO") or sym in {"^NSEI", "^NSEBANK", "^BSESN"}:
                    results.append({
                        "symbol": sym,
                        "name": str(quote.get("longname") or quote.get("shortname") or sym),
                        "sector": str(quote.get("sector") or quote.get("quoteType") or "Equity"),
                        "exchange": "BSE" if sym.endswith(".BO") else "NSE",
                    })
                    seen.add(sym)
                    if len(results) >= limit:
                        break
        except Exception:
            pass

    # If still no exact match, offer direct NSE/BSE symbol option so user can look up any ticker
    norm_ns = normalize_indian_symbol(q)
    if norm_ns not in seen and len(q) >= 2:
        results.append({
            "symbol": norm_ns,
            "name": f"Direct Lookup ({norm_ns})",
            "sector": "Custom Ticker",
            "exchange": "BSE" if norm_ns.endswith(".BO") else "NSE",
        })

    return results[:limit]


# ---------------------------------------------------------------------------
# Explicit Demo Sample Data Generator (only used when user enables Demo Mode)
# ---------------------------------------------------------------------------

def _generate_demo_ohlcv(symbol: str, bars: int = 250, intraday: bool = False) -> pd.DataFrame:
    """
    Generate deterministic synthetic OHLCV sample data for offline demonstration ONLY.
    Always marked is_demo=True and never presented as real market data.
    """
    seed = abs(hash(symbol)) % (2**31)
    rng = np.random.default_rng(seed)

    base_prices = {
        "^NSEI": 24350.0,
        "^NSEBANK": 52100.0,
        "^BSESN": 80200.0,
        "^INDIAVIX": 14.2,
        "RELIANCE.NS": 1290.0,
        "TCS.NS": 4120.0,
        "HDFCBANK.NS": 1760.0,
        "INFY.NS": 1880.0,
        "ICICIBANK.NS": 1295.0,
        "SBIN.NS": 835.0,
    }
    start_price = base_prices.get(symbol.upper(), 1000.0 + (seed % 1500))

    now_ist = datetime.now(IST).replace(second=0, microsecond=0)
    if intraday:
        # 5-min bars for latest weekday session
        idx = pd.date_range(end=now_ist, periods=bars, freq="5min")
        vol_scale = 0.0025
    else:
        idx = pd.bdate_range(end=now_ist.date(), periods=bars)
        vol_scale = 0.014

    drift = rng.normal(0.0003, vol_scale, size=bars)
    close = start_price * np.exp(np.cumsum(drift))
    open_p = close * (1 + rng.normal(0, vol_scale * 0.4, size=bars))
    high = np.maximum(open_p, close) * (1 + np.abs(rng.normal(0, vol_scale * 0.5, size=bars)))
    low = np.minimum(open_p, close) * (1 - np.abs(rng.normal(0, vol_scale * 0.5, size=bars)))
    volume = rng.integers(350_000, 4_500_000, size=bars) if not symbol.startswith("^") else np.zeros(bars)

    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


def _format_df_index_ist(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        if out.index.tz is not None:
            out.index = out.index.tz_convert(IST)
        # Keep clean OHLCV columns
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in out.columns]
    out = out[cols].dropna(subset=["Close"])
    return out


# ---------------------------------------------------------------------------
# Historical & Quote Data Fetchers
# ---------------------------------------------------------------------------

def get_stock_history(
    symbol: str,
    timeframe: str = "1 Year",
    demo_mode: bool = False,
) -> dict[str, Any]:
    """
    Fetch historical OHLCV data for a symbol and timeframe.
    Returns dict with df, source, data_timestamp, fetched_at, is_delayed, is_demo, error.
    """
    norm_sym = normalize_indian_symbol(symbol)
    tf_cfg = TIMEFRAME_CONFIG.get(timeframe, TIMEFRAME_CONFIG["1 Year"])

    if demo_mode:
        intraday = tf_cfg["interval"] in ("5m", "15m", "30m", "60m")
        bars = 75 if timeframe in ("1 Day", "5 Minutes") else (120 if timeframe in ("1 Week", "15 Minutes", "30 Minutes") else 252)
        df = _generate_demo_ohlcv(norm_sym, bars=bars, intraday=intraday)
        ts = pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d %H:%M IST")
        return {
            "symbol": norm_sym,
            "df": df,
            "source": "DEMO SAMPLE DATA (Simulated — Not Real Market Data)",
            "data_status": DATA_STATUS_SIMULATED,
            "data_timestamp": ts,
            "fetched_at": _ist_now_str(),
            "is_delayed": True,
            "is_demo": True,
            "error": None,
        }

    if not YFINANCE_AVAILABLE:
        return {
            "symbol": norm_sym,
            "df": pd.DataFrame(),
            "source": "Unavailable",
            "data_status": DATA_STATUS_UNAVAILABLE,
            "data_timestamp": "N/A",
            "fetched_at": _ist_now_str(),
            "is_delayed": True,
            "is_demo": False,
            "error": "yfinance package is not installed. Run `pip install yfinance` or enable Demo Mode in Settings.",
        }

    cache_key = f"hist:{norm_sym}:{timeframe}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        ticker = yf.Ticker(norm_sym)
        raw = ticker.history(
            period=tf_cfg["period"],
            interval=tf_cfg["interval"],
            auto_adjust=False,
        )
        df = _format_df_index_ist(raw)

        if not df.empty and tf_cfg.get("resample"):
            agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
            df = df.resample(str(tf_cfg["resample"])).agg(agg).dropna(subset=["Close"])

        if not df.empty:
            if tf_cfg.get("slice_latest_day"):
                latest_date = pd.Timestamp(df.index[-1]).date()
                df = df[pd.Series(df.index).dt.date.values == latest_date]
            elif tf_cfg.get("slice_days"):
                cutoff = pd.Timestamp(df.index[-1]) - timedelta(days=int(tf_cfg["slice_days"]))
                df = df[df.index >= cutoff]

        if df.empty:
            return {
                "symbol": norm_sym,
                "df": pd.DataFrame(),
                "source": "Yahoo Finance (yfinance)",
                "data_status": DATA_STATUS_UNAVAILABLE,
                "data_timestamp": "N/A",
                "fetched_at": _ist_now_str(),
                "is_delayed": True,
                "is_demo": False,
                "error": f"No historical market data returned for `{norm_sym}` ({timeframe}). Verify ticker symbol or network connectivity.",
            }

        is_intraday = tf_cfg["interval"] in ("5m", "15m", "30m", "60m", "1h")
        last_ts = pd.Timestamp(df.index[-1])
        ts_str = (
            last_ts.strftime("%Y-%m-%d %H:%M IST")
            if is_intraday
            else last_ts.strftime("%Y-%m-%d (Market Close)")
        )
        status_label = DATA_STATUS_DELAYED if is_intraday else DATA_STATUS_EOD
        payload = {
            "symbol": norm_sym,
            "df": df,
            "source": "Yahoo Finance (yfinance) — Delayed / Historical EOD",
            "data_status": status_label,
            "data_timestamp": ts_str,
            "fetched_at": _ist_now_str(),
            "is_delayed": True,
            "is_demo": False,
            "error": None,
        }
        ttl = QUOTE_CACHE_TTL if is_intraday else HISTORY_CACHE_TTL
        _cache_set(cache_key, payload, ttl)
        return payload

    except Exception as exc:
        return {
            "symbol": norm_sym,
            "df": pd.DataFrame(),
            "source": "Yahoo Finance (yfinance)",
            "data_timestamp": "N/A",
            "fetched_at": _ist_now_str(),
            "is_delayed": True,
            "is_demo": False,
            "error": f"Market data request failed for `{norm_sym}`: {exc}",
        }


def get_stock_history_range(
    symbol: str,
    start_date: str,
    end_date: str,
    demo_mode: bool = False,
) -> dict[str, Any]:
    """Fetch daily OHLCV history for an explicit date range (used by Backtesting)."""
    norm_sym = normalize_indian_symbol(symbol)
    if demo_mode:
        df = _generate_demo_ohlcv(norm_sym, bars=365, intraday=False)
        mask = (df.index.date >= pd.to_datetime(start_date).date()) & (
            df.index.date <= pd.to_datetime(end_date).date()
        )
        sliced = df[mask]
        if sliced.empty:
            sliced = df.tail(180)
        return {
            "symbol": norm_sym,
            "df": sliced,
            "source": "DEMO SAMPLE DATA (Simulated — Not Real Market Data)",
            "data_timestamp": pd.Timestamp(sliced.index[-1]).strftime("%Y-%m-%d"),
            "fetched_at": _ist_now_str(),
            "is_delayed": True,
            "is_demo": True,
            "error": None,
        }

    if not YFINANCE_AVAILABLE:
        return {"symbol": norm_sym, "df": pd.DataFrame(), "error": "yfinance not installed.", "is_demo": False, "is_delayed": True, "source": "Unavailable", "data_timestamp": "N/A", "fetched_at": _ist_now_str()}

    cache_key = f"range:{norm_sym}:{start_date}:{end_date}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        ticker = yf.Ticker(norm_sym)
        raw = ticker.history(start=start_date, end=end_date, interval="1d", auto_adjust=False)
        df = _format_df_index_ist(raw)
        if df.empty:
            return {
                "symbol": norm_sym,
                "df": pd.DataFrame(),
                "source": "Yahoo Finance (yfinance)",
                "data_timestamp": "N/A",
                "fetched_at": _ist_now_str(),
                "is_delayed": True,
                "is_demo": False,
                "error": f"No historical bars found for {norm_sym} between {start_date} and {end_date}.",
            }
        payload = {
            "symbol": norm_sym,
            "df": df,
            "source": "Yahoo Finance (yfinance) — Historical Daily",
            "data_timestamp": pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d"),
            "fetched_at": _ist_now_str(),
            "is_delayed": True,
            "is_demo": False,
            "error": None,
        }
        _cache_set(cache_key, payload, HISTORY_CACHE_TTL)
        return payload
    except Exception as exc:
        return {
            "symbol": norm_sym,
            "df": pd.DataFrame(),
            "source": "Yahoo Finance (yfinance)",
            "data_timestamp": "N/A",
            "fetched_at": _ist_now_str(),
            "is_delayed": True,
            "is_demo": False,
            "error": f"Failed to load historical range for {norm_sym}: {exc}",
        }


def get_stock_quote_and_info(symbol: str, demo_mode: bool = False) -> dict[str, Any]:
    """
    Fetch latest available price, change, volume, 52W range, market cap, and company profile.
    """
    norm_sym = normalize_indian_symbol(symbol)
    fallback_name = get_company_name(norm_sym)

    if demo_mode:
        df = _generate_demo_ohlcv(norm_sym, bars=252, intraday=False)
        last_close = float(df["Close"].iloc[-1])
        prev_close = float(df["Close"].iloc[-2])
        change = last_close - prev_close
        pct = (change / prev_close) * 100.0
        sector = INDIAN_STOCKS_UNIVERSE.get(norm_sym, (fallback_name, "Indian Equity"))[1]
        return {
            "symbol": norm_sym,
            "company_name": fallback_name,
            "latest_price": round(last_close, 2),
            "prev_close": round(prev_close, 2),
            "change": round(change, 2),
            "change_pct": round(pct, 2),
            "day_high": round(float(df["High"].iloc[-1]), 2),
            "day_low": round(float(df["Low"].iloc[-1]), 2),
            "volume": int(df["Volume"].iloc[-1]),
            "week_52_high": round(float(df["High"].max()), 2),
            "week_52_low": round(float(df["Low"].min()), 2),
            "market_cap": None,
            "pe_ratio": None,
            "sector": sector,
            "industry": sector,
            "exchange": "BSE" if norm_sym.endswith(".BO") else "NSE",
            "currency": "INR",
            "summary": f"Demo sample profile for {fallback_name} ({norm_sym}). Enable live internet connection and disable Demo Mode to load real company fundamentals.",
            "source": "DEMO SAMPLE DATA (Simulated — Not Real Market Data)",
            "data_timestamp": pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d (Simulated)"),
            "fetched_at": _ist_now_str(),
            "is_delayed": True,
            "is_demo": True,
            "error": None,
        }

    cache_key = f"quote_info:{norm_sym}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    hist_res = get_stock_history(norm_sym, timeframe="1 Year", demo_mode=False)
    df = hist_res["df"]
    if hist_res["error"] or df.empty:
        return {
            "symbol": norm_sym,
            "company_name": fallback_name,
            "latest_price": None,
            "prev_close": None,
            "change": None,
            "change_pct": None,
            "day_high": None,
            "day_low": None,
            "volume": None,
            "week_52_high": None,
            "week_52_low": None,
            "market_cap": None,
            "pe_ratio": None,
            "sector": "Unavailable",
            "industry": "Unavailable",
            "exchange": "BSE" if norm_sym.endswith(".BO") else "NSE",
            "currency": "INR",
            "summary": "Company information unavailable.",
            "source": hist_res["source"],
            "data_timestamp": hist_res["data_timestamp"],
            "fetched_at": _ist_now_str(),
            "is_delayed": True,
            "is_demo": False,
            "error": hist_res["error"] or "No price history found.",
        }

    latest_price = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else float(df["Open"].iloc[-1])
    change = latest_price - prev_close
    pct = (change / prev_close) * 100.0 if prev_close else 0.0

    info: dict[str, Any] = {}
    try:
        info = yf.Ticker(norm_sym).info or {}
    except Exception:
        info = {}

    w52_high = info.get("fiftyTwoWeekHigh") or float(df["High"].tail(252).max())
    w52_low = info.get("fiftyTwoWeekLow") or float(df["Low"].tail(252).min())
    vol_val = int(df["Volume"].iloc[-1]) if "Volume" in df.columns and pd.notna(df["Volume"].iloc[-1]) else info.get("volume")

    payload = {
        "symbol": norm_sym,
        "company_name": info.get("longName") or info.get("shortName") or fallback_name,
        "latest_price": round(latest_price, 2),
        "prev_close": round(prev_close, 2),
        "change": round(change, 2),
        "change_pct": round(pct, 2),
        "day_high": round(float(df["High"].iloc[-1]), 2),
        "day_low": round(float(df["Low"].iloc[-1]), 2),
        "volume": int(vol_val) if vol_val is not None else None,
        "week_52_high": round(float(w52_high), 2) if w52_high else None,
        "week_52_low": round(float(w52_low), 2) if w52_low else None,
        "market_cap": info.get("marketCap"),
        "pe_ratio": round(float(info["trailingPE"]), 2) if info.get("trailingPE") else None,
        "sector": info.get("sector") or INDIAN_STOCKS_UNIVERSE.get(norm_sym, ("", "N/A"))[1],
        "industry": info.get("industry") or "N/A",
        "exchange": info.get("exchange") or ("BSE" if norm_sym.endswith(".BO") else "NSE"),
        "currency": info.get("currency") or "INR",
        "summary": info.get("longBusinessSummary") or "Company profile summary not provided by data source.",
        "source": hist_res["source"],
        "data_status": hist_res.get("data_status", DATA_STATUS_EOD),
        "data_timestamp": hist_res["data_timestamp"],
        "fetched_at": _ist_now_str(),
        "is_delayed": True,
        "is_demo": False,
        "error": None,
    }
    _cache_set(cache_key, payload, QUOTE_CACHE_TTL)
    return payload


def get_indices_overview(demo_mode: bool = False) -> dict[str, Any]:
    """Fetch overview metrics for NIFTY 50, SENSEX, BANK NIFTY, NIFTY NEXT 50, NIFTY MIDCAP, and INDIA VIX."""
    cache_key = f"indices:{demo_mode}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    items: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for name, meta in INDIAN_INDICES.items():
        sym = meta["symbol"]
        res = get_stock_history(sym, timeframe="1 Month", demo_mode=demo_mode)
        df = res["df"]
        if df.empty:
            errors.append(f"{name}: {res.get('error', 'No data')}")
            items[name] = {
                "name": name,
                "symbol": sym,
                "exchange": meta["exchange"],
                "price": None,
                "change": None,
                "change_pct": None,
                "high": None,
                "low": None,
                "data_timestamp": "N/A",
                "data_status": DATA_STATUS_UNAVAILABLE,
                "source": res["source"],
                "is_demo": demo_mode,
                "error": res.get("error"),
            }
            continue

        last = float(df["Close"].iloc[-1])
        prev = float(df["Close"].iloc[-2]) if len(df) >= 2 else float(df["Open"].iloc[-1])
        chg = last - prev
        pct = (chg / prev) * 100.0 if prev else 0.0
        items[name] = {
            "name": name,
            "symbol": sym,
            "exchange": meta["exchange"],
            "price": round(last, 2),
            "change": round(chg, 2),
            "change_pct": round(pct, 2),
            "high": round(float(df["High"].iloc[-1]), 2),
            "low": round(float(df["Low"].iloc[-1]), 2),
            "data_timestamp": res["data_timestamp"],
            "data_status": res.get("data_status", DATA_STATUS_SIMULATED if demo_mode else DATA_STATUS_EOD),
            "source": res["source"],
            "is_demo": res["is_demo"],
            "df": df,
            "error": None,
        }

    result = {
        "indices": items,
        "fetched_at": _ist_now_str(),
        "is_demo": demo_mode,
        "errors": errors,
    }
    _cache_set(cache_key, result, QUOTE_CACHE_TTL)
    return result


def get_market_movers(
    demo_mode: bool = False,
    tickers: list[str] | None = None,
) -> dict[str, Any]:
    """
    Fetch Top Gainers, Top Losers, Most Active Stocks, and Market Breadth across
    the curated NIFTY 50 equity universe.
    """
    universe = tickers or list(INDIAN_STOCKS_UNIVERSE.keys())[:30]
    cache_key = f"movers:{demo_mode}:{len(universe)}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    rows: list[dict[str, Any]] = []
    latest_ts = "N/A"
    source_label = "Yahoo Finance (yfinance) — Delayed / Historical EOD"

    if demo_mode:
        source_label = "DEMO SAMPLE DATA (Simulated — Not Real Market Data)"
        for sym in universe:
            df = _generate_demo_ohlcv(sym, bars=10, intraday=False)
            last_p = float(df["Close"].iloc[-1])
            prev_p = float(df["Close"].iloc[-2])
            chg = last_p - prev_p
            pct = (chg / prev_p) * 100.0
            vol = int(df["Volume"].iloc[-1])
            latest_ts = pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d (Simulated)")
            rows.append({
                "Symbol": sym,
                "Company": get_company_name(sym),
                "Sector": INDIAN_STOCKS_UNIVERSE.get(sym, ("", "Equity"))[1],
                "Last Price (₹)": round(last_p, 2),
                "Change (₹)": round(chg, 2),
                "Change (%)": round(pct, 2),
                "Volume": vol,
                "Turnover Est (₹ Cr)": round((last_p * vol) / 1e7, 2),
            })
    elif not YFINANCE_AVAILABLE:
        return {
            "rows_df": pd.DataFrame(),
            "top_gainers": pd.DataFrame(),
            "top_losers": pd.DataFrame(),
            "most_active": pd.DataFrame(),
            "advances": 0,
            "declines": 0,
            "unchanged": 0,
            "market_trend": "Unavailable",
            "source": "Unavailable",
            "data_timestamp": "N/A",
            "fetched_at": _ist_now_str(),
            "is_demo": False,
            "error": "yfinance is not installed.",
        }
    else:
        try:
            raw = yf.download(
                tickers=universe,
                period="5d",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=False,
            )
            if raw is None or raw.empty:
                return {
                    "rows_df": pd.DataFrame(),
                    "top_gainers": pd.DataFrame(),
                    "top_losers": pd.DataFrame(),
                    "most_active": pd.DataFrame(),
                    "advances": 0,
                    "declines": 0,
                    "unchanged": 0,
                    "market_trend": "Unavailable",
                    "source": source_label,
                    "data_timestamp": "N/A",
                    "fetched_at": _ist_now_str(),
                    "is_demo": False,
                    "error": "Unable to download market movers batch data from Yahoo Finance.",
                }

            for sym in universe:
                try:
                    sub = raw[sym].dropna(subset=["Close"]) if isinstance(raw.columns, pd.MultiIndex) else raw.dropna(subset=["Close"])
                    if len(sub) < 2:
                        continue
                    last_p = float(sub["Close"].iloc[-1])
                    prev_p = float(sub["Close"].iloc[-2])
                    chg = last_p - prev_p
                    pct = (chg / prev_p) * 100.0 if prev_p else 0.0
                    vol = int(sub["Volume"].iloc[-1]) if pd.notna(sub["Volume"].iloc[-1]) else 0
                    latest_ts = pd.Timestamp(sub.index[-1]).strftime("%Y-%m-%d (Market Close)")
                    rows.append({
                        "Symbol": sym,
                        "Company": get_company_name(sym),
                        "Sector": INDIAN_STOCKS_UNIVERSE.get(sym, ("", "Equity"))[1],
                        "Last Price (₹)": round(last_p, 2),
                        "Change (₹)": round(chg, 2),
                        "Change (%)": round(pct, 2),
                        "Volume": vol,
                        "Turnover Est (₹ Cr)": round((last_p * vol) / 1e7, 2),
                    })
                except Exception:
                    continue
        except Exception as exc:
            return {
                "rows_df": pd.DataFrame(),
                "top_gainers": pd.DataFrame(),
                "top_losers": pd.DataFrame(),
                "most_active": pd.DataFrame(),
                "advances": 0,
                "declines": 0,
                "unchanged": 0,
                "market_trend": "Unavailable",
                "source": source_label,
                "data_timestamp": "N/A",
                "fetched_at": _ist_now_str(),
                "is_demo": False,
                "error": f"Failed to fetch market movers: {exc}",
            }

    if not rows:
        return {
            "rows_df": pd.DataFrame(),
            "top_gainers": pd.DataFrame(),
            "top_losers": pd.DataFrame(),
            "most_active": pd.DataFrame(),
            "advances": 0,
            "declines": 0,
            "unchanged": 0,
            "market_trend": "Unavailable",
            "source": source_label,
            "data_timestamp": latest_ts,
            "fetched_at": _ist_now_str(),
            "is_demo": demo_mode,
            "error": "No valid stock rows returned for market movers.",
        }

    df_all = pd.DataFrame(rows)
    advances = int((df_all["Change (%)"] > 0.05).sum())
    declines = int((df_all["Change (%)"] < -0.05).sum())
    unchanged = int(len(df_all) - advances - declines)

    avg_pct = float(df_all["Change (%)"].mean())
    if avg_pct >= 0.35 and advances > declines * 1.25:
        market_trend = "Bullish"
    elif avg_pct <= -0.35 and declines > advances * 1.25:
        market_trend = "Bearish"
    else:
        market_trend = "Sideways"

    top_gainers = df_all.sort_values("Change (%)", ascending=False).head(8).reset_index(drop=True)
    top_losers = df_all.sort_values("Change (%)", ascending=True).head(8).reset_index(drop=True)
    most_active = (
        df_all[df_all["Volume"] > 0]
        .sort_values("Turnover Est (₹ Cr)", ascending=False)
        .head(8)
        .reset_index(drop=True)
    )

    payload = {
        "rows_df": df_all,
        "top_gainers": top_gainers,
        "top_losers": top_losers,
        "most_active": most_active,
        "advances": advances,
        "declines": declines,
        "unchanged": unchanged,
        "avg_change_pct": round(avg_pct, 2),
        "market_trend": market_trend,
        "source": source_label,
        "data_status": DATA_STATUS_SIMULATED if demo_mode else DATA_STATUS_EOD,
        "data_timestamp": latest_ts,
        "fetched_at": _ist_now_str(),
        "is_demo": demo_mode,
        "error": None,
    }
    _cache_set(cache_key, payload, MOVERS_CACHE_TTL)
    return payload


def get_global_macro_overview(demo_mode: bool = False) -> dict[str, Any]:
    """Fetch global market indices and currency/commodity benchmarks."""
    cache_key = f"global_macro:{demo_mode}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    global_list: list[dict[str, Any]] = []
    macro_list: list[dict[str, Any]] = []

    for label, meta in GLOBAL_INDICES.items():
        res = get_stock_history(meta["symbol"], timeframe="1 Month", demo_mode=demo_mode)
        df = res.get("df", pd.DataFrame())
        if df.empty or len(df) < 2:
            global_list.append({
                "name": label,
                "symbol": meta["symbol"],
                "region": meta["region"],
                "price": None,
                "change_pct": None,
                "data_status": DATA_STATUS_UNAVAILABLE,
                "data_timestamp": "N/A",
            })
            continue
        last = float(df["Close"].iloc[-1])
        prev = float(df["Close"].iloc[-2])
        pct = ((last - prev) / prev) * 100.0 if prev else 0.0
        global_list.append({
            "name": label,
            "symbol": meta["symbol"],
            "region": meta["region"],
            "price": round(last, 2),
            "change_pct": round(pct, 2),
            "data_status": res.get("data_status", DATA_STATUS_EOD),
            "data_timestamp": res.get("data_timestamp", "N/A"),
        })

    for label, meta in CURRENCY_COMMODITY_BENCHMARKS.items():
        res = get_stock_history(meta["symbol"], timeframe="1 Month", demo_mode=demo_mode)
        df = res.get("df", pd.DataFrame())
        if df.empty or len(df) < 2:
            macro_list.append({
                "name": label,
                "symbol": meta["symbol"],
                "unit": meta["unit"],
                "price": None,
                "change_pct": None,
                "data_status": DATA_STATUS_UNAVAILABLE,
                "data_timestamp": "N/A",
            })
            continue
        last = float(df["Close"].iloc[-1])
        prev = float(df["Close"].iloc[-2])
        pct = ((last - prev) / prev) * 100.0 if prev else 0.0
        macro_list.append({
            "name": label,
            "symbol": meta["symbol"],
            "unit": meta["unit"],
            "price": round(last, 2),
            "change_pct": round(pct, 2),
            "data_status": res.get("data_status", DATA_STATUS_EOD),
            "data_timestamp": res.get("data_timestamp", "N/A"),
        })

    payload = {
        "global_indices": global_list,
        "currencies_commodities": macro_list,
        "source": "DEMO SAMPLE DATA" if demo_mode else "Yahoo Finance (yfinance) — Delayed / EOD",
        "data_status": DATA_STATUS_SIMULATED if demo_mode else DATA_STATUS_EOD,
        "fetched_at": _ist_now_str(),
    }
    _cache_set(cache_key, payload, QUOTE_CACHE_TTL)
    return payload


def _safe_float(val: Any, scale: float = 1.0, decimals: int = 2) -> float | None:
    try:
        if val is None or pd.isna(val):
            return None
        return round(float(val) * scale, decimals)
    except Exception:
        return None


def get_fundamental_data(symbol: str, demo_mode: bool = False) -> dict[str, Any]:
    """
    Retrieve verified fundamental ratios, profitability, growth, cash flow, and balance sheet
    highlights from Yahoo Finance. Never invents unavailable metrics.
    """
    norm_sym = normalize_indian_symbol(symbol)
    company_name = get_company_name(norm_sym)

    if demo_mode or not YFINANCE_AVAILABLE:
        return {
            "symbol": norm_sym,
            "company_name": company_name,
            "available": False,
            "data_status": DATA_STATUS_UNAVAILABLE,
            "source": "Unavailable in Demo/Offline Mode",
            "reporting_period": "N/A",
            "fetched_at": _ist_now_str(),
            "note": "Verified fundamental statements require live Yahoo Finance access (disable Demo Mode).",
            "valuation": {},
            "profitability": {},
            "balance_sheet": {},
            "cash_flow": {},
            "raw_statements": {},
        }

    cache_key = f"fundamentals:{norm_sym}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        tkr = yf.Ticker(norm_sym)
        info = tkr.info or {}
        if not info or (not info.get("marketCap") and not info.get("trailingPE") and not info.get("totalRevenue")):
            return {
                "symbol": norm_sym,
                "company_name": company_name,
                "available": False,
                "data_status": DATA_STATUS_UNAVAILABLE,
                "source": "Yahoo Finance (yfinance)",
                "reporting_period": "N/A",
                "fetched_at": _ist_now_str(),
                "note": f"Fundamental data not provided by Yahoo Finance for {norm_sym}.",
                "valuation": {},
                "profitability": {},
                "balance_sheet": {},
                "cash_flow": {},
                "raw_statements": {},
            }

        # Extract statement periods & compute ROCE if EBIT & Capital Employed are present
        roce_pct: float | None = None
        reporting_period = "TTM / Latest Reported"
        income_rows: list[dict[str, Any]] = []
        bs_rows: list[dict[str, Any]] = []
        cf_rows: list[dict[str, Any]] = []

        try:
            fin = tkr.financials
            bs = tkr.balance_sheet
            cf = tkr.cashflow

            if fin is not None and not fin.empty:
                latest_col = fin.columns[0]
                reporting_period = f"FY Ended {pd.Timestamp(latest_col).strftime('%Y-%m-%d')}"
                for col in fin.columns[:3]:
                    income_rows.append({
                        "period": pd.Timestamp(col).strftime("%Y-%m-%d"),
                        "total_revenue": _safe_float(fin.loc["Total Revenue", col]) if "Total Revenue" in fin.index else None,
                        "operating_income": _safe_float(fin.loc["Operating Income", col]) if "Operating Income" in fin.index else None,
                        "net_income": _safe_float(fin.loc["Net Income", col]) if "Net Income" in fin.index else None,
                    })

            if bs is not None and not bs.empty:
                for col in bs.columns[:3]:
                    total_assets = _safe_float(bs.loc["Total Assets", col]) if "Total Assets" in bs.index else None
                    curr_liab = _safe_float(bs.loc["Current Liabilities", col]) if "Current Liabilities" in bs.index else None
                    total_debt = _safe_float(bs.loc["Total Debt", col]) if "Total Debt" in bs.index else None
                    equity = _safe_float(bs.loc["Stockholders Equity", col]) if "Stockholders Equity" in bs.index else None
                    bs_rows.append({
                        "period": pd.Timestamp(col).strftime("%Y-%m-%d"),
                        "total_assets": total_assets,
                        "current_liabilities": curr_liab,
                        "total_debt": total_debt,
                        "stockholders_equity": equity,
                    })

                if fin is not None and not fin.empty:
                    col0 = fin.columns[0]
                    bs_col0 = bs.columns[0]
                    ebit = fin.loc["EBIT", col0] if "EBIT" in fin.index else (
                        fin.loc["Operating Income", col0] if "Operating Income" in fin.index else None
                    )
                    t_assets = bs.loc["Total Assets", bs_col0] if "Total Assets" in bs.index else None
                    c_liab = bs.loc["Current Liabilities", bs_col0] if "Current Liabilities" in bs.index else None
                    if ebit is not None and t_assets is not None and c_liab is not None and pd.notna(ebit) and pd.notna(t_assets) and pd.notna(c_liab):
                        cap_employed = float(t_assets) - float(c_liab)
                        if cap_employed > 0:
                            roce_pct = round((float(ebit) / cap_employed) * 100.0, 2)

            if cf is not None and not cf.empty:
                for col in cf.columns[:3]:
                    cf_rows.append({
                        "period": pd.Timestamp(col).strftime("%Y-%m-%d"),
                        "operating_cash_flow": _safe_float(cf.loc["Operating Cash Flow", col]) if "Operating Cash Flow" in cf.index else None,
                        "free_cash_flow": _safe_float(cf.loc["Free Cash Flow", col]) if "Free Cash Flow" in cf.index else None,
                        "capital_expenditure": _safe_float(cf.loc["Capital Expenditure", col]) if "Capital Expenditure" in cf.index else None,
                    })
        except Exception:
            pass

        payload = {
            "symbol": norm_sym,
            "company_name": info.get("longName") or info.get("shortName") or company_name,
            "sector": info.get("sector") or "N/A",
            "industry": info.get("industry") or "N/A",
            "available": True,
            "data_status": DATA_STATUS_EOD,
            "source": "Yahoo Finance (yfinance) — Verified Financial Statements",
            "reporting_period": reporting_period,
            "fetched_at": _ist_now_str(),
            "valuation": {
                "market_cap": info.get("marketCap"),
                "pe_ratio": _safe_float(info.get("trailingPE")),
                "forward_pe": _safe_float(info.get("forwardPE")),
                "pb_ratio": _safe_float(info.get("priceToBook")),
                "eps_ttm": _safe_float(info.get("trailingEps")),
                "dividend_yield_pct": _safe_float(info.get("dividendYield"), scale=100.0) if info.get("dividendYield") and info.get("dividendYield") < 1 else _safe_float(info.get("dividendYield")),
            },
            "profitability": {
                "roe_pct": _safe_float(info.get("returnOnEquity"), scale=100.0),
                "roce_pct": roce_pct,
                "operating_margin_pct": _safe_float(info.get("operatingMargins"), scale=100.0),
                "net_profit_margin_pct": _safe_float(info.get("profitMargins"), scale=100.0),
                "revenue_growth_pct": _safe_float(info.get("revenueGrowth"), scale=100.0),
                "profit_growth_pct": _safe_float(info.get("earningsGrowth"), scale=100.0),
            },
            "balance_sheet": {
                "debt_to_equity": _safe_float(info.get("debtToEquity")),
                "current_ratio": _safe_float(info.get("currentRatio")),
                "total_debt": info.get("totalDebt"),
                "total_cash": info.get("totalCash"),
            },
            "cash_flow": {
                "operating_cash_flow": info.get("operatingCashflow"),
                "free_cash_flow": info.get("freeCashflow"),
            },
            "raw_statements": {
                "income": income_rows,
                "balance_sheet": bs_rows,
                "cash_flow": cf_rows,
            },
        }
        _cache_set(cache_key, payload, INFO_CACHE_TTL)
        return payload
    except Exception as exc:
        return {
            "symbol": norm_sym,
            "company_name": company_name,
            "available": False,
            "data_status": DATA_STATUS_UNAVAILABLE,
            "source": "Yahoo Finance (yfinance)",
            "reporting_period": "N/A",
            "fetched_at": _ist_now_str(),
            "note": f"Failed to load fundamentals: {exc}",
            "valuation": {},
            "profitability": {},
            "balance_sheet": {},
            "cash_flow": {},
            "raw_statements": {},
        }


