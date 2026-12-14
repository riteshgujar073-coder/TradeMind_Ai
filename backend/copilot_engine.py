"""
TradeMind AI Copilot — Tool-Calling Conversational AI Engine.
Supports Google Gemini API (REST function calling) and OpenAI API (SDK tool calling),
with 12 real backend financial tools, Hindi/English/Hinglish multilingual reasoning,
and strict no-fabrication / error-transparency guarantees.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd
import requests

import market_data
import news_analyzer
import risk_manager
import signal_generator
import stock_screener
import technical_analysis
from config import (
    get_gemini_api_key,
    get_gemini_model,
    get_openai_api_key,
    get_openai_model,
    get_preferred_ai_provider,
    is_placeholder_key,
)

try:
    from openai import OpenAI
    OPENAI_SDK_AVAILABLE = True
except ImportError:
    OpenAI = None  # type: ignore
    OPENAI_SDK_AVAILABLE = False


COPILOT_SYSTEM_PROMPT = """You are **TradeMind AI Copilot**, an expert institutional-grade Indian & global stock market research assistant.

CORE RULES & PERSONALITY:
1. **Language Adaptation**: Detect the user's language (English, Hindi, or Hinglish) and respond naturally in that SAME language/style.
2. **Mandatory Tool Grounding**: NEVER fabricate stock prices, percentages, P/E, ROE, technical indicator values, news headlines, or calculations. Whenever the user asks about any live/historical stock data, indices, fundamentals, comparisons, screeners, news, or position sizing/R:R math, ALWAYS call the appropriate backend tool(s) first.
3. **Research Reports & Deep Analysis**: When asked for a detailed stock analysis or research report, call multiple relevant tools (e.g., `analyze_stock`, `calculate_indicators`, `get_fundamental_data`, `get_market_news`) and synthesize a crisp structured report covering:
   - Price & Provenance (clearly note Delayed/EOD or Demo Sample status if flagged by the tool)
   - Technical Indicators (RSI, MACD, EMA 20/50/200, SMA, VWAP, Bollinger Bands, ADX)
   - Support & Resistance levels
   - Fundamental Metrics (P/E, P/B, EPS, ROE, ROCE, Debt-to-Equity) — explicitly state "Unavailable" for any null fields
   - Trading Setup Assessment (`BUY SETUP`, `SELL SETUP`, `HOLD`, or `WAIT`) with entry zone, stop-loss, targets, and R:R
   - Recent News Sentiment & Key Risks
4. **Formatting**: Use clean Markdown with clear headings, concise bullet points, and **Markdown financial tables** (`| Metric | Value |`) when presenting metrics, comparisons, or screener results.
5. **Honesty & Risk Discipline**: Explain concepts simply for beginners when asked. Always highlight risks and uncertainty, clearly identify unavailable data, and NEVER guarantee profits or promise returns. Frame setups as educational market analysis, not SEBI-registered investment advice.
"""


def _sanitize_json(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if hasattr(obj, "item"):
        try:
            return _sanitize_json(obj.item())
        except Exception:
            return str(obj)
    return str(obj) if not isinstance(obj, str) else obj


# ---------------------------------------------------------------------------
# 12 Real Backend Tool Implementations
# ---------------------------------------------------------------------------

def tool_get_stock_quote(symbol: str, demo_mode: bool = False) -> dict[str, Any]:
    norm = market_data.normalize_indian_symbol(symbol)
    q = market_data.get_stock_quote_and_info(norm, demo_mode=demo_mode)
    return _sanitize_json({
        "symbol": q.get("symbol"),
        "company_name": q.get("company_name"),
        "exchange": q.get("exchange"),
        "sector": q.get("sector"),
        "latest_price": q.get("latest_price"),
        "prev_close": q.get("prev_close"),
        "change": q.get("change"),
        "change_pct": q.get("change_pct"),
        "day_high": q.get("day_high"),
        "day_low": q.get("day_low"),
        "volume": q.get("volume"),
        "week_52_high": q.get("week_52_high"),
        "week_52_low": q.get("week_52_low"),
        "data_timestamp": q.get("data_timestamp"),
        "source": q.get("source"),
        "is_demo": q.get("is_demo"),
        "error": q.get("error"),
    })


def tool_search_stock(query: str) -> dict[str, Any]:
    matches = market_data.search_stocks(query, limit=12)
    return _sanitize_json({"query": query, "matches": matches})


def tool_get_historical_data(symbol: str, timeframe: str = "6 Months", demo_mode: bool = False) -> dict[str, Any]:
    norm = market_data.normalize_indian_symbol(symbol)
    hist = market_data.get_stock_history(norm, timeframe=timeframe, demo_mode=demo_mode)
    df = hist.get("df", pd.DataFrame())
    if hist.get("error") or df.empty:
        return _sanitize_json({
            "symbol": norm,
            "timeframe": timeframe,
            "error": hist.get("error") or "No historical bars found.",
            "source": hist.get("source"),
            "is_demo": demo_mode,
        })
    first_c = float(df["Close"].iloc[0])
    last_c = float(df["Close"].iloc[-1])
    ret_pct = ((last_c - first_c) / first_c) * 100.0 if first_c else 0.0
    recent = []
    for idx, r in df.tail(10).iterrows():
        recent.append({
            "date": pd.Timestamp(idx).strftime("%Y-%m-%d %H:%M" if timeframe in ("1 Day", "1 Week") else "%Y-%m-%d"),
            "open": round(float(r["Open"]), 2),
            "high": round(float(r["High"]), 2),
            "low": round(float(r["Low"]), 2),
            "close": round(float(r["Close"]), 2),
            "volume": int(r["Volume"]) if pd.notna(r.get("Volume")) else 0,
        })
    return _sanitize_json({
        "symbol": norm,
        "timeframe": timeframe,
        "bars_count": len(df),
        "period_start": pd.Timestamp(df.index[0]).strftime("%Y-%m-%d"),
        "period_end": pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d"),
        "period_return_pct": round(ret_pct, 2),
        "period_high": round(float(df["High"].max()), 2),
        "period_low": round(float(df["Low"].min()), 2),
        "recent_bars": recent,
        "data_timestamp": hist.get("data_timestamp"),
        "source": hist.get("source"),
        "is_demo": demo_mode,
    })


def tool_calculate_indicators(symbol: str, timeframe: str = "6 Months", demo_mode: bool = False) -> dict[str, Any]:
    norm = market_data.normalize_indian_symbol(symbol)
    hist = market_data.get_stock_history(norm, timeframe=timeframe, demo_mode=demo_mode)
    df = hist.get("df", pd.DataFrame())
    if hist.get("error") or df.empty:
        return _sanitize_json({"symbol": norm, "error": hist.get("error") or "No price history found."})
    summary = technical_analysis.analyze_technicals(df)
    return _sanitize_json({
        "symbol": norm,
        "timeframe": timeframe,
        "latest_price": summary.latest_price,
        "trend": summary.trend,
        "momentum": summary.momentum,
        "rsi_14": summary.rsi_value,
        "rsi_condition": summary.rsi_condition,
        "macd_signal": summary.macd_signal,
        "ema_alignment": summary.ema_alignment,
        "bollinger_state": summary.bollinger_state,
        "vwap_state": summary.vwap_state,
        "volume_state": summary.volume_state,
        "breakout_status": summary.breakout_status,
        "support_levels": summary.support_levels,
        "resistance_levels": summary.resistance_levels,
        "metrics": summary.metrics,
        "observations": summary.observations,
        "data_timestamp": hist.get("data_timestamp"),
        "source": hist.get("source"),
        "is_demo": demo_mode,
    })


def tool_analyze_stock(symbol: str, timeframe: str = "6 Months", demo_mode: bool = False) -> dict[str, Any]:
    norm = market_data.normalize_indian_symbol(symbol)
    quote = market_data.get_stock_quote_and_info(norm, demo_mode=demo_mode)
    hist = market_data.get_stock_history(norm, timeframe=timeframe, demo_mode=demo_mode)
    df = hist.get("df", pd.DataFrame())
    if hist.get("error") or df.empty:
        return _sanitize_json({"symbol": norm, "error": hist.get("error") or "Unable to fetch price data."})

    tech = technical_analysis.analyze_technicals(df)
    sig = signal_generator.generate_signal(df, norm, quote.get("company_name", norm), timeframe=timeframe)
    setup_label = (
        "BUY SETUP" if sig.signal == "BUY"
        else ("SELL SETUP" if sig.signal == "SELL" else sig.signal)
    )
    return _sanitize_json({
        "symbol": norm,
        "company_name": quote.get("company_name"),
        "sector": quote.get("sector"),
        "latest_price": quote.get("latest_price"),
        "change_pct": quote.get("change_pct"),
        "week_52_high": quote.get("week_52_high"),
        "week_52_low": quote.get("week_52_low"),
        "setup": setup_label,
        "confidence_score": sig.confidence_score,
        "entry_zone": sig.entry_zone,
        "stop_loss": sig.stop_loss,
        "target_1": sig.target_1,
        "target_2": sig.target_2,
        "risk_reward_ratio": sig.risk_reward_ratio,
        "reasons": sig.reasons,
        "score_breakdown": sig.score_breakdown,
        "trend": tech.trend,
        "momentum": tech.momentum,
        "support_levels": tech.support_levels,
        "resistance_levels": tech.resistance_levels,
        "indicators": tech.metrics,
        "data_timestamp": hist.get("data_timestamp"),
        "source": hist.get("source"),
        "is_demo": demo_mode,
    })


def tool_get_fundamental_data(symbol: str, demo_mode: bool = False) -> dict[str, Any]:
    norm = market_data.normalize_indian_symbol(symbol)
    return _sanitize_json(market_data.get_fundamental_data(norm, demo_mode=demo_mode))


def tool_compare_stocks(symbols: list[str], timeframe: str = "6 Months", demo_mode: bool = False) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for raw_sym in symbols[:5]:
        norm = market_data.normalize_indian_symbol(raw_sym)
        q = market_data.get_stock_quote_and_info(norm, demo_mode=demo_mode)
        hist = market_data.get_stock_history(norm, timeframe=timeframe, demo_mode=demo_mode)
        fund = market_data.get_fundamental_data(norm, demo_mode=demo_mode)
        df = hist.get("df", pd.DataFrame())
        tech = technical_analysis.analyze_technicals(df) if not df.empty else None
        sig = signal_generator.generate_signal(df, norm, q.get("company_name", norm), timeframe=timeframe) if not df.empty else None
        val = fund.get("valuation", {}) if isinstance(fund, dict) else {}
        prof = fund.get("profitability", {}) if isinstance(fund, dict) else {}
        bs = fund.get("balance_sheet", {}) if isinstance(fund, dict) else {}
        rows.append({
            "symbol": norm,
            "company_name": q.get("company_name"),
            "sector": q.get("sector"),
            "latest_price": q.get("latest_price"),
            "change_pct": q.get("change_pct"),
            "market_cap": val.get("market_cap") or q.get("market_cap"),
            "pe_ratio": val.get("pe_ratio") or q.get("pe_ratio"),
            "pb_ratio": val.get("pb_ratio"),
            "roe_pct": prof.get("roe_pct"),
            "roce_pct": prof.get("roce_pct"),
            "debt_to_equity": bs.get("debt_to_equity"),
            "trend": tech.trend if tech else "Unavailable",
            "rsi_14": tech.rsi_value if tech else None,
            "adx_14": tech.metrics.get("adx_14") if tech else None,
            "signal": sig.signal if sig else "Unavailable",
            "confidence_score": sig.confidence_score if sig else None,
            "data_timestamp": q.get("data_timestamp"),
            "source": q.get("source"),
        })
    return _sanitize_json({"timeframe": timeframe, "comparison": rows, "is_demo": demo_mode})


def tool_get_market_indices(demo_mode: bool = False) -> dict[str, Any]:
    mkt_status = market_data.get_market_status()
    idx_res = market_data.get_indices_overview(demo_mode=demo_mode)
    movers = market_data.get_market_movers(demo_mode=demo_mode)

    indices_clean: dict[str, Any] = {}
    for name, item in idx_res.get("indices", {}).items():
        indices_clean[name] = {
            "symbol": item.get("symbol"),
            "exchange": item.get("exchange"),
            "price": item.get("price"),
            "change": item.get("change"),
            "change_pct": item.get("change_pct"),
            "high": item.get("high"),
            "low": item.get("low"),
            "data_timestamp": item.get("data_timestamp"),
        }

    top_gainers = movers["top_gainers"].head(5).to_dict(orient="records") if not movers.get("error") else []
    top_losers = movers["top_losers"].head(5).to_dict(orient="records") if not movers.get("error") else []

    return _sanitize_json({
        "market_status": mkt_status,
        "indices": indices_clean,
        "breadth": {
            "advances": movers.get("advances", 0),
            "declines": movers.get("declines", 0),
            "market_trend": movers.get("market_trend", "Unavailable"),
            "avg_change_pct": movers.get("avg_change_pct"),
        },
        "top_gainers": top_gainers,
        "top_losers": top_losers,
        "source": movers.get("source", "Yahoo Finance (yfinance)"),
        "fetched_at": idx_res.get("fetched_at"),
        "is_demo": demo_mode,
    })


def tool_get_market_news(
    topic: str = "Indian stock market NIFTY SENSEX",
    category: str = "Market",
    news_api_key_override: str | None = None,
) -> dict[str, Any]:
    res = news_analyzer.fetch_financial_news(
        company_or_topic=topic,
        category=category,
        news_api_key_override=news_api_key_override,
    )
    articles = [
        {
            "title": a.get("title"),
            "source": a.get("source"),
            "published_at": a.get("published_at"),
            "sentiment": a.get("sentiment"),
            "possible_impact": a.get("possible_impact"),
            "url": a.get("url"),
        }
        for a in res.get("articles", [])[:10]
    ]
    return _sanitize_json({
        "topic": topic,
        "provider": res.get("provider"),
        "fetched_at": res.get("fetched_at"),
        "counts": res.get("counts"),
        "articles": articles,
        "error": res.get("error"),
    })


def tool_screen_stocks(
    filters: list[str] | None = None,
    sector: str = "All",
    match_all: bool = True,
    vol_threshold: float = 1.5,
    demo_mode: bool = False,
) -> dict[str, Any]:
    scr = stock_screener.fetch_screener_universe(demo_mode=demo_mode)
    df = scr.get("df", pd.DataFrame())
    if scr.get("error") or df.empty:
        return _sanitize_json({"error": scr.get("error") or "Screener data unavailable.", "matches": []})

    chosen = filters or ["Price above EMA 50", "Positive price momentum"]
    matched = stock_screener.filter_screener_df(
        df,
        selected_filters=chosen,
        match_all=match_all,
        sector=sector,
        vol_threshold=vol_threshold,
    )
    records = matched.head(12).to_dict(orient="records")
    return _sanitize_json({
        "filters_applied": chosen,
        "sector": sector,
        "match_all": match_all,
        "scanned_count": len(df),
        "matched_count": len(matched),
        "matches": records,
        "data_timestamp": scr.get("data_timestamp"),
        "source": scr.get("source"),
        "is_demo": demo_mode,
    })


def tool_calculate_position_size(
    capital: float,
    risk_pct: float,
    entry_price: float,
    stop_loss_price: float,
    target_price: float | None = None,
    side: str = "LONG",
    lot_size: int = 1,
    trade_segment: str = "Equity Delivery (CNC)",
) -> dict[str, Any]:
    res = risk_manager.calculate_position_risk(
        capital=float(capital),
        risk_pct=float(risk_pct),
        entry_price=float(entry_price),
        stop_loss_price=float(stop_loss_price),
        target_price=float(target_price) if target_price else None,
        side=side.upper(),
        lot_size=max(1, int(lot_size)),
        trade_segment=trade_segment,
    )
    return _sanitize_json({
        "is_valid": res.is_valid,
        "error_message": res.error_message,
        "recommended_quantity": res.recommended_quantity,
        "recommended_lots": res.recommended_lots,
        "position_value": res.position_value,
        "capital_utilization_pct": res.capital_utilization_pct,
        "max_risk_amount": res.max_risk_amount,
        "actual_risk_amount": res.actual_risk_amount,
        "risk_per_share": res.risk_per_share,
        "risk_reward_ratio": res.risk_reward_ratio,
        "estimated_charges": res.estimated_charges,
        "potential_profit_gross": res.potential_profit_gross,
        "potential_profit_net": res.potential_profit_net,
        "daily_loss_limit_amount": res.daily_loss_limit_amount,
        "warnings": res.warnings,
    })


def tool_calculate_risk_reward(
    entry_price: float,
    stop_loss_price: float,
    target_price: float,
    side: str = "LONG",
) -> dict[str, Any]:
    side_u = side.upper()
    if side_u == "LONG":
        risk = entry_price - stop_loss_price
        reward = target_price - entry_price
    else:
        risk = stop_loss_price - entry_price
        reward = entry_price - target_price

    if risk <= 0:
        return {"is_valid": False, "error": f"Invalid stop-loss for {side_u}: risk per share must be positive."}
    if reward <= 0:
        return {"is_valid": False, "error": f"Invalid target for {side_u}: reward per share must be positive."}

    rr = round(reward / risk, 2)
    breakeven_win_rate = round((1.0 / (1.0 + rr)) * 100.0, 1)
    return {
        "is_valid": True,
        "side": side_u,
        "entry_price": round(entry_price, 2),
        "stop_loss_price": round(stop_loss_price, 2),
        "target_price": round(target_price, 2),
        "risk_per_share": round(risk, 2),
        "reward_per_share": round(reward, 2),
        "risk_reward_ratio": f"1 : {rr}",
        "rr_numeric": rr,
        "breakeven_win_rate_pct": breakeven_win_rate,
    }


# ---------------------------------------------------------------------------
# Tool Schemas (OpenAI & Gemini Compatible)
# ---------------------------------------------------------------------------

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "get_stock_quote",
        "description": "Get latest available price, change, % change, day high/low, 52W range, and volume for an Indian stock or index.",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Ticker or company symbol e.g. RELIANCE.NS, TCS.NS, ^NSEI"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "search_stock",
        "description": "Search NSE/BSE equities and Indian indices by company name, ticker, or sector.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keyword e.g. Tata, HDFC, Banking, NIFTY"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_historical_data",
        "description": "Fetch historical OHLCV summary, period return %, high/low, and recent bars for a stock/index.",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Ticker symbol e.g. RELIANCE.NS"},
                "timeframe": {
                    "type": "string",
                    "description": "One of: 1 Day, 1 Week, 1 Month, 3 Months, 6 Months, 1 Year, 5 Years",
                },
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "analyze_stock",
        "description": "Perform full technical & trading setup analysis (BUY SETUP, SELL SETUP, HOLD, WAIT, entry, stop loss, targets, R:R, confidence, reasons) for a stock.",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Ticker symbol e.g. INFY.NS"},
                "timeframe": {"type": "string", "description": "Timeframe e.g. 3 Months, 6 Months, 1 Year"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "calculate_indicators",
        "description": "Compute technical indicators: RSI(14), MACD, EMA 20/50/200, SMA 20/50, Bollinger Bands, VWAP, ATR(14), ADX(14), OBV, Fibonacci, and Support/Resistance levels.",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Ticker symbol e.g. HDFCBANK.NS"},
                "timeframe": {"type": "string", "description": "Timeframe e.g. 6 Months, 1 Year"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "get_fundamental_data",
        "description": "Fetch fundamental valuation and financial metrics: Market Cap, P/E, P/B, EPS, ROE, ROCE, Debt-to-Equity, Cash Flows, and margins.",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Stock ticker symbol e.g. TCS.NS"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "compare_stocks",
        "description": "Compare 2 to 5 Indian stocks side-by-side across price, change %, P/E, P/B, ROE, Market Cap, RSI, ADX, trend, and trading setup.",
        "parameters": {
            "type": "object",
            "properties": {
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of ticker symbols e.g. ['TCS.NS', 'INFY.NS']",
                },
                "timeframe": {"type": "string", "description": "Timeframe e.g. 6 Months"},
            },
            "required": ["symbols"],
        },
    },
    {
        "name": "get_market_indices",
        "description": "Get NIFTY 50, BANK NIFTY, SENSEX, INDIA VIX, market session status, advance/decline breadth, and top gainers/losers.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "get_market_news",
        "description": "Fetch latest financial news headlines and sentiment for Indian markets or a specific company.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Company or topic e.g. Reliance Industries or Indian stock market NIFTY"},
                "category": {"type": "string", "description": "Market or Company"},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "screen_stocks",
        "description": "Screen NSE stocks using technical filters. Allowed filter strings: 'RSI below 30 (Oversold)', 'RSI above 70 (Overbought)', 'Price above EMA 50', 'Price below EMA 50', 'Bullish MACD crossover', 'Bearish MACD crossover', 'High trading volume', 'Positive price momentum'.",
        "parameters": {
            "type": "object",
            "properties": {
                "filters": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Technical filter names to apply",
                },
                "sector": {"type": "string", "description": "Sector name or 'All'"},
                "match_all": {"type": "boolean", "description": "True = ALL filters must match; False = ANY filter"},
            },
        },
    },
    {
        "name": "calculate_position_size",
        "description": "Calculate optimal position size, lots, max risk amount, capital utilization %, and Indian statutory brokerage/STT charges.",
        "parameters": {
            "type": "object",
            "properties": {
                "capital": {"type": "number", "description": "Total trading capital in INR"},
                "risk_pct": {"type": "number", "description": "Risk percentage per trade e.g. 1.0"},
                "entry_price": {"type": "number", "description": "Planned entry price in INR"},
                "stop_loss_price": {"type": "number", "description": "Stop-loss price in INR"},
                "target_price": {"type": "number", "description": "Optional target price in INR"},
                "side": {"type": "string", "description": "LONG or SHORT"},
                "trade_segment": {"type": "string", "description": "Equity Delivery (CNC) or Equity Intraday (MIS)"},
            },
            "required": ["capital", "risk_pct", "entry_price", "stop_loss_price"],
        },
    },
    {
        "name": "calculate_risk_reward",
        "description": "Calculate risk per share, reward per share, Risk-to-Reward ratio, and breakeven win rate.",
        "parameters": {
            "type": "object",
            "properties": {
                "entry_price": {"type": "number"},
                "stop_loss_price": {"type": "number"},
                "target_price": {"type": "number"},
                "side": {"type": "string", "description": "LONG or SHORT"},
            },
            "required": ["entry_price", "stop_loss_price", "target_price"],
        },
    },
]


def _execute_tool(
    name: str,
    args: dict[str, Any],
    demo_mode: bool = False,
    news_key_override: str | None = None,
) -> dict[str, Any]:
    try:
        if name == "get_stock_quote":
            return tool_get_stock_quote(args.get("symbol", ""), demo_mode=demo_mode)
        if name == "search_stock":
            return tool_search_stock(args.get("query", ""))
        if name == "get_historical_data":
            return tool_get_historical_data(args.get("symbol", ""), args.get("timeframe", "6 Months"), demo_mode=demo_mode)
        if name == "analyze_stock":
            return tool_analyze_stock(args.get("symbol", ""), args.get("timeframe", "6 Months"), demo_mode=demo_mode)
        if name == "calculate_indicators":
            return tool_calculate_indicators(args.get("symbol", ""), args.get("timeframe", "6 Months"), demo_mode=demo_mode)
        if name == "get_fundamental_data":
            return tool_get_fundamental_data(args.get("symbol", ""), demo_mode=demo_mode)
        if name == "compare_stocks":
            return tool_compare_stocks(args.get("symbols", []), args.get("timeframe", "6 Months"), demo_mode=demo_mode)
        if name == "get_market_indices":
            return tool_get_market_indices(demo_mode=demo_mode)
        if name == "get_market_news":
            return tool_get_market_news(
                args.get("topic", "Indian stock market NIFTY SENSEX"),
                args.get("category", "Market"),
                news_api_key_override=news_key_override,
            )
        if name == "screen_stocks":
            return tool_screen_stocks(
                filters=args.get("filters"),
                sector=args.get("sector", "All"),
                match_all=bool(args.get("match_all", True)),
                demo_mode=demo_mode,
            )
        if name == "calculate_position_size":
            return tool_calculate_position_size(
                capital=float(args["capital"]),
                risk_pct=float(args["risk_pct"]),
                entry_price=float(args["entry_price"]),
                stop_loss_price=float(args["stop_loss_price"]),
                target_price=float(args["target_price"]) if args.get("target_price") else None,
                side=str(args.get("side", "LONG")),
                trade_segment=str(args.get("trade_segment", "Equity Delivery (CNC)")),
            )
        if name == "calculate_risk_reward":
            return tool_calculate_risk_reward(
                entry_price=float(args["entry_price"]),
                stop_loss_price=float(args["stop_loss_price"]),
                target_price=float(args["target_price"]),
                side=str(args.get("side", "LONG")),
            )
        return {"error": f"Unknown tool: {name}"}
    except Exception as exc:
        return {"error": f"Tool `{name}` execution error: {exc}"}


# ---------------------------------------------------------------------------
# OpenAI Tool-Calling Runner
# ---------------------------------------------------------------------------

def _openai_tools_payload() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in TOOL_SPECS
    ]


def _run_openai_copilot(
    user_query: str,
    chat_history: list[dict[str, Any]],
    api_key: str,
    model: str,
    demo_mode: bool = False,
    news_key_override: str | None = None,
) -> dict[str, Any]:
    if not OPENAI_SDK_AVAILABLE or OpenAI is None:
        return {"ok": False, "error_code": "sdk_missing", "error": "openai Python package is not installed."}

    client = OpenAI(api_key=api_key)
    messages: list[dict[str, Any]] = [{"role": "system", "content": COPILOT_SYSTEM_PROMPT}]
    for m in chat_history[-12:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            messages.append({"role": m["role"], "content": str(m["content"])})
    messages.append({"role": "user", "content": user_query})

    tools = _openai_tools_payload()
    tool_trace: list[dict[str, Any]] = []
    sources: list[str] = []

    try:
        for _ in range(6):
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0.25,
                max_tokens=1400,
            )
            msg = resp.choices[0].message
            t_calls = getattr(msg, "tool_calls", None) or []
            if not t_calls:
                content = (msg.content or "").strip()
                if not content:
                    return {"ok": False, "error_code": "empty_response", "error": "OpenAI returned an empty reply."}
                return {
                    "ok": True,
                    "reply": content,
                    "provider": "openai",
                    "model": model,
                    "tool_calls": tool_trace,
                    "sources": sorted(set(sources)),
                }

            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in t_calls
                ],
            })

            for tc in t_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                except Exception:
                    fn_args = {}
                result = _execute_tool(fn_name, fn_args, demo_mode=demo_mode, news_key_override=news_key_override)
                if isinstance(result, dict) and result.get("source"):
                    sources.append(str(result["source"]))
                tool_trace.append({"tool": fn_name, "args": fn_args, "ok": "error" not in result or not result["error"]})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                })

        return {"ok": False, "error_code": "max_iterations", "error": "Tool-calling exceeded maximum turns."}
    except Exception as exc:
        err_str = str(exc)
        low = err_str.lower()
        code = "quota_exceeded" if ("429" in err_str or "quota" in low or "rate" in low) else (
            "invalid_api_key" if ("401" in err_str or "invalid_api_key" in low or "incorrect api key" in low) else "api_error"
        )
        return {"ok": False, "error_code": code, "error": f"OpenAI error: {err_str}"}


# ---------------------------------------------------------------------------
# Gemini REST Tool-Calling Runner
# ---------------------------------------------------------------------------

def _gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    t = schema.get("type", "object").upper()
    out["type"] = t
    if "description" in schema:
        out["description"] = schema["description"]
    if "properties" in schema:
        out["properties"] = {k: _gemini_schema(v) for k, v in schema["properties"].items()}
    if "items" in schema:
        out["items"] = _gemini_schema(schema["items"])
    if "required" in schema:
        out["required"] = schema["required"]
    return out


def _gemini_tools_payload() -> list[dict[str, Any]]:
    decls = []
    for t in TOOL_SPECS:
        params = t.get("parameters", {"type": "object", "properties": {}})
        decl: dict[str, Any] = {
            "name": t["name"],
            "description": t["description"],
        }
        if params.get("properties"):
            decl["parameters"] = _gemini_schema(params)
        decls.append(decl)
    return [{"functionDeclarations": decls}]


def _run_gemini_copilot(
    user_query: str,
    chat_history: list[dict[str, Any]],
    api_key: str,
    model: str,
    demo_mode: bool = False,
    news_key_override: str | None = None,
) -> dict[str, Any]:
    candidate_models = []
    for m in [model, "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-flash-latest"]:
        if m and m not in candidate_models:
            candidate_models.append(m)

    last_err: dict[str, Any] = {"ok": False, "error_code": "api_error", "error": "Gemini request failed."}

    for active_model in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{active_model}:generateContent"
        contents: list[dict[str, Any]] = []
        for m in chat_history[-12:]:
            role = m.get("role")
            txt = (m.get("content") or "").strip()
            if not txt or role not in ("user", "assistant"):
                continue
            contents.append({
                "role": "model" if role == "assistant" else "user",
                "parts": [{"text": txt}],
            })
        contents.append({"role": "user", "parts": [{"text": user_query}]})

        tools = _gemini_tools_payload()
        tool_trace: list[dict[str, Any]] = []
        sources: list[str] = []
        retry_next_model = False

        try:
            for _ in range(6):
                payload = {
                    "systemInstruction": {"parts": [{"text": COPILOT_SYSTEM_PROMPT}]},
                    "contents": contents,
                    "tools": tools,
                    "generationConfig": {"temperature": 0.25, "maxOutputTokens": 1600},
                }
                resp = requests.post(url, params={"key": api_key}, json=payload, timeout=35)
                if resp.status_code != 200:
                    try:
                        err_json = resp.json()
                        msg = err_json.get("error", {}).get("message", resp.text[:300])
                    except Exception:
                        msg = resp.text[:300]
                    code = "quota_exceeded" if resp.status_code == 429 else (
                        "invalid_api_key" if resp.status_code in (400, 401, 403) and "key" in msg.lower() else "api_error"
                    )
                    last_err = {"ok": False, "error_code": code, "error": f"Gemini HTTP {resp.status_code}: {msg}"}
                    if resp.status_code in (404, 503):
                        retry_next_model = True
                        break
                    return last_err

                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    return {"ok": False, "error_code": "empty_response", "error": "Gemini returned no candidates."}

                model_content = candidates[0].get("content") or {}
                parts = model_content.get("parts") or []
                fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]

                if not fn_calls:
                    text_parts = [p.get("text", "") for p in parts if "text" in p]
                    final_text = "\n".join(t for t in text_parts if t).strip()
                    if not final_text:
                        return {"ok": False, "error_code": "empty_response", "error": "Gemini returned empty text."}
                    return {
                        "ok": True,
                        "reply": final_text,
                        "provider": "gemini",
                        "model": active_model,
                        "tool_calls": tool_trace,
                        "sources": sorted(set(sources)),
                    }

                # Append model turn including functionCall parts, then execute and send functionResponse
                contents.append({"role": "model", "parts": parts})
                response_parts: list[dict[str, Any]] = []
                for fc in fn_calls:
                    fn_name = fc.get("name", "")
                    fn_args = fc.get("args") or {}
                    result = _execute_tool(fn_name, fn_args, demo_mode=demo_mode, news_key_override=news_key_override)
                    if isinstance(result, dict) and result.get("source"):
                        sources.append(str(result["source"]))
                    tool_trace.append({"tool": fn_name, "args": fn_args, "ok": "error" not in result or not result["error"]})
                    response_parts.append({
                        "functionResponse": {
                            "name": fn_name,
                            "response": {"result": result},
                        }
                    })
                contents.append({"role": "user", "parts": response_parts})

            if not retry_next_model:
                return {"ok": False, "error_code": "max_iterations", "error": "Gemini tool-calling exceeded maximum turns."}
        except Exception as exc:
            return {"ok": False, "error_code": "network_error", "error": f"Gemini request error: {exc}"}

    return last_err


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def get_copilot_status(
    gemini_key_override: str | None = None,
    openai_key_override: str | None = None,
) -> dict[str, Any]:
    g_key = (gemini_key_override or get_gemini_api_key()).strip()
    o_key = (openai_key_override or get_openai_api_key()).strip()
    g_ok = not is_placeholder_key(g_key)
    o_ok = not is_placeholder_key(o_key)
    pref = get_preferred_ai_provider()

    active_provider = None
    active_model = None
    if pref == "gemini" and g_ok:
        active_provider, active_model = "gemini", get_gemini_model()
    elif pref == "openai" and o_ok:
        active_provider, active_model = "openai", get_openai_model()
    elif g_ok:
        active_provider, active_model = "gemini", get_gemini_model()
    elif o_ok:
        active_provider, active_model = "openai", get_openai_model()

    return {
        "connected": bool(active_provider),
        "active_provider": active_provider,
        "active_model": active_model,
        "preferred_provider": pref,
        "gemini_configured": g_ok,
        "openai_configured": o_ok,
        "gemini_model": get_gemini_model(),
        "openai_model": get_openai_model(),
    }


def run_copilot_chat(
    user_query: str,
    chat_history: list[dict[str, Any]],
    demo_mode: bool = False,
    gemini_key_override: str | None = None,
    openai_key_override: str | None = None,
    news_key_override: str | None = None,
) -> dict[str, Any]:
    """
    Execute TradeMind AI Copilot using real Gemini or OpenAI tool-calling APIs.
    Never returns canned/fake AI responses when keys are missing or quota fails.
    """
    g_key = (gemini_key_override or get_gemini_api_key()).strip()
    o_key = (openai_key_override or get_openai_api_key()).strip()
    g_ok = not is_placeholder_key(g_key)
    o_ok = not is_placeholder_key(o_key)
    pref = get_preferred_ai_provider()

    order: list[str] = []
    if pref == "openai":
        if o_ok:
            order.append("openai")
        if g_ok:
            order.append("gemini")
    else:
        if g_ok:
            order.append("gemini")
        if o_ok:
            order.append("openai")

    if not order:
        return {
            "ok": False,
            "error_code": "missing_api_key",
            "provider": None,
            "model": None,
            "tool_calls": [],
            "sources": [],
            "reply": (
                "### AI API Key Not Configured\n\n"
                "**TradeMind AI Copilot** requires a live **Google Gemini** (`GEMINI_API_KEY`) or **OpenAI** (`OPENAI_API_KEY`) key "
                "to reason with real market tools (no fake or static AI replies are used).\n\n"
                "**How to enable in 30 seconds:**\n"
                "1. Open **Settings** in the top bar (or edit your `.env` file in the project root).\n"
                "2. Add `GEMINI_API_KEY=...` (recommended) or `OPENAI_API_KEY=...`.\n"
                "3. Ask your question again in English, Hindi, or Hinglish."
            ),
        }

    errors: list[str] = []
    last_code = "api_error"
    for prov in order:
        if prov == "gemini":
            res = _run_gemini_copilot(
                user_query=user_query,
                chat_history=chat_history,
                api_key=g_key,
                model=get_gemini_model(),
                demo_mode=demo_mode,
                news_key_override=news_key_override,
            )
        else:
            res = _run_openai_copilot(
                user_query=user_query,
                chat_history=chat_history,
                api_key=o_key,
                model=get_openai_model(),
                demo_mode=demo_mode,
                news_key_override=news_key_override,
            )

        if res.get("ok"):
            return res
        last_code = str(res.get("error_code", "api_error"))
        errors.append(str(res.get("error", "Unknown provider error")))

    return {
        "ok": False,
        "error_code": last_code,
        "provider": order[0],
        "model": get_gemini_model() if order[0] == "gemini" else get_openai_model(),
        "tool_calls": [],
        "sources": [],
        "reply": (
            f"### AI Provider Request Failed ({last_code})\n\n"
            + "\n".join(f"- {e}" for e in errors)
            + "\n\nPlease verify your API key and quota in `.env` or **Settings**."
        ),
    }
