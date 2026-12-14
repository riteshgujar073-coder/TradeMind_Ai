"""
Central configuration, constants, stock universe, and theme palette for TradeMind AI.
Never hardcodes API secrets; reads credentials strictly from environment variables.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)

APP_NAME = "TradeMind AI"
APP_TAGLINE = "Institutional Indian Stock Market Intelligence & Research Platform"
APP_VERSION = "2.0.0"

# Timezone & Market Hours
IST_TIMEZONE = "Asia/Kolkata"
NSE_OPEN_HOUR, NSE_OPEN_MINUTE = 9, 15
NSE_CLOSE_HOUR, NSE_CLOSE_MINUTE = 15, 30
PRE_OPEN_START_HOUR, PRE_OPEN_START_MINUTE = 9, 0

# Security & Session Configuration
AUTH_COOKIE_NAME = "trademind_session"
SESSION_TTL_HOURS = int(os.getenv("SESSION_TTL_HOURS", "24"))
REMEMBER_ME_DAYS = int(os.getenv("REMEMBER_ME_DAYS", "30"))
PASSWORD_RESET_TTL_MINUTES = int(os.getenv("PASSWORD_RESET_TTL_MINUTES", "30"))
LOGIN_RATE_LIMIT_MAX_ATTEMPTS = int(os.getenv("LOGIN_RATE_LIMIT_MAX_ATTEMPTS", "5"))
LOGIN_RATE_LIMIT_WINDOW_MINUTES = int(os.getenv("LOGIN_RATE_LIMIT_WINDOW_MINUTES", "15"))

def get_secret_key() -> str:
    """Return server signing secret from env or stable local dev key (never hardcoded production secret)."""
    env_secret = os.getenv("TRADEMIND_SECRET_KEY", "").strip()
    if env_secret and not is_placeholder_key(env_secret):
        return env_secret
    # Derive an ephemeral/local dev fallback stored in data/.secret_key so sessions survive restarts locally
    DATA_DIR_LOCAL = BASE_DIR / "data"
    DATA_DIR_LOCAL.mkdir(parents=True, exist_ok=True)
    key_file = DATA_DIR_LOCAL / ".local_dev_secret"
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    import secrets
    generated = secrets.token_hex(32)
    key_file.write_text(generated, encoding="utf-8")
    return generated

def get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ALLOW_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000")
    return [o.strip() for o in raw.split(",") if o.strip()]

# Subscription Plans & Entitlements (prepared for billing integration; no fake revenue)
SUBSCRIPTION_PLANS: dict[str, dict[str, object]] = {
    "free": {
        "name": "Free Research",
        "price_inr_monthly": 0,
        "ai_daily_limit": 25,
        "max_watchlists": 2,
        "max_alerts": 5,
        "max_saved_screeners": 3,
        "research_mode": True,
        "backtesting_runs_daily": 15,
        "description": "Core Indian equity terminal, technicals, paper trading & limited daily AI Copilot requests.",
    },
    "pro": {
        "name": "Pro Analyst",
        "price_inr_monthly": 999,
        "ai_daily_limit": 250,
        "max_watchlists": 10,
        "max_alerts": 30,
        "max_saved_screeners": 20,
        "research_mode": True,
        "backtesting_runs_daily": 100,
        "description": "Full multi-agent AI Copilot, Research Mode reports, advanced screening & portfolio analytics.",
    },
    "premium": {
        "name": "Institutional Desk",
        "price_inr_monthly": 2999,
        "ai_daily_limit": 2000,
        "max_watchlists": 50,
        "max_alerts": 200,
        "max_saved_screeners": 100,
        "research_mode": True,
        "backtesting_runs_daily": 1000,
        "description": "High-volume multi-agent research, priority broker feed integrations & full audit history.",
    },
}

# Database
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH = Path(os.getenv("TRADEMIND_DB_PATH", str(DATA_DIR / "trademind.db")))
if not DATABASE_PATH.is_absolute():
    DATABASE_PATH = BASE_DIR / DATABASE_PATH
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

# Cache TTLs (seconds)
QUOTE_CACHE_TTL = 120       # 2 minutes for latest quotes
HISTORY_CACHE_TTL = 300     # 5 minutes for historical OHLCV
INFO_CACHE_TTL = 1800       # 30 minutes for company fundamentals/info
MOVERS_CACHE_TTL = 300      # 5 minutes for market breadth & movers
NEWS_CACHE_TTL = 600        # 10 minutes for financial news

# Theme Palette (Dark Navy & Charcoal)
THEME = {
    "bg_primary": "#0A0F1E",
    "bg_secondary": "#111827",
    "bg_card": "#151F32",
    "bg_card_hover": "#1B2840",
    "border": "#24324D",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "green": "#10B981",
    "green_soft": "rgba(16, 185, 129, 0.15)",
    "red": "#EF4444",
    "red_soft": "rgba(239, 68, 68, 0.15)",
    "amber": "#F59E0B",
    "amber_soft": "rgba(245, 158, 11, 0.15)",
    "blue": "#3B82F6",
    "blue_soft": "rgba(59, 130, 246, 0.15)",
    "purple": "#8B5CF6",
    "cyan": "#06B6D4",
}

# Major Indian Market Indices
INDIAN_INDICES = {
    "NIFTY 50": {"symbol": "^NSEI", "exchange": "NSE", "description": "Benchmark index of top 50 NSE companies"},
    "SENSEX": {"symbol": "^BSESN", "exchange": "BSE", "description": "Benchmark index of 30 prominent BSE companies"},
    "BANK NIFTY": {"symbol": "^NSEBANK", "exchange": "NSE", "description": "Index of major liquid Indian banking stocks"},
    "NIFTY NEXT 50": {"symbol": "^NSMIDCP", "exchange": "NSE", "description": "NIFTY Junior / Next 50 large-cap index"},
    "NIFTY MIDCAP": {"symbol": "^NSEMDCP50", "exchange": "NSE", "description": "NSE Midcap 50 benchmark index"},
    "INDIA VIX": {"symbol": "^INDIAVIX", "exchange": "NSE", "description": "Volatility index reflecting expected market volatility"},
}

# Global & Macro Benchmarks (Yahoo Finance delayed/EOD)
GLOBAL_INDICES = {
    "S&P 500": {"symbol": "^GSPC", "region": "US"},
    "NASDAQ": {"symbol": "^IXIC", "region": "US"},
    "DOW JONES": {"symbol": "^DJI", "region": "US"},
    "FTSE 100": {"symbol": "^FTSE", "region": "UK"},
    "NIKKEI 225": {"symbol": "^N225", "region": "JP"},
}

CURRENCY_COMMODITY_BENCHMARKS = {
    "USD / INR": {"symbol": "INR=X", "unit": "₹"},
    "Gold (COMEX)": {"symbol": "GC=F", "unit": "$"},
    "Brent Crude": {"symbol": "BZ=F", "unit": "$"},
}

# Curated Indian Equity Universe (NIFTY 50 & prominent NSE stocks)
# Format: Ticker -> (Company Name, Sector)
INDIAN_STOCKS_UNIVERSE: dict[str, tuple[str, str]] = {
    "RELIANCE.NS": ("Reliance Industries Ltd", "Energy & Conglomerate"),
    "TCS.NS": ("Tata Consultancy Services Ltd", "Information Technology"),
    "HDFCBANK.NS": ("HDFC Bank Ltd", "Banking & Finance"),
    "ICICIBANK.NS": ("ICICI Bank Ltd", "Banking & Finance"),
    "INFY.NS": ("Infosys Ltd", "Information Technology"),
    "BHARTIARTL.NS": ("Bharti Airtel Ltd", "Telecommunications"),
    "SBIN.NS": ("State Bank of India", "Banking & Finance"),
    "ITC.NS": ("ITC Ltd", "FMCG"),
    "LT.NS": ("Larsen & Toubro Ltd", "Infrastructure & Engineering"),
    "HINDUNILVR.NS": ("Hindustan Unilever Ltd", "FMCG"),
    "KOTAKBANK.NS": ("Kotak Mahindra Bank Ltd", "Banking & Finance"),
    "AXISBANK.NS": ("Axis Bank Ltd", "Banking & Finance"),
    "BAJFINANCE.NS": ("Bajaj Finance Ltd", "Financial Services"),
    "MARUTI.NS": ("Maruti Suzuki India Ltd", "Automobile"),
    "SUNPHARMA.NS": ("Sun Pharmaceutical Industries Ltd", "Pharmaceuticals"),
    "TITAN.NS": ("Titan Company Ltd", "Consumer Durables"),
    "HCLTECH.NS": ("HCL Technologies Ltd", "Information Technology"),
    "WIPRO.NS": ("Wipro Ltd", "Information Technology"),
    "ASIANPAINT.NS": ("Asian Paints Ltd", "Consumer Goods"),
    "ULTRACEMCO.NS": ("UltraTech Cement Ltd", "Cement & Materials"),
    "NTPC.NS": ("NTPC Ltd", "Power & Utilities"),
    "POWERGRID.NS": ("Power Grid Corporation of India Ltd", "Power & Utilities"),
    "M&M.NS": ("Mahindra & Mahindra Ltd", "Automobile"),
    "TATASTEEL.NS": ("Tata Steel Ltd", "Metals & Mining"),
    "JSWSTEEL.NS": ("JSW Steel Ltd", "Metals & Mining"),
    "ADANIENT.NS": ("Adani Enterprises Ltd", "Conglomerate"),
    "ADANIPORTS.NS": ("Adani Ports and Special Economic Zone Ltd", "Infrastructure"),
    "ONGC.NS": ("Oil and Natural Gas Corporation Ltd", "Energy"),
    "COALINDIA.NS": ("Coal India Ltd", "Metals & Mining"),
    "BAJAJFINSV.NS": ("Bajaj Finserv Ltd", "Financial Services"),
    "TECHM.NS": ("Tech Mahindra Ltd", "Information Technology"),
    "NESTLEIND.NS": ("Nestle India Ltd", "FMCG"),
    "DRREDDY.NS": ("Dr. Reddy's Laboratories Ltd", "Pharmaceuticals"),
    "CIPLA.NS": ("Cipla Ltd", "Pharmaceuticals"),
    "EICHERMOT.NS": ("Eicher Motors Ltd", "Automobile"),
    "HEROMOTOCO.NS": ("Hero MotoCorp Ltd", "Automobile"),
    "HINDALCO.NS": ("Hindalco Industries Ltd", "Metals & Mining"),
    "GRASIM.NS": ("Grasim Industries Ltd", "Materials"),
    "INDUSINDBK.NS": ("IndusInd Bank Ltd", "Banking & Finance"),
    "APOLLOHOSP.NS": ("Apollo Hospitals Enterprise Ltd", "Healthcare"),
    "TRENT.NS": ("Trent Ltd", "Retail"),
    "BEL.NS": ("Bharat Electronics Ltd", "Aerospace & Defence"),
    "HAL.NS": ("Hindustan Aeronautics Ltd", "Aerospace & Defence"),
    "ETERNAL.NS": ("Eternal Ltd (Zomato)", "Consumer Tech"),
    "BAJAJ-AUTO.NS": ("Bajaj Auto Ltd", "Automobile"),
}

# Timeframe mappings for yfinance (supports 5m, 15m, 30m, 1h, 4h/1d, Daily, Weekly, Monthly)
TIMEFRAME_CONFIG = {
    "5 Minutes": {"period": "5d", "interval": "5m", "slice_latest_day": True, "label": "5m Intraday"},
    "15 Minutes": {"period": "1mo", "interval": "15m", "slice_days": 7, "label": "15m Intraday"},
    "30 Minutes": {"period": "1mo", "interval": "30m", "slice_days": 14, "label": "30m Intraday"},
    "1 Hour": {"period": "3mo", "interval": "60m", "label": "1H Intraday"},
    "4 Hours": {"period": "6mo", "interval": "60m", "resample": "4h", "label": "4H Swing"},
    "1 Day": {"period": "5d", "interval": "5m", "slice_latest_day": True, "label": "1D (5m bars)"},
    "1 Week": {"period": "1mo", "interval": "15m", "slice_days": 7, "label": "1W (15m bars)"},
    "1 Month": {"period": "1mo", "interval": "1d", "label": "1M (Daily)"},
    "3 Months": {"period": "3mo", "interval": "1d", "label": "3M (Daily)"},
    "6 Months": {"period": "6mo", "interval": "1d", "label": "6M (Daily)"},
    "1 Year": {"period": "1y", "interval": "1d", "label": "1Y (Daily)"},
    "5 Years": {"period": "5y", "interval": "1wk", "label": "5Y (Weekly)"},
    "Monthly": {"period": "10y", "interval": "1mo", "label": "Monthly"},
}

# Common NSE F&O / Index Lot Sizes (indicative reference; exchanges revise periodically)
INDICATIVE_LOT_SIZES = {
    "Equity Cash (Delivery / Intraday)": 1,
    "NIFTY 50 Futures/Options (Indicative Lot)": 75,
    "BANK NIFTY Futures/Options (Indicative Lot)": 30,
    "FINNIFTY Futures/Options (Indicative Lot)": 65,
    "Custom Lot Size": 1,
}

# Approximate Indian Equity Transaction Charge Schedule (NSE Cash)
INDIAN_CHARGES_SCHEDULE = {
    "Equity Delivery (CNC)": {
        "brokerage_pct": 0.0,       # Zero on many discount brokers
        "stt_pct": 0.001,           # 0.1% on both buy & sell
        "exchange_txn_pct": 0.0000297,
        "sebi_pct": 0.000001,
        "stamp_duty_buy_pct": 0.00015,
        "gst_on_brokerage_txn": 0.18,
    },
    "Equity Intraday (MIS)": {
        "brokerage_pct": 0.0003,    # 0.03% or Rs 20 capped per order
        "brokerage_cap": 20.0,
        "stt_pct": 0.00025,         # 0.025% on sell side
        "exchange_txn_pct": 0.0000297,
        "sebi_pct": 0.000001,
        "stamp_duty_buy_pct": 0.00003,
        "gst_on_brokerage_txn": 0.18,
    },
}

# Known NSE major holidays (illustrative for 2025-2026; users should verify official NSE calendar)
NSE_HOLIDAYS: set[date] = {
    date(2026, 1, 26),  # Republic Day
    date(2026, 3, 3),   # Holi (approx)
    date(2026, 4, 3),   # Good Friday
    date(2026, 5, 1),   # Maharashtra Day
    date(2026, 8, 15),  # Independence Day
    date(2026, 10, 2),  # Mahatma Gandhi Jayanti
    date(2026, 12, 25), # Christmas
}


def get_openai_api_key() -> str:
    """Return the configured OpenAI API key from environment variables (never hardcoded)."""
    return os.getenv("OPENAI_API_KEY", "").strip()


def get_openai_model() -> str:
    """Return the configured OpenAI model name."""
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"


def get_gemini_api_key() -> str:
    """Return the configured Google Gemini API key from environment variables (never hardcoded)."""
    return (os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()


def get_gemini_model() -> str:
    """Return the configured Gemini model name."""
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"


def get_preferred_ai_provider() -> str:
    """Return preferred AI provider ('auto', 'gemini', or 'openai')."""
    val = os.getenv("AI_PROVIDER", "auto").strip().lower()
    return val if val in {"auto", "gemini", "openai"} else "auto"


def get_news_api_key() -> str:
    """Return the configured NewsAPI key from environment variables."""
    return os.getenv("NEWS_API_KEY", "").strip()


def is_placeholder_key(key: str) -> bool:
    """Check whether an API key is empty or still set to a template placeholder."""
    if not key:
        return True
    lower = key.lower()
    return lower.startswith("your_") or "api_key_here" in lower or lower in {"none", "null", "changeme"}


def get_api_status_summary() -> dict[str, bool]:
    """Return boolean availability of configured external APIs (without exposing key values)."""
    return {
        "openai_configured": not is_placeholder_key(get_openai_api_key()),
        "gemini_configured": not is_placeholder_key(get_gemini_api_key()),
        "newsapi_configured": not is_placeholder_key(get_news_api_key()),
        "alpha_vantage_configured": not is_placeholder_key(os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()),
        "finnhub_configured": not is_placeholder_key(os.getenv("FINNHUB_API_KEY", "").strip()),
        "kite_configured": (
            not is_placeholder_key(os.getenv("KITE_API_KEY", "").strip())
            and not is_placeholder_key(os.getenv("KITE_ACCESS_TOKEN", "").strip())
        ),
        "upstox_configured": not is_placeholder_key(os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()),
        "google_oauth_configured": (
            not is_placeholder_key(os.getenv("GOOGLE_CLIENT_ID", "").strip())
            and not is_placeholder_key(os.getenv("GOOGLE_CLIENT_SECRET", "").strip())
        ),
        "smtp_configured": (
            not is_placeholder_key(os.getenv("SMTP_HOST", "").strip())
            and not is_placeholder_key(os.getenv("SMTP_USER", "").strip())
        ),
    }

