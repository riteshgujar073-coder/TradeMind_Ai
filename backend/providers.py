"""
Modular Market Data & External API Provider Layer for TradeMind AI.
Provides a uniform provider interface with explicit Data Status provenance
(LIVE | DELAYED | END OF DAY | SIMULATED | UNAVAILABLE), retry/rate-limit handling,
and health checks without ever substituting fake prices for missing feeds.
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests

from config import get_api_status_summary, is_placeholder_key

DATA_STATUS_LIVE = "LIVE"
DATA_STATUS_DELAYED = "DELAYED"
DATA_STATUS_EOD = "END OF DAY"
DATA_STATUS_SIMULATED = "SIMULATED"
DATA_STATUS_UNAVAILABLE = "UNAVAILABLE"


def _request_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 8,
    retries: int = 2,
) -> requests.Response:
    """HTTP GET with bounded exponential backoff for transient errors and 429 rate limits."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 429 and attempt < retries:
                time.sleep(0.6 * (attempt + 1))
                continue
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Provider HTTP request failed: {last_exc}")


class BaseMarketDataProvider:
    name: str = "base"
    display_name: str = "Base Provider"
    data_status: str = DATA_STATUS_UNAVAILABLE

    def is_configured(self) -> bool:
        return False

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "display_name": self.display_name,
            "configured": self.is_configured(),
            "data_status": self.data_status,
            "setup_hint": "",
        }


class YahooFinanceProvider(BaseMarketDataProvider):
    name = "yfinance"
    display_name = "Yahoo Finance (yfinance)"
    data_status = DATA_STATUS_DELAYED

    def is_configured(self) -> bool:
        try:
            import yfinance  # noqa: F401
            return True
        except ImportError:
            return False

    def health_check(self) -> dict[str, Any]:
        ok = self.is_configured()
        return {
            "provider": self.name,
            "display_name": self.display_name,
            "configured": ok,
            "data_status": DATA_STATUS_DELAYED if ok else DATA_STATUS_UNAVAILABLE,
            "coverage": "NSE/BSE Equities, Indian & Global Indices, Fundamentals, FX & Commodities",
            "setup_hint": "" if ok else "Install yfinance (`pip install yfinance`).",
        }


class AlphaVantageProvider(BaseMarketDataProvider):
    name = "alpha_vantage"
    display_name = "Alpha Vantage"

    def is_configured(self) -> bool:
        return not is_placeholder_key(os.getenv("ALPHA_VANTAGE_API_KEY", "").strip())

    def fetch_global_quote(self, symbol: str) -> dict[str, Any]:
        key = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
        if is_placeholder_key(key):
            return {"status": DATA_STATUS_UNAVAILABLE, "error": "ALPHA_VANTAGE_API_KEY not configured."}
        resp = _request_with_retry(
            "https://www.alphavantage.co/query",
            params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": key},
        )
        data = resp.json()
        if "Note" in data or "Information" in data:
            return {"status": DATA_STATUS_UNAVAILABLE, "error": data.get("Note") or data.get("Information")}
        quote = data.get("Global Quote", {})
        if not quote:
            return {"status": DATA_STATUS_UNAVAILABLE, "error": f"No Alpha Vantage quote returned for {symbol}."}
        return {
            "status": DATA_STATUS_DELAYED,
            "source": "Alpha Vantage",
            "symbol": symbol,
            "price": float(quote.get("05. price", 0.0) or 0.0),
            "change_pct": float(str(quote.get("10. change percent", "0%")).replace("%", "") or 0.0),
            "latest_trading_day": quote.get("07. latest trading day", ""),
        }

    def health_check(self) -> dict[str, Any]:
        ok = self.is_configured()
        return {
            "provider": self.name,
            "display_name": self.display_name,
            "configured": ok,
            "data_status": DATA_STATUS_DELAYED if ok else DATA_STATUS_UNAVAILABLE,
            "coverage": "Global Equities, FX & Supplemental Technical Quotes (Free tier: 25 req/day)",
            "setup_hint": "" if ok else "Set ALPHA_VANTAGE_API_KEY in .env to enable.",
        }


class FinnhubProvider(BaseMarketDataProvider):
    name = "finnhub"
    display_name = "Finnhub"

    def is_configured(self) -> bool:
        return not is_placeholder_key(os.getenv("FINNHUB_API_KEY", "").strip())

    def fetch_market_news(self, category: str = "general") -> dict[str, Any]:
        key = os.getenv("FINNHUB_API_KEY", "").strip()
        if is_placeholder_key(key):
            return {"status": DATA_STATUS_UNAVAILABLE, "articles": [], "error": "FINNHUB_API_KEY not configured."}
        resp = _request_with_retry(
            "https://finnhub.io/api/v1/news",
            params={"category": category, "token": key},
        )
        if resp.status_code != 200:
            return {"status": DATA_STATUS_UNAVAILABLE, "articles": [], "error": f"Finnhub HTTP {resp.status_code}"}
        return {"status": DATA_STATUS_DELAYED, "source": "Finnhub", "articles": resp.json()[:20]}

    def health_check(self) -> dict[str, Any]:
        ok = self.is_configured()
        return {
            "provider": self.name,
            "display_name": self.display_name,
            "configured": ok,
            "data_status": DATA_STATUS_DELAYED if ok else DATA_STATUS_UNAVAILABLE,
            "coverage": "Global Financial News & US/International Market Feeds",
            "setup_hint": "" if ok else "Set FINNHUB_API_KEY in .env to enable.",
        }


class KiteConnectProvider(BaseMarketDataProvider):
    """Zerodha Kite Connect integration structure for authorized live NSE/BSE quotes & option chains."""
    name = "kite_connect"
    display_name = "Zerodha Kite Connect"

    def is_configured(self) -> bool:
        return (
            not is_placeholder_key(os.getenv("KITE_API_KEY", "").strip())
            and not is_placeholder_key(os.getenv("KITE_ACCESS_TOKEN", "").strip())
        )

    def fetch_ltp(self, instruments: list[str]) -> dict[str, Any]:
        api_key = os.getenv("KITE_API_KEY", "").strip()
        access_token = os.getenv("KITE_ACCESS_TOKEN", "").strip()
        if not self.is_configured():
            return {
                "status": DATA_STATUS_UNAVAILABLE,
                "error": "Zerodha Kite Connect requires KITE_API_KEY and daily OAuth KITE_ACCESS_TOKEN.",
            }
        headers = {
            "X-Kite-Version": "3",
            "Authorization": f"token {api_key}:{access_token}",
        }
        resp = _request_with_retry(
            "https://api.kite.trade/quote/ltp",
            params=[("i", inst) for inst in instruments],
            headers=headers,
        )
        if resp.status_code != 200:
            return {"status": DATA_STATUS_UNAVAILABLE, "error": f"Kite API HTTP {resp.status_code}"}
        return {"status": DATA_STATUS_LIVE, "source": "Zerodha Kite Connect", "data": resp.json().get("data", {})}

    def health_check(self) -> dict[str, Any]:
        ok = self.is_configured()
        return {
            "provider": self.name,
            "display_name": self.display_name,
            "configured": ok,
            "data_status": DATA_STATUS_LIVE if ok else DATA_STATUS_UNAVAILABLE,
            "coverage": "Real-time NSE/BSE Ticks, Live Option Chain & Exchange Margin APIs (Paid Kite Developer App)",
            "setup_hint": "" if ok else "Configure KITE_API_KEY and KITE_ACCESS_TOKEN (via Kite OAuth flow) in .env.",
        }


class UpstoxProvider(BaseMarketDataProvider):
    """Upstox v2 API integration structure for authorized live NSE/BSE quotes & option chains."""
    name = "upstox"
    display_name = "Upstox API v2"

    def is_configured(self) -> bool:
        return not is_placeholder_key(os.getenv("UPSTOX_ACCESS_TOKEN", "").strip())

    def fetch_option_chain(self, instrument_key: str, expiry_date: str) -> dict[str, Any]:
        token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
        if not self.is_configured():
            return {
                "status": DATA_STATUS_UNAVAILABLE,
                "error": "Upstox API requires UPSTOX_ACCESS_TOKEN for live NSE option-chain feeds.",
            }
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
        }
        resp = _request_with_retry(
            "https://api.upstox.com/v2/option/chain",
            params={"instrument_key": instrument_key, "expiry_date": expiry_date},
            headers=headers,
        )
        if resp.status_code != 200:
            return {"status": DATA_STATUS_UNAVAILABLE, "error": f"Upstox API HTTP {resp.status_code}"}
        return {"status": DATA_STATUS_LIVE, "source": "Upstox v2", "data": resp.json().get("data", [])}

    def health_check(self) -> dict[str, Any]:
        ok = self.is_configured()
        return {
            "provider": self.name,
            "display_name": self.display_name,
            "configured": ok,
            "data_status": DATA_STATUS_LIVE if ok else DATA_STATUS_UNAVAILABLE,
            "coverage": "Real-time NSE/BSE Quotes & Live Option Chain / Greeks",
            "setup_hint": "" if ok else "Configure UPSTOX_API_KEY, UPSTOX_API_SECRET & UPSTOX_ACCESS_TOKEN in .env.",
        }


def get_providers_health() -> list[dict[str, Any]]:
    """Return health and setup status for all market data, news, and AI providers."""
    api_summary = get_api_status_summary()
    providers: list[dict[str, Any]] = [
        YahooFinanceProvider().health_check(),
        KiteConnectProvider().health_check(),
        UpstoxProvider().health_check(),
        AlphaVantageProvider().health_check(),
        FinnhubProvider().health_check(),
        {
            "provider": "openai",
            "display_name": "OpenAI LLM Engine",
            "configured": api_summary["openai_configured"],
            "data_status": "ACTIVE" if api_summary["openai_configured"] else "RULE_FALLBACK",
            "coverage": "Multi-Agent Copilot, Tool Calling, Research Reports & Signal Commentary",
            "setup_hint": "" if api_summary["openai_configured"] else "Set OPENAI_API_KEY in .env or session settings.",
        },
        {
            "provider": "news",
            "display_name": "Financial News (NewsAPI / RSS)",
            "configured": True,
            "data_status": "ACTIVE" if api_summary["newsapi_configured"] else "RSS_ACTIVE",
            "coverage": "Economic Times Markets & Google News India RSS (always active) + NewsAPI (optional)",
            "setup_hint": "" if api_summary["newsapi_configured"] else "Optional: set NEWS_API_KEY in .env for NewsAPI.",
        },
    ]
    return providers
