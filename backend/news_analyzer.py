"""
AI Market News Analyzer Module for TradeMind AI.
Fetches real financial headlines from NewsAPI (when NEWS_API_KEY is configured) or
legitimate public RSS feeds (Economic Times / Google News India Business).
Never fabricates news articles or sources.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any
from urllib.parse import quote_plus

import feedparser
import requests

from config import NEWS_CACHE_TTL, get_news_api_key, is_placeholder_key

_NEWS_CACHE: dict[str, tuple[float, Any]] = {}

POSITIVE_WORDS = {
    "surge", "surges", "rally", "rallies", "gain", "gains", "jump", "jumps", "soar",
    "beat", "beats", "profit", "growth", "upgrade", "upgraded", "bullish", "record",
    "strong", "outperform", "buy", "expansion", "dividend", "order", "win", "wins",
    "approval", "boom", "robust", "recovery", "high", "rise", "rises", "positive",
}

NEGATIVE_WORDS = {
    "fall", "falls", "drop", "drops", "plunge", "plunges", "slump", "slumps", "loss",
    "losses", "miss", "misses", "downgrade", "downgraded", "bearish", "weak", "crash",
    "selloff", "sell-off", "decline", "declines", "probe", "penalty", "fine", "fraud",
    "lawsuit", "warning", "cut", "cuts", "concern", "concerns", "risk", "low", "debt",
    "inflation", "recession", "negative", "underperform",
}


def classify_sentiment(text: str) -> dict[str, Any]:
    """Classify financial headline/summary sentiment using a transparent financial lexicon."""
    tokens = [w.strip(".,!?:;\"'()[]") for w in (text or "").lower().split()]
    pos_hits = [w for w in tokens if w in POSITIVE_WORDS]
    neg_hits = [w for w in tokens if w in NEGATIVE_WORDS]
    score = len(pos_hits) - len(neg_hits)

    if score > 0:
        label = "Positive"
    elif score < 0:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "sentiment": label,
        "score": score,
        "positive_cues": sorted(set(pos_hits)),
        "negative_cues": sorted(set(neg_hits)),
    }


def _explain_possible_impact(title: str, sentiment: str, category: str) -> str:
    if sentiment == "Positive":
        return (
            f"Constructive {category.lower()} headline; positive sentiment can support short-term buying interest "
            "if confirmed by price holding above key moving averages and volume."
        )
    if sentiment == "Negative":
        return (
            f"Cautious {category.lower()} headline; negative sentiment may trigger near-term volatility or profit-booking "
            "around resistance/support levels."
        )
    return (
        f"Informational {category.lower()} update with balanced tone; watch price reaction rather than assuming immediate directional impact."
    )


def _fetch_from_newsapi(query: str, api_key: str, page_size: int = 15) -> list[dict[str, Any]]:
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": page_size,
        "apiKey": api_key,
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if data.get("status") != "ok":
        raise RuntimeError(data.get("message", "NewsAPI returned an error."))

    articles: list[dict[str, Any]] = []
    for item in data.get("articles", []):
        title = (item.get("title") or "").strip()
        if not title or title == "[Removed]":
            continue
        source_name = (item.get("source") or {}).get("name") or "NewsAPI Source"
        published = item.get("publishedAt") or "Unknown Date"
        desc = (item.get("description") or "").strip()
        articles.append({
            "title": title,
            "description": desc,
            "source": source_name,
            "published_at": published[:19].replace("T", " "),
            "url": item.get("url") or "",
            "api_provider": "NewsAPI",
        })
    return articles


def _fetch_from_google_news_rss(query: str, max_items: int = 15) -> list[dict[str, Any]]:
    encoded = quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"
    resp = requests.get(url, timeout=10, headers={"User-Agent": "TradeMindAI/1.0"})
    resp.raise_for_status()
    parsed = feedparser.parse(resp.content)
    articles: list[dict[str, Any]] = []
    for entry in parsed.entries[:max_items]:
        title = getattr(entry, "title", "").strip()
        if not title:
            continue
        source_obj = getattr(entry, "source", None)
        source_name = getattr(source_obj, "title", "") if source_obj else ""
        if not source_name and " - " in title:
            parts = title.rsplit(" - ", 1)
            title = parts[0].strip()
            source_name = parts[1].strip()
        published = getattr(entry, "published", "Unknown Date")
        articles.append({
            "title": title,
            "description": "",
            "source": source_name or "Google News India RSS",
            "published_at": published,
            "url": getattr(entry, "link", ""),
            "api_provider": "Google News RSS (Public Feed)",
        })
    return articles


def _fetch_from_et_markets_rss(max_items: int = 12) -> list[dict[str, Any]]:
    url = "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"
    resp = requests.get(url, timeout=10, headers={"User-Agent": "TradeMindAI/1.0"})
    resp.raise_for_status()
    parsed = feedparser.parse(resp.content)
    articles: list[dict[str, Any]] = []
    for entry in parsed.entries[:max_items]:
        title = getattr(entry, "title", "").strip()
        if not title:
            continue
        articles.append({
            "title": title,
            "description": getattr(entry, "summary", "").strip()[:240],
            "source": "The Economic Times Markets",
            "published_at": getattr(entry, "published", "Unknown Date"),
            "url": getattr(entry, "link", ""),
            "api_provider": "Economic Times RSS",
        })
    return articles


def fetch_financial_news(
    company_or_topic: str = "Indian stock market NIFTY SENSEX",
    category: str = "Market",
    news_api_key_override: str | None = None,
) -> dict[str, Any]:
    """
    Fetch real financial news headlines, classify sentiment, and categorize articles.
    Never fabricates news if external providers are unreachable.
    """
    query = company_or_topic.strip() or "Indian stock market NIFTY SENSEX"
    cache_key = f"news:{query.lower()}:{category}"
    cached = _NEWS_CACHE.get(cache_key)
    if cached and time.time() < cached[0]:
        return cached[1]

    api_key = (news_api_key_override or get_news_api_key()).strip()
    articles: list[dict[str, Any]] = []
    provider_used = ""
    errors: list[str] = []

    if not is_placeholder_key(api_key):
        try:
            articles = _fetch_from_newsapi(f"{query} India stock", api_key)
            provider_used = "NewsAPI.org"
        except Exception as exc:
            errors.append(f"NewsAPI request failed: {exc}")

    if not articles:
        # Legitimate RSS feeds fallback
        try:
            if category == "Market" and "nifty" in query.lower():
                et_articles = _fetch_from_et_markets_rss(max_items=10)
                articles.extend(et_articles)
            gn_articles = _fetch_from_google_news_rss(f"{query} NSE BSE stock", max_items=12)
            articles.extend(gn_articles)
            provider_used = "Public Financial RSS (Economic Times / Google News India)"
        except Exception as exc:
            errors.append(f"RSS news fetch failed: {exc}")

    # Deduplicate by title and enrich with sentiment & impact note
    seen_titles: set[str] = set()
    enriched: list[dict[str, Any]] = []
    for art in articles:
        t_key = art["title"].lower()
        if t_key in seen_titles:
            continue
        seen_titles.add(t_key)
        combined_text = f"{art['title']} {art.get('description', '')}"
        sent = classify_sentiment(combined_text)
        art_category = category if category in ("Company", "Market") else "Market"
        enriched.append({
            **art,
            "category": art_category,
            "sentiment": sent["sentiment"],
            "sentiment_score": sent["score"],
            "possible_impact": _explain_possible_impact(art["title"], sent["sentiment"], art_category),
        })

    pos_count = sum(1 for a in enriched if a["sentiment"] == "Positive")
    neg_count = sum(1 for a in enriched if a["sentiment"] == "Negative")
    neu_count = sum(1 for a in enriched if a["sentiment"] == "Neutral")

    payload = {
        "articles": enriched,
        "provider": provider_used or "Unavailable",
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "counts": {"Positive": pos_count, "Negative": neg_count, "Neutral": neu_count},
        "error": (
            "No real-time news could be retrieved right now. "
            + (" ".join(errors) if errors else "Check internet connectivity or configure NEWS_API_KEY in .env.")
        )
        if not enriched
        else None,
    }
    if enriched:
        _NEWS_CACHE[cache_key] = (time.time() + NEWS_CACHE_TTL, payload)
    return payload

