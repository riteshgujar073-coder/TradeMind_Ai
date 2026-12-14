"""
TradeMind AI — FastAPI Backend Server
Exposes all existing Python analytics, market data, technical analysis, signal generation,
AI engine, portfolio, risk manager, journal, backtesting, news, and alerts modules as JSON APIs,
and serves the compiled React + Vite frontend bundle when built.
"""

from __future__ import annotations

import math
import os
import secrets
from datetime import datetime
from typing import Any
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import ai_engine
import alerts as alerts_mod
import auth
import backtesting
import copilot_engine
import database as db
import market_data
import news_analyzer
import portfolio as portfolio_mod
import risk_manager
import signal_generator
import stock_screener
import technical_analysis
import trading_journal
from config import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    BASE_DIR,
    INDIAN_STOCKS_UNIVERSE,
    INDICATIVE_LOT_SIZES,
    IST_TIMEZONE,
    TIMEFRAME_CONFIG,
    get_api_status_summary,
)

IST = ZoneInfo(IST_TIMEZONE)

db.init_db()

app = FastAPI(title=f"{APP_NAME} API", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Runtime-only in-memory overrides (never written to disk/SQLite)
_SESSION_KEYS: dict[str, str] = {
    "openai": "",
    "gemini": "",
    "newsapi": "",
}


# ---------------------------------------------------------------------------
# Serialization Helpers
# ---------------------------------------------------------------------------

def _clean_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        if math.isnan(v) or math.isinf(v):
            return None
        return float(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    records = df.to_dict(orient="records")
    return [{str(k): _clean_val(v) for k, v in row.items()} for row in records]


def _get_demo_mode(override: bool | None = None, user: dict[str, Any] | None = None) -> bool:
    if override is not None:
        return override
    if user:
        prefs = db.get_user_preferences(int(user["id"]))
        return bool(prefs.get("demo_mode", False))
    return db.get_setting("demo_mode", "false") == "true"


def _openai_override() -> str | None:
    return _SESSION_KEYS["openai"].strip() or None


def _gemini_override() -> str | None:
    return _SESSION_KEYS["gemini"].strip() or None


def _news_override() -> str | None:
    return _SESSION_KEYS["newsapi"].strip() or None


def _serialize_ohlcv_with_indicators(df: pd.DataFrame, intraday: bool = False) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    ind = technical_analysis.add_all_indicators(df)
    rows: list[dict[str, Any]] = []
    for idx, row in ind.iterrows():
        ts = pd.Timestamp(idx)
        # Lightweight Charts accepts either unix seconds (int) for intraday or YYYY-MM-DD for daily
        time_val: int | str
        if intraday:
            time_val = int(ts.timestamp())
        else:
            time_val = ts.strftime("%Y-%m-%d")
        rows.append({
            "time": time_val,
            "label": ts.strftime("%Y-%m-%d %H:%M" if intraday else "%Y-%m-%d"),
            "open": _clean_val(round(float(row["Open"]), 2)),
            "high": _clean_val(round(float(row["High"]), 2)),
            "low": _clean_val(round(float(row["Low"]), 2)),
            "close": _clean_val(round(float(row["Close"]), 2)),
            "volume": _clean_val(int(row["Volume"])) if pd.notna(row.get("Volume")) else 0,
            "ema20": _clean_val(round(float(row["EMA_20"]), 2)) if pd.notna(row.get("EMA_20")) else None,
            "ema50": _clean_val(round(float(row["EMA_50"]), 2)) if pd.notna(row.get("EMA_50")) else None,
            "ema200": _clean_val(round(float(row["EMA_200"]), 2)) if pd.notna(row.get("EMA_200")) else None,
            "sma20": _clean_val(round(float(row["SMA_20"]), 2)) if pd.notna(row.get("SMA_20")) else None,
            "sma50": _clean_val(round(float(row["SMA_50"]), 2)) if pd.notna(row.get("SMA_50")) else None,
            "bbUpper": _clean_val(round(float(row["BB_Upper"]), 2)) if pd.notna(row.get("BB_Upper")) else None,
            "bbMid": _clean_val(round(float(row["BB_Mid"]), 2)) if pd.notna(row.get("BB_Mid")) else None,
            "bbLower": _clean_val(round(float(row["BB_Lower"]), 2)) if pd.notna(row.get("BB_Lower")) else None,
            "vwap": _clean_val(round(float(row["VWAP"]), 2)) if pd.notna(row.get("VWAP")) else None,
            "rsi14": _clean_val(round(float(row["RSI_14"]), 2)) if pd.notna(row.get("RSI_14")) else None,
            "macd": _clean_val(round(float(row["MACD"]), 3)) if pd.notna(row.get("MACD")) else None,
            "macdSignal": _clean_val(round(float(row["MACD_Signal"]), 3)) if pd.notna(row.get("MACD_Signal")) else None,
            "macdHist": _clean_val(round(float(row["MACD_Hist"]), 3)) if pd.notna(row.get("MACD_Hist")) else None,
        })
    return rows


def _serialize_technical_summary(summary: technical_analysis.TechnicalSummary) -> dict[str, Any]:
    return {
        "trend": summary.trend,
        "momentum": summary.momentum,
        "rsi_value": _clean_val(summary.rsi_value),
        "rsi_condition": summary.rsi_condition,
        "macd_signal": summary.macd_signal,
        "ema_alignment": summary.ema_alignment,
        "bollinger_state": summary.bollinger_state,
        "vwap_state": summary.vwap_state,
        "volume_state": summary.volume_state,
        "breakout_status": summary.breakout_status,
        "support_levels": [_clean_val(x) for x in summary.support_levels],
        "resistance_levels": [_clean_val(x) for x in summary.resistance_levels],
        "observations": summary.observations,
        "metrics": {k: _clean_val(v) for k, v in summary.metrics.items()},
    }


def _serialize_signal(sig: signal_generator.TradeSignal, generated_at: str, ai_text: str = "") -> dict[str, Any]:
    return {
        "symbol": sig.symbol,
        "company_name": sig.company_name,
        "signal": sig.signal,
        "current_price": _clean_val(sig.current_price),
        "entry_zone": sig.entry_zone,
        "entry_low": _clean_val(sig.entry_low),
        "entry_high": _clean_val(sig.entry_high),
        "target_1": _clean_val(sig.target_1),
        "target_2": _clean_val(sig.target_2),
        "stop_loss": _clean_val(sig.stop_loss),
        "risk_reward_ratio": _clean_val(sig.risk_reward_ratio),
        "confidence_score": int(sig.confidence_score),
        "timeframe": sig.timeframe,
        "reasons": sig.reasons,
        "score_breakdown": {k: _clean_val(v) for k, v in sig.score_breakdown.items()},
        "data_sufficient": sig.data_sufficient,
        "disclaimer": sig.disclaimer,
        "ai_explanation": ai_text or sig.ai_explanation,
        "generated_at": generated_at,
        "technical_summary": _serialize_technical_summary(sig.technical_summary) if sig.technical_summary else None,
    }


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------

class SettingsUpdate(BaseModel):
    demo_mode: bool | None = None
    default_capital: float | None = Field(default=None, ge=100.0)
    default_risk_pct: float | None = Field(default=None, ge=0.1, le=20.0)
    session_openai_key: str | None = None
    session_gemini_key: str | None = None
    session_news_key: str | None = None


class RegisterRequest(BaseModel):
    full_name: str
    email: str
    password: str
    confirm_password: str
    accept_terms: bool = True


class LoginRequest(BaseModel):
    email: str
    password: str
    remember_me: bool = False


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str
    confirm_password: str


class ConversationCreateRequest(BaseModel):
    title: str = "New Chat"
    mode: str = "chat"


class ConversationRenameRequest(BaseModel):
    title: str


class RiskCalcRequest(BaseModel):
    capital: float = Field(gt=0)
    risk_pct: float = Field(gt=0, le=50)
    entry_price: float = Field(gt=0)
    stop_loss_price: float = Field(gt=0)
    target_price: float | None = None
    side: str = "LONG"
    lot_size: int = Field(default=1, ge=1)
    daily_loss_limit_pct: float = Field(default=3.0, gt=0, le=50)
    trade_segment: str = "Equity Delivery (CNC)"
    allow_leverage: bool = False


class PortfolioTxRequest(BaseModel):
    symbol: str
    action: str  # BUY | SELL
    quantity: float = Field(gt=0)
    price: float = Field(gt=0)
    fees: float = Field(default=0.0, ge=0.0)
    tx_date: str | None = None
    notes: str = ""


class JournalCreateRequest(BaseModel):
    symbol: str
    side: str = "LONG"
    entry_price: float = Field(gt=0)
    exit_price: float | None = None
    quantity: float = Field(gt=0)
    stop_loss: float | None = None
    target_price: float | None = None
    trade_date: str
    exit_date: str | None = None
    strategy: str = ""
    notes: str = ""


class BacktestRequest(BaseModel):
    symbol: str
    strategy_name: str
    start_date: str
    end_date: str
    initial_capital: float = Field(default=100000.0, ge=1000.0)
    cost_per_side_pct: float = Field(default=0.1, ge=0.0, le=2.0)


class AlertCreateRequest(BaseModel):
    symbol: str
    condition_type: str
    threshold_value: float = Field(gt=0)
    notes: str = ""


class ChatRequest(BaseModel):
    message: str


# ---------------------------------------------------------------------------
# Endpoints: Authentication & Session Management
# ---------------------------------------------------------------------------

def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return fwd or (request.client.host if request.client else "")


@app.post("/api/auth/register")
def api_register(req: RegisterRequest, request: Request, response: Response) -> dict[str, Any]:
    try:
        reg = auth.register_user(
            full_name=req.full_name,
            email=req.email,
            password=req.password,
            confirm_password=req.confirm_password,
            accept_terms=req.accept_terms,
        )
        session_info = auth.authenticate_user(
            email=req.email,
            password=req.password,
            remember_me=True,
            user_agent=request.headers.get("user-agent", ""),
            ip_address=_client_ip(request),
        )
        auth.set_session_cookie(response, session_info["token"], remember_me=True)
        return {
            "user": session_info["user"],
            "token": session_info["token"],
            "expires_at": session_info["expires_at"],
            "verification_sent": reg["verification_sent"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc


@app.post("/api/auth/login")
def api_login(req: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
    try:
        session_info = auth.authenticate_user(
            email=req.email,
            password=req.password,
            remember_me=req.remember_me,
            user_agent=request.headers.get("user-agent", ""),
            ip_address=_client_ip(request),
        )
        auth.set_session_cookie(response, session_info["token"], remember_me=req.remember_me)
        return {
            "user": session_info["user"],
            "token": session_info["token"],
            "expires_at": session_info["expires_at"],
            "remember_me": session_info["remember_me"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/auth/logout")
def api_logout(
    response: Response,
    current_user: dict[str, Any] | None = Depends(auth.get_optional_user),
) -> dict[str, str]:
    if current_user and current_user.get("token_hash"):
        db.revoke_session(str(current_user["token_hash"]))
        db.log_audit_event("LOGOUT", "session", user_id=int(current_user["id"]))
    auth.clear_session_cookie(response)
    return {"status": "logged_out"}


@app.get("/api/auth/me")
def api_me(current_user: dict[str, Any] = Depends(auth.get_current_user)) -> dict[str, Any]:
    prefs = db.get_user_preferences(int(current_user["id"]))
    sessions = db.list_user_sessions(int(current_user["id"]))
    return {
        "user": {k: v for k, v in current_user.items() if k != "token_hash"},
        "preferences": prefs,
        "active_sessions_count": len(sessions),
        "copilot_status": copilot_engine.get_copilot_status(
            gemini_key_override=_gemini_override(),
            openai_key_override=_openai_override(),
        ),
    }


@app.post("/api/auth/forgot-password")
def api_forgot_password(req: ForgotPasswordRequest) -> dict[str, Any]:
    try:
        return auth.request_password_reset(req.email)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/auth/reset-password")
def api_reset_password(req: ResetPasswordRequest) -> dict[str, str]:
    try:
        auth.complete_password_reset(req.token, req.new_password, req.confirm_password)
        return {"status": "password_reset", "message": "Password updated successfully. You can now sign in."}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/auth/google/url")
def api_google_oauth_url(request: Request, response: Response) -> dict[str, Any]:
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        return {
            "configured": False,
            "url": None,
            "message": "Google OAuth is not configured. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env to enable Google Login.",
        }
    redirect_uri = os.getenv("GOOGLE_REDIRECT_URI", "").strip() or str(request.base_url).rstrip("/") + "/api/auth/google/callback"
    state = secrets.token_urlsafe(24)
    response.set_cookie("trademind_oauth_state", state, httponly=True, samesite="lax", max_age=600, path="/")
    params = urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "access_type": "online",
        "prompt": "select_account",
    })
    return {"configured": True, "url": f"https://accounts.google.com/o/oauth2/v2/auth?{params}"}


@app.get("/api/auth/google/callback")
def api_google_oauth_callback(
    request: Request,
    code: str = Query(default=""),
    state: str = Query(default=""),
) -> RedirectResponse:
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    cookie_state = request.cookies.get("trademind_oauth_state", "")
    if not client_id or not client_secret or not code or not state or state != cookie_state:
        return RedirectResponse(url="/?auth_error=google_oauth_failed", status_code=302)

    redirect_uri = os.getenv("GOOGLE_REDIRECT_URI", "").strip() or str(request.base_url).rstrip("/") + "/api/auth/google/callback"
    try:
        tok_resp = requests.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
            timeout=10,
        )
        tok_resp.raise_for_status()
        access_token = tok_resp.json().get("access_token", "")
        user_resp = requests.get(
            "https://www.googleapis.com/oauth2/v2/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=10,
        )
        user_resp.raise_for_status()
        uinfo = user_resp.json()
        session_info = auth.authenticate_or_register_google_user(
            email=uinfo.get("email", ""),
            full_name=uinfo.get("name", ""),
            picture_url=uinfo.get("picture", ""),
            user_agent=request.headers.get("user-agent", ""),
            ip_address=_client_ip(request),
        )
        redir = RedirectResponse(url="/", status_code=302)
        auth.set_session_cookie(redir, session_info["token"], remember_me=True)
        redir.delete_cookie("trademind_oauth_state", path="/")
        return redir
    except Exception:
        return RedirectResponse(url="/?auth_error=google_oauth_error", status_code=302)


# ---------------------------------------------------------------------------
# Endpoints: Bootstrap, Health, Settings, Search
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "app": APP_NAME, "version": APP_VERSION}


@app.get("/api/bootstrap")
def get_bootstrap(current_user: dict[str, Any] | None = Depends(auth.get_optional_user)) -> dict[str, Any]:
    api_summary = get_api_status_summary()
    openai_live = api_summary["openai_configured"] or bool(_openai_override())
    gemini_live = api_summary["gemini_configured"] or bool(_gemini_override())
    newsapi_live = api_summary["newsapi_configured"] or bool(_news_override())

    uid = int(current_user["id"]) if current_user else db.LEGACY_SYSTEM_USER_ID
    alerts = db.get_alerts(active_only=False, user_id=uid)
    active_alerts = [a for a in alerts if a["is_active"] and not a["triggered"]]
    triggered_alerts = [a for a in alerts if a["triggered"]]

    if current_user:
        prefs = db.get_user_preferences(uid)
        demo_val = bool(prefs.get("demo_mode", False))
        def_cap = float(prefs.get("default_capital", 5000.0))
        def_risk = float(prefs.get("default_risk_pct", 1.0))
    else:
        demo_val = _get_demo_mode()
        def_cap = float(db.get_setting("default_capital", "5000") or 5000)
        def_risk = float(db.get_setting("default_risk_pct", "1.0") or 1.0)

    copilot_status = copilot_engine.get_copilot_status(
        gemini_key_override=_gemini_override(),
        openai_key_override=_openai_override(),
    )

    return {
        "app_name": APP_NAME,
        "app_tagline": APP_TAGLINE,
        "app_version": APP_VERSION,
        "user": {k: v for k, v in current_user.items() if k != "token_hash"} if current_user else None,
        "market_status": market_data.get_market_status(),
        "demo_mode": demo_val,
        "default_capital": def_cap,
        "default_risk_pct": def_risk,
        "api_status": {
            **api_summary,
            "openai_active": openai_live,
            "gemini_active": gemini_live,
            "newsapi_active": newsapi_live,
            "session_openai_set": bool(_openai_override()),
            "session_gemini_set": bool(_gemini_override()),
            "session_news_set": bool(_news_override()),
        },
        "copilot_status": copilot_status,
        "timeframes": list(TIMEFRAME_CONFIG.keys()),
        "lot_sizes": INDICATIVE_LOT_SIZES,
        "alerts_summary": {
            "total": len(alerts),
            "active": len(active_alerts),
            "triggered": len(triggered_alerts),
            "items": alerts[:10],
        },
    }


@app.post("/api/settings")
def update_settings(
    req: SettingsUpdate,
    current_user: dict[str, Any] | None = Depends(auth.get_optional_user),
) -> dict[str, Any]:
    if current_user:
        uid = int(current_user["id"])
        updates: dict[str, Any] = {}
        if req.demo_mode is not None:
            updates["demo_mode"] = req.demo_mode
            market_data.clear_market_cache()
        if req.default_capital is not None:
            updates["default_capital"] = req.default_capital
        if req.default_risk_pct is not None:
            updates["default_risk_pct"] = req.default_risk_pct
        if updates:
            db.update_user_preferences(uid, updates)
    else:
        if req.demo_mode is not None:
            db.set_setting("demo_mode", "true" if req.demo_mode else "false")
            market_data.clear_market_cache()
        if req.default_capital is not None:
            db.set_setting("default_capital", str(req.default_capital))
        if req.default_risk_pct is not None:
            db.set_setting("default_risk_pct", str(req.default_risk_pct))

    if req.session_openai_key is not None:
        _SESSION_KEYS["openai"] = req.session_openai_key.strip()
    if req.session_gemini_key is not None:
        _SESSION_KEYS["gemini"] = req.session_gemini_key.strip()
    if req.session_news_key is not None:
        _SESSION_KEYS["newsapi"] = req.session_news_key.strip()
    return get_bootstrap(current_user=current_user)


@app.post("/api/cache/clear")
def clear_caches() -> dict[str, str]:
    market_data.clear_market_cache()
    stock_screener._SCREENER_CACHE.clear()
    news_analyzer._NEWS_CACHE.clear()
    return {"status": "cleared"}


@app.get("/api/stocks/search")
def search_stocks(
    q: str = Query(default=""),
    limit: int = Query(default=20, ge=1, le=50),
    include_indices: bool = Query(default=True),
) -> dict[str, Any]:
    matches = market_data.search_stocks(q, limit=limit)
    if not include_indices:
        matches = [m for m in matches if not m["symbol"].startswith("^")]
    return {"results": matches}


# ---------------------------------------------------------------------------
# Endpoints: Market Overview, Watch, Chart, Intelligence
# ---------------------------------------------------------------------------

@app.get("/api/market/overview")
def get_market_overview(demo_mode: bool | None = Query(default=None)) -> dict[str, Any]:
    demo = _get_demo_mode(demo_mode)
    mkt_status = market_data.get_market_status()
    idx_res = market_data.get_indices_overview(demo_mode=demo)
    movers_res = market_data.get_market_movers(demo_mode=demo)

    indices_clean: dict[str, Any] = {}
    for name, item in idx_res["indices"].items():
        spark: list[float] = []
        df_idx = item.get("df")
        if isinstance(df_idx, pd.DataFrame) and not df_idx.empty:
            spark = [round(float(x), 2) for x in df_idx["Close"].tail(20).tolist()]
        indices_clean[name] = {
            "name": item.get("name", name),
            "symbol": item.get("symbol"),
            "exchange": item.get("exchange"),
            "price": _clean_val(item.get("price")),
            "change": _clean_val(item.get("change")),
            "change_pct": _clean_val(item.get("change_pct")),
            "high": _clean_val(item.get("high")),
            "low": _clean_val(item.get("low")),
            "data_timestamp": item.get("data_timestamp", "N/A"),
            "source": item.get("source", ""),
            "is_demo": bool(item.get("is_demo", demo)),
            "sparkline": spark,
            "error": item.get("error"),
        }

    rows_df = movers_res.get("rows_df", pd.DataFrame())
    sectors: list[dict[str, Any]] = []
    if isinstance(rows_df, pd.DataFrame) and not rows_df.empty:
        sec_df = (
            rows_df.groupby("Sector", as_index=False)
            .agg(
                stocks=("Symbol", "count"),
                avg_change_pct=("Change (%)", "mean"),
                advancers=("Change (%)", lambda s: int((s > 0).sum())),
            )
            .sort_values("avg_change_pct", ascending=False)
        )
        sec_df["avg_change_pct"] = sec_df["avg_change_pct"].round(2)
        sec_df["advance_ratio_pct"] = ((sec_df["advancers"] / sec_df["stocks"]) * 100.0).round(0)
        sectors = _df_records(sec_df)

    return {
        "market_status": mkt_status,
        "indices": indices_clean,
        "fetched_at": idx_res["fetched_at"],
        "is_demo": demo,
        "index_errors": idx_res["errors"],
        "movers": {
            "rows": _df_records(rows_df),
            "top_gainers": _df_records(movers_res.get("top_gainers", pd.DataFrame())),
            "top_losers": _df_records(movers_res.get("top_losers", pd.DataFrame())),
            "most_active": _df_records(movers_res.get("most_active", pd.DataFrame())),
            "advances": int(movers_res.get("advances", 0)),
            "declines": int(movers_res.get("declines", 0)),
            "unchanged": int(movers_res.get("unchanged", 0)),
            "avg_change_pct": _clean_val(movers_res.get("avg_change_pct", 0.0)),
            "market_trend": movers_res.get("market_trend", "Unavailable"),
            "source": movers_res.get("source", "Yahoo Finance (yfinance)"),
            "data_timestamp": movers_res.get("data_timestamp", "N/A"),
            "fetched_at": movers_res.get("fetched_at", idx_res["fetched_at"]),
            "error": movers_res.get("error"),
        },
        "sectors": sectors,
    }


@app.get("/api/market/chart")
def get_market_chart(
    symbol: str = Query(default="^NSEI"),
    timeframe: str = Query(default="6 Months"),
    demo_mode: bool | None = Query(default=None),
) -> dict[str, Any]:
    demo = _get_demo_mode(demo_mode)
    norm_sym = market_data.normalize_indian_symbol(symbol)
    tf_cfg = TIMEFRAME_CONFIG.get(timeframe, TIMEFRAME_CONFIG["6 Months"])
    intraday = tf_cfg["interval"] in ("5m", "15m")

    quote = market_data.get_stock_quote_and_info(norm_sym, demo_mode=demo)
    hist = market_data.get_stock_history(norm_sym, timeframe=timeframe, demo_mode=demo)

    df = hist.get("df", pd.DataFrame())
    if hist.get("error") or df.empty:
        return {
            "symbol": norm_sym,
            "timeframe": timeframe,
            "intraday": intraday,
            "quote": {k: _clean_val(v) for k, v in quote.items()},
            "candles": [],
            "technical_summary": None,
            "source": hist.get("source", quote.get("source", "Unavailable")),
            "data_timestamp": hist.get("data_timestamp", "N/A"),
            "fetched_at": hist.get("fetched_at", ""),
            "is_demo": demo,
            "error": hist.get("error") or f"No market data available for {norm_sym}.",
        }

    candles = _serialize_ohlcv_with_indicators(df, intraday=intraday)
    tech_summary = technical_analysis.analyze_technicals(df)

    # Period return & performance stats
    first_close = float(df["Close"].iloc[0])
    last_close = float(df["Close"].iloc[-1])
    period_return_pct = round(((last_close - first_close) / first_close) * 100.0, 2) if first_close else 0.0
    period_high = round(float(df["High"].max()), 2)
    period_low = round(float(df["Low"].min()), 2)
    avg_vol = int(df["Volume"].mean()) if "Volume" in df.columns and df["Volume"].notna().any() else 0

    return {
        "symbol": norm_sym,
        "timeframe": timeframe,
        "timeframe_label": tf_cfg.get("label", timeframe),
        "intraday": intraday,
        "quote": {k: _clean_val(v) for k, v in quote.items()},
        "candles": candles,
        "technical_summary": _serialize_technical_summary(tech_summary),
        "performance": {
            "period_return_pct": period_return_pct,
            "period_high": period_high,
            "period_low": period_low,
            "avg_volume": avg_vol,
            "bars_count": len(candles),
        },
        "source": hist.get("source", "Yahoo Finance (yfinance)"),
        "data_timestamp": hist.get("data_timestamp", "N/A"),
        "fetched_at": hist.get("fetched_at", ""),
        "is_demo": demo,
        "error": None,
    }


@app.get("/api/market/intelligence")
def get_market_intelligence(
    symbol: str = Query(default="^NSEI"),
    timeframe: str = Query(default="6 Months"),
    demo_mode: bool | None = Query(default=None),
) -> dict[str, Any]:
    """Structured AI Market Intelligence feed for the Overview right-side dock."""
    demo = _get_demo_mode(demo_mode)
    norm_sym = market_data.normalize_indian_symbol(symbol)
    quote = market_data.get_stock_quote_and_info(norm_sym, demo_mode=demo)
    hist = market_data.get_stock_history(norm_sym, timeframe=timeframe, demo_mode=demo)
    movers = market_data.get_market_movers(demo_mode=demo)

    df = hist.get("df", pd.DataFrame())
    if hist.get("error") or df.empty:
        return {
            "symbol": norm_sym,
            "sentiment": "Unavailable",
            "summary": hist.get("error") or "Unable to compute market intelligence.",
            "bullish_observations": [],
            "bearish_observations": [],
            "support_levels": [],
            "resistance_levels": [],
            "risks": ["Insufficient historical bars for technical risk evaluation."],
            "technical_summary": None,
            "used_openai": False,
        }

    tech = technical_analysis.analyze_technicals(df)
    sig = signal_generator.generate_signal(df, norm_sym, quote.get("company_name", norm_sym), timeframe=timeframe)
    ai_explain = ai_engine.explain_signal_with_ai(
        quote=quote,
        tech=tech,
        signal=sig,
        api_key_override=_openai_override(),
    )

    bullish_obs: list[str] = []
    bearish_obs: list[str] = []
    for obs in tech.observations:
        st_lower = str(obs.get("status", "")).lower()
        line = f"{obs['indicator']} ({obs['status']}): {obs['explanation']}"
        if any(w in st_lower for w in ["bull", "above", "oversold", "support", "high", "up"]):
            bullish_obs.append(line)
        elif any(w in st_lower for w in ["bear", "below", "overbought", "resist", "down"]):
            bearish_obs.append(line)

    for r in sig.reasons:
        if any(w in r.lower() for w in ["bullish", "above", "oversold", "positive", "expansion"]):
            if r not in bullish_obs:
                bullish_obs.append(r)
        elif any(w in r.lower() for w in ["bearish", "below", "overbought", "pressure"]):
            if r not in bearish_obs:
                bearish_obs.append(r)

    risks: list[str] = []
    if tech.rsi_value is not None and tech.rsi_value >= 70:
        risks.append(f"RSI(14) at {tech.rsi_value} signals overbought extension; pullback risk near resistance.")
    if tech.rsi_value is not None and tech.rsi_value <= 30:
        risks.append(f"RSI(14) at {tech.rsi_value} signals oversold pressure; catch-the-knife risk without reversal confirmation.")
    if not movers.get("error"):
        adv = movers.get("advances", 0)
        dec = movers.get("declines", 0)
        if dec > adv:
            risks.append(f"Broad market breadth is weak ({adv} advancing vs {dec} declining NIFTY stocks).")
    if not risks:
        risks.append("Delayed/EOD feed: verify intraday order-book liquidity & macro events before live execution.")
    if tech.support_levels:
        risks.append(f"Key downside invalidation below support ₹{tech.support_levels[0]:,.2f}.")

    overall_sentiment = movers.get("market_trend") if norm_sym.startswith("^") else tech.trend
    if overall_sentiment in (None, "Unavailable"):
        overall_sentiment = tech.trend

    return {
        "symbol": norm_sym,
        "company_name": quote.get("company_name", norm_sym),
        "sentiment": overall_sentiment,
        "signal_bias": sig.signal,
        "confidence_score": sig.confidence_score,
        "summary": ai_explain["text"],
        "used_openai": bool(ai_explain.get("used_openai")),
        "bullish_observations": bullish_obs[:4],
        "bearish_observations": bearish_obs[:4],
        "support_levels": [_clean_val(x) for x in tech.support_levels],
        "resistance_levels": [_clean_val(x) for x in tech.resistance_levels],
        "risks": risks[:4],
        "technical_summary": _serialize_technical_summary(tech),
        "data_timestamp": hist.get("data_timestamp", "N/A"),
        "is_demo": demo,
    }


# ---------------------------------------------------------------------------
# Endpoints: AI Signals (Single + Multi-Stock Matrix)
# ---------------------------------------------------------------------------

@app.get("/api/signals")
def get_signal_detail(
    symbol: str = Query(default="RELIANCE.NS"),
    timeframe: str = Query(default="6 Months"),
    include_ai: bool = Query(default=True),
    demo_mode: bool | None = Query(default=None),
) -> dict[str, Any]:
    demo = _get_demo_mode(demo_mode)
    norm_sym = market_data.normalize_indian_symbol(symbol)
    quote = market_data.get_stock_quote_and_info(norm_sym, demo_mode=demo)
    hist = market_data.get_stock_history(norm_sym, timeframe=timeframe, demo_mode=demo)
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    df = hist.get("df", pd.DataFrame())
    if hist.get("error") or df.empty:
        return {
            "error": hist.get("error") or "Insufficient market data to generate signal.",
            "signal": None,
            "source": hist.get("source", "Unavailable"),
            "data_timestamp": hist.get("data_timestamp", "N/A"),
            "is_demo": demo,
        }

    sig = signal_generator.generate_signal(
        df=df,
        symbol=norm_sym,
        company_name=quote.get("company_name", norm_sym),
        timeframe=f"{timeframe} (Daily Bars)",
    )
    ai_text = ""
    used_openai = False
    if include_ai and sig.data_sufficient and sig.technical_summary is not None:
        ai_res = ai_engine.explain_signal_with_ai(
            quote=quote,
            tech=sig.technical_summary,
            signal=sig,
            api_key_override=_openai_override(),
        )
        ai_text = ai_res["text"]
        used_openai = bool(ai_res.get("used_openai"))

    return {
        "signal": _serialize_signal(sig, generated_at=now_ist, ai_text=ai_text),
        "used_openai": used_openai,
        "source": hist.get("source", "Unavailable"),
        "data_timestamp": hist.get("data_timestamp", "N/A"),
        "fetched_at": hist.get("fetched_at", now_ist),
        "is_demo": demo,
        "error": None,
    }


@app.get("/api/signals/matrix")
def get_signals_matrix(
    timeframe: str = Query(default="6 Months"),
    limit: int = Query(default=15, ge=5, le=30),
    demo_mode: bool | None = Query(default=None),
) -> dict[str, Any]:
    """Generate a live trading signals table across top curated NSE stocks."""
    demo = _get_demo_mode(demo_mode)
    tickers = list(INDIAN_STOCKS_UNIVERSE.keys())[:limit]
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    rows: list[dict[str, Any]] = []

    for sym in tickers:
        hist = market_data.get_stock_history(sym, timeframe=timeframe, demo_mode=demo)
        df = hist.get("df", pd.DataFrame())
        if hist.get("error") or df.empty:
            continue
        comp_name = market_data.get_company_name(sym)
        sig = signal_generator.generate_signal(df=df, symbol=sym, company_name=comp_name, timeframe=timeframe)
        if not sig.data_sufficient:
            continue
        rows.append({
            "symbol": sig.symbol,
            "company_name": sig.company_name,
            "sector": INDIAN_STOCKS_UNIVERSE.get(sym, ("", "Equity"))[1],
            "signal": sig.signal,
            "current_price": _clean_val(sig.current_price),
            "entry_zone": sig.entry_zone,
            "stop_loss": _clean_val(sig.stop_loss),
            "target_1": _clean_val(sig.target_1),
            "target_2": _clean_val(sig.target_2),
            "risk_reward_ratio": _clean_val(sig.risk_reward_ratio),
            "confidence_score": int(sig.confidence_score),
            "generated_at": now_ist,
            "primary_reason": sig.reasons[0] if sig.reasons else "",
            "data_timestamp": hist.get("data_timestamp", "N/A"),
        })

    rows.sort(key=lambda r: r["confidence_score"], reverse=True)
    return {
        "rows": rows,
        "generated_at": now_ist,
        "timeframe": timeframe,
        "is_demo": demo,
    }


# ---------------------------------------------------------------------------
# Endpoints: News, Screener
# ---------------------------------------------------------------------------

@app.get("/api/news")
def get_market_news(
    topic: str = Query(default="Indian stock market NIFTY SENSEX"),
    category: str = Query(default="Market"),
) -> dict[str, Any]:
    res = news_analyzer.fetch_financial_news(
        company_or_topic=topic,
        category=category,
        news_api_key_override=_news_override(),
    )
    if res.get("error"):
        return {**res, "synthesis": "", "used_openai": False}

    synth = ai_engine.synthesize_news_with_ai(
        articles=res["articles"],
        topic=topic,
        api_key_override=_openai_override(),
    )
    return {
        **res,
        "synthesis": synth["text"],
        "used_openai": bool(synth.get("used_openai")),
    }


@app.get("/api/screener")
def get_screener(demo_mode: bool | None = Query(default=None)) -> dict[str, Any]:
    demo = _get_demo_mode(demo_mode)
    scr = stock_screener.fetch_screener_universe(demo_mode=demo)
    df = scr.get("df", pd.DataFrame())
    return {
        "rows": _df_records(df),
        "sectors": sorted(df["Sector"].unique().tolist()) if isinstance(df, pd.DataFrame) and not df.empty else [],
        "source": scr.get("source", "Unavailable"),
        "data_timestamp": scr.get("data_timestamp", "N/A"),
        "fetched_at": scr.get("fetched_at", ""),
        "is_demo": demo,
        "error": scr.get("error"),
    }


# ---------------------------------------------------------------------------
# Endpoints: Risk Manager, Portfolio, Trading Journal, Backtesting
# ---------------------------------------------------------------------------

@app.post("/api/risk/calculate")
def calculate_risk(req: RiskCalcRequest) -> dict[str, Any]:
    res = risk_manager.calculate_position_risk(
        capital=req.capital,
        risk_pct=req.risk_pct,
        entry_price=req.entry_price,
        stop_loss_price=req.stop_loss_price,
        target_price=req.target_price if (req.target_price and req.target_price > 0) else None,
        side=req.side,
        lot_size=req.lot_size,
        daily_loss_limit_pct=req.daily_loss_limit_pct,
        trade_segment=req.trade_segment,
        allow_leverage=req.allow_leverage,
    )
    charges_breakdown = {}
    if res.is_valid and res.position_value > 0:
        sell_val = (req.target_price or req.entry_price) * res.recommended_quantity
        charges_breakdown = risk_manager.estimate_indian_transaction_costs(
            buy_value=res.position_value,
            sell_value=sell_val,
            trade_segment=req.trade_segment,
        )

    return {
        "capital": _clean_val(res.capital),
        "risk_pct": _clean_val(res.risk_pct),
        "max_risk_amount": _clean_val(res.max_risk_amount),
        "entry_price": _clean_val(res.entry_price),
        "stop_loss_price": _clean_val(res.stop_loss_price),
        "target_price": _clean_val(res.target_price),
        "side": res.side,
        "risk_per_share": _clean_val(res.risk_per_share),
        "raw_quantity": int(res.raw_quantity),
        "lot_size": int(res.lot_size),
        "recommended_quantity": int(res.recommended_quantity),
        "recommended_lots": int(res.recommended_lots),
        "position_value": _clean_val(res.position_value),
        "capital_utilization_pct": _clean_val(res.capital_utilization_pct),
        "actual_risk_amount": _clean_val(res.actual_risk_amount),
        "actual_risk_pct": _clean_val(res.actual_risk_pct),
        "potential_profit_gross": _clean_val(res.potential_profit_gross),
        "estimated_charges": _clean_val(res.estimated_charges),
        "potential_profit_net": _clean_val(res.potential_profit_net),
        "risk_reward_ratio": _clean_val(res.risk_reward_ratio),
        "daily_loss_limit_amount": _clean_val(res.daily_loss_limit_amount),
        "max_trades_before_daily_limit": int(res.max_trades_before_daily_limit),
        "warnings": res.warnings,
        "is_valid": res.is_valid,
        "error_message": res.error_message,
        "charges_breakdown": charges_breakdown,
    }


@app.get("/api/portfolio")
def get_portfolio(demo_mode: bool | None = Query(default=None)) -> dict[str, Any]:
    demo = _get_demo_mode(demo_mode)
    eval_res = portfolio_mod.evaluate_portfolio(demo_mode=demo)
    holdings_df = eval_res["holdings_df"]
    txs = db.get_portfolio_transactions()

    # Build a synthetic historical equity curve across held stocks if holdings exist
    perf_series: list[dict[str, Any]] = []
    if isinstance(holdings_df, pd.DataFrame) and not holdings_df.empty:
        total_inv = float(eval_res["total_invested"])
        date_totals: pd.Series | None = None
        for _, row in holdings_df.iterrows():
            sym = str(row["Symbol"])
            qty = float(row["Quantity"])
            h_res = market_data.get_stock_history(sym, timeframe="3 Months", demo_mode=demo)
            h_df = h_res.get("df", pd.DataFrame())
            if not h_df.empty:
                val_s = h_df["Close"].astype(float) * qty
                val_s.index = pd.to_datetime(val_s.index).strftime("%Y-%m-%d")
                val_s = val_s[~val_s.index.duplicated(keep="last")]
                date_totals = val_s if date_totals is None else date_totals.add(val_s, fill_value=0.0)
        if date_totals is not None and not date_totals.empty:
            date_totals = date_totals.sort_index().tail(60)
            for dt_str, val in date_totals.items():
                perf_series.append({
                    "date": str(dt_str),
                    "value": round(float(val), 2),
                    "invested": round(total_inv, 2),
                })

    return {
        "holdings": _df_records(holdings_df),
        "transactions": txs,
        "performance_series": perf_series,
        "total_invested": _clean_val(eval_res["total_invested"]),
        "total_current_value": _clean_val(eval_res["total_current_value"]),
        "total_unrealized_pnl": _clean_val(eval_res["total_unrealized_pnl"]),
        "total_return_pct": _clean_val(eval_res["total_return_pct"]),
        "priced_count": int(eval_res["priced_count"]),
        "missing_prices": eval_res["missing_prices"],
        "is_demo": demo,
    }


@app.post("/api/portfolio/transaction")
def add_portfolio_tx(req: PortfolioTxRequest, demo_mode: bool | None = Query(default=None)) -> dict[str, Any]:
    demo = _get_demo_mode(demo_mode)
    norm = market_data.normalize_indian_symbol(req.symbol)
    q_info = market_data.get_stock_quote_and_info(norm, demo_mode=demo)
    try:
        if req.action.upper() == "BUY":
            portfolio_mod.add_buy_position(
                symbol=norm,
                company_name=q_info.get("company_name", norm),
                quantity=req.quantity,
                price=req.price,
                exchange=q_info.get("exchange", "NSE"),
                fees=req.fees,
                tx_date=req.tx_date,
                notes=req.notes,
            )
        elif req.action.upper() == "SELL":
            portfolio_mod.sell_position(
                symbol=norm,
                quantity=req.quantity,
                price=req.price,
                fees=req.fees,
                tx_date=req.tx_date,
                notes=req.notes,
            )
        else:
            raise ValueError("Action must be BUY or SELL.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return get_portfolio(demo_mode=demo)


@app.delete("/api/portfolio/holding/{symbol}")
def delete_holding(symbol: str, demo_mode: bool | None = Query(default=None)) -> dict[str, Any]:
    db.delete_portfolio_holding(symbol)
    return get_portfolio(demo_mode=_get_demo_mode(demo_mode))


@app.get("/api/journal")
def get_journal() -> dict[str, Any]:
    analytics = trading_journal.get_journal_analytics()
    df = analytics["df"]
    cum_curve: list[dict[str, Any]] = []
    if isinstance(df, pd.DataFrame) and not df.empty:
        closed = df[df["status"] == "CLOSED"].sort_values("trade_date")
        running = 0.0
        for idx, (_, row) in enumerate(closed.iterrows(), start=1):
            running += float(row["pnl"] or 0.0)
            cum_curve.append({
                "trade_num": idx,
                "symbol": row["symbol"],
                "date": row["trade_date"],
                "cumulative_pnl": round(running, 2),
                "trade_pnl": round(float(row["pnl"] or 0.0), 2),
            })

    return {
        "entries": _df_records(df),
        "cumulative_curve": cum_curve,
        "total_trades": int(analytics["total_trades"]),
        "closed_trades": int(analytics["closed_trades"]),
        "open_trades": int(analytics["open_trades"]),
        "winning_trades": int(analytics["winning_trades"]),
        "losing_trades": int(analytics["losing_trades"]),
        "win_rate_pct": _clean_val(analytics["win_rate_pct"]),
        "total_pnl": _clean_val(analytics["total_pnl"]),
        "avg_pnl": _clean_val(analytics["avg_pnl"]),
        "avg_win": _clean_val(analytics["avg_win"]),
        "avg_loss": _clean_val(analytics["avg_loss"]),
        "profit_factor": _clean_val(analytics["profit_factor"]),
        "trades_without_sl": int(analytics["trades_without_sl"]),
    }


@app.post("/api/journal")
def create_journal_entry(req: JournalCreateRequest) -> dict[str, Any]:
    norm = market_data.normalize_indian_symbol(req.symbol)
    comp = market_data.get_company_name(norm)
    try:
        trading_journal.record_trade(
            symbol=norm,
            company_name=comp,
            side=req.side,
            entry_price=req.entry_price,
            exit_price=req.exit_price if (req.exit_price and req.exit_price > 0) else None,
            quantity=req.quantity,
            stop_loss=req.stop_loss if (req.stop_loss and req.stop_loss > 0) else None,
            target_price=req.target_price if (req.target_price and req.target_price > 0) else None,
            trade_date=req.trade_date,
            exit_date=req.exit_date if (req.exit_price and req.exit_price > 0) else None,
            strategy=req.strategy,
            notes=req.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return get_journal()


@app.delete("/api/journal/{entry_id}")
def delete_journal_entry(entry_id: int) -> dict[str, Any]:
    trading_journal.remove_trade(entry_id)
    return get_journal()


@app.post("/api/journal/ai-review")
def ai_review_journal() -> dict[str, Any]:
    analytics = trading_journal.get_journal_analytics()
    entries = db.get_journal_entries()
    res = ai_engine.review_journal_with_ai(
        analytics=analytics,
        entries=entries,
        api_key_override=_openai_override(),
    )
    return res


@app.get("/api/backtest/strategies")
def get_backtest_strategies() -> dict[str, Any]:
    return {"strategies": backtesting.AVAILABLE_STRATEGIES}


@app.post("/api/backtest/run")
def run_backtest_endpoint(req: BacktestRequest, demo_mode: bool | None = Query(default=None)) -> dict[str, Any]:
    demo = _get_demo_mode(demo_mode)
    norm_sym = market_data.normalize_indian_symbol(req.symbol)
    if req.start_date >= req.end_date:
        raise HTTPException(status_code=400, detail="Start Date must be earlier than End Date.")

    hist = market_data.get_stock_history_range(
        symbol=norm_sym,
        start_date=req.start_date,
        end_date=req.end_date,
        demo_mode=demo,
    )
    df = hist.get("df", pd.DataFrame())
    if hist.get("error") or df.empty:
        return {
            "is_valid": False,
            "error_message": hist.get("error") or "No historical bars found for selected range.",
            "source": hist.get("source", "Unavailable"),
            "data_timestamp": hist.get("data_timestamp", "N/A"),
            "is_demo": demo,
        }

    bt = backtesting.run_backtest(
        df=df,
        symbol=norm_sym,
        strategy_name=req.strategy_name,
        initial_capital=req.initial_capital,
        cost_per_side_pct=req.cost_per_side_pct / 100.0,
    )
    if not bt.is_valid:
        return {
            "is_valid": False,
            "error_message": bt.error_message,
            "source": hist.get("source", "Unavailable"),
            "data_timestamp": hist.get("data_timestamp", "N/A"),
            "is_demo": demo,
        }

    eq_df = bt.equity_curve
    strat_eq = eq_df["Strategy Equity"]
    strat_dd = ((strat_eq / strat_eq.cummax()) - 1.0) * 100.0
    bh_eq = eq_df["Buy & Hold Benchmark"]
    bh_dd = ((bh_eq / bh_eq.cummax()) - 1.0) * 100.0

    equity_series = [
        {
            "date": pd.Timestamp(idx).strftime("%Y-%m-%d"),
            "strategy_equity": round(float(strat_eq.loc[idx]), 2),
            "benchmark_equity": round(float(bh_eq.loc[idx]), 2),
            "strategy_dd": round(float(strat_dd.loc[idx]), 2),
            "benchmark_dd": round(float(bh_dd.loc[idx]), 2),
        }
        for idx in eq_df.index
    ]

    signals_list: list[dict[str, Any]] = []
    if bt.signals_df is not None and not bt.signals_df.empty:
        for _, r in bt.signals_df.iterrows():
            signals_list.append({
                "date": pd.Timestamp(r["Date"]).strftime("%Y-%m-%d"),
                "action": str(r["Action"]),
                "price": round(float(r["Price"]), 2),
            })

    price_series = [
        {
            "date": pd.Timestamp(idx).strftime("%Y-%m-%d"),
            "close": round(float(row["Close"]), 2),
        }
        for idx, row in df.iterrows()
    ]

    return {
        "is_valid": True,
        "error_message": "",
        "symbol": bt.symbol,
        "strategy_name": bt.strategy_name,
        "start_date": bt.start_date,
        "end_date": bt.end_date,
        "initial_capital": _clean_val(bt.initial_capital),
        "final_capital": _clean_val(bt.final_capital),
        "strategy_return_pct": _clean_val(bt.strategy_return_pct),
        "benchmark_return_pct": _clean_val(bt.benchmark_return_pct),
        "alpha_pct": _clean_val(bt.alpha_pct),
        "max_drawdown_pct": _clean_val(bt.max_drawdown_pct),
        "benchmark_max_drawdown_pct": _clean_val(bt.benchmark_max_drawdown_pct),
        "total_trades": int(bt.total_trades),
        "winning_trades": int(bt.winning_trades),
        "losing_trades": int(bt.losing_trades),
        "win_rate_pct": _clean_val(bt.win_rate_pct),
        "equity_series": equity_series,
        "price_series": price_series,
        "signals": signals_list,
        "trades_log": bt.trades_log,
        "disclaimer": bt.disclaimer,
        "source": hist.get("source", "Unavailable"),
        "data_timestamp": hist.get("data_timestamp", "N/A"),
        "is_demo": demo,
    }


# ---------------------------------------------------------------------------
# Endpoints: Price Alerts & AI Assistant
# ---------------------------------------------------------------------------

@app.get("/api/alerts")
def list_alerts() -> dict[str, Any]:
    return {
        "alerts": db.get_alerts(active_only=False),
        "conditions": alerts_mod.CONDITION_LABELS,
    }


@app.post("/api/alerts")
def create_alert_endpoint(req: AlertCreateRequest) -> dict[str, Any]:
    try:
        aid = alerts_mod.create_alert(req.symbol, req.condition_type, req.threshold_value, req.notes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": aid, **list_alerts()}


@app.post("/api/alerts/evaluate")
def evaluate_alerts_endpoint(demo_mode: bool | None = Query(default=None)) -> dict[str, Any]:
    res = alerts_mod.evaluate_active_alerts(demo_mode=_get_demo_mode(demo_mode))
    return {
        **res,
        "conditions": alerts_mod.CONDITION_LABELS,
    }


@app.post("/api/alerts/{alert_id}/reset")
def reset_alert_endpoint(alert_id: int) -> dict[str, Any]:
    db.reset_alert(alert_id)
    return list_alerts()


@app.delete("/api/alerts/{alert_id}")
def delete_alert_endpoint(alert_id: int) -> dict[str, Any]:
    db.delete_alert(alert_id)
    return list_alerts()


# ---------------------------------------------------------------------------
# Endpoints: TradeMind AI Copilot (User-Isolated Conversations & Tool Calling)
# ---------------------------------------------------------------------------

@app.get("/api/copilot/status")
def copilot_status(current_user: dict[str, Any] = Depends(auth.get_current_user)) -> dict[str, Any]:
    return copilot_engine.get_copilot_status(
        gemini_key_override=_gemini_override(),
        openai_key_override=_openai_override(),
    )


@app.get("/api/copilot/conversations")
def list_copilot_conversations(current_user: dict[str, Any] = Depends(auth.get_current_user)) -> dict[str, Any]:
    uid = int(current_user["id"])
    convs = db.list_ai_conversations(uid)
    return {"conversations": convs}


@app.post("/api/copilot/conversations")
def create_copilot_conversation(
    req: ConversationCreateRequest,
    current_user: dict[str, Any] = Depends(auth.get_current_user),
) -> dict[str, Any]:
    uid = int(current_user["id"])
    mode = req.mode if req.mode in ("chat", "research") else "chat"
    conv = db.create_ai_conversation(uid, title=req.title or "New Chat", mode=mode)
    return {"conversation": conv, "conversations": db.list_ai_conversations(uid)}


@app.patch("/api/copilot/conversations/{conv_id}")
def rename_copilot_conversation(
    conv_id: int,
    req: ConversationRenameRequest,
    current_user: dict[str, Any] = Depends(auth.get_current_user),
) -> dict[str, Any]:
    uid = int(current_user["id"])
    clean_title = req.title.strip()
    if not clean_title:
        raise HTTPException(status_code=400, detail="Conversation title cannot be empty.")
    updated = db.rename_ai_conversation(uid, conv_id, clean_title[:120])
    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found or access denied.")
    return {"conversation": updated, "conversations": db.list_ai_conversations(uid)}


@app.delete("/api/copilot/conversations/{conv_id}")
def delete_copilot_conversation(
    conv_id: int,
    current_user: dict[str, Any] = Depends(auth.get_current_user),
) -> dict[str, Any]:
    uid = int(current_user["id"])
    ok = db.delete_ai_conversation(uid, conv_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Conversation not found or access denied.")
    return {"deleted": True, "conversations": db.list_ai_conversations(uid)}


@app.get("/api/copilot/conversations/{conv_id}/messages")
def get_copilot_messages(
    conv_id: int,
    current_user: dict[str, Any] = Depends(auth.get_current_user),
) -> dict[str, Any]:
    uid = int(current_user["id"])
    try:
        conv = db.get_ai_conversation(uid, conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found or access denied.")
        msgs = db.get_ai_messages(uid, conv_id, limit=200)
        return {"conversation": conv, "messages": msgs}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.delete("/api/copilot/conversations/{conv_id}/messages")
def clear_copilot_messages(
    conv_id: int,
    current_user: dict[str, Any] = Depends(auth.get_current_user),
) -> dict[str, Any]:
    uid = int(current_user["id"])
    try:
        db.clear_ai_conversation_messages(uid, conv_id)
        return {"messages": []}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/copilot/conversations/{conv_id}/chat")
def send_copilot_message(
    conv_id: int,
    req: ChatRequest,
    demo_mode: bool | None = Query(default=None),
    current_user: dict[str, Any] = Depends(auth.get_current_user),
) -> dict[str, Any]:
    uid = int(current_user["id"])
    prompt = req.message.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    conv = db.get_ai_conversation(uid, conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found or access denied.")

    prior_msgs = db.get_ai_messages(uid, conv_id, limit=30)
    db.append_ai_message(uid, conv_id, "user", prompt)

    # Auto-rename fresh conversations from first user message
    if conv.get("title", "").lower() in ("new chat", "new copilot session", ""):
        auto_title = prompt[:48].strip() + ("..." if len(prompt) > 48 else "")
        conv = db.rename_ai_conversation(uid, conv_id, auto_title) or conv

    effective_demo = _get_demo_mode(demo_mode, user=current_user)
    res = copilot_engine.run_copilot_chat(
        user_query=prompt,
        chat_history=prior_msgs,
        demo_mode=effective_demo,
        gemini_key_override=_gemini_override(),
        openai_key_override=_openai_override(),
        news_key_override=_news_override(),
    )

    saved_assistant = db.append_ai_message(
        user_id=uid,
        conversation_id=conv_id,
        role="assistant",
        content=res["reply"],
        tool_calls=res.get("tool_calls", []),
        sources=res.get("sources", []),
    )

    return {
        "ok": bool(res.get("ok")),
        "error_code": res.get("error_code"),
        "provider": res.get("provider"),
        "model": res.get("model"),
        "message": saved_assistant,
        "messages": db.get_ai_messages(uid, conv_id, limit=200),
        "conversation": db.get_ai_conversation(uid, conv_id),
        "conversations": db.list_ai_conversations(uid),
    }


@app.post("/api/copilot/conversations/{conv_id}/regenerate")
def regenerate_copilot_message(
    conv_id: int,
    demo_mode: bool | None = Query(default=None),
    current_user: dict[str, Any] = Depends(auth.get_current_user),
) -> dict[str, Any]:
    uid = int(current_user["id"])
    try:
        last_prompt = db.get_last_user_message_and_trim_tail(uid, conv_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not last_prompt:
        raise HTTPException(status_code=400, detail="No user message found to regenerate.")

    history_all = db.get_ai_messages(uid, conv_id, limit=30)
    # Exclude the last user message itself from prior history passed to run_copilot_chat
    prior_history = history_all[:-1] if history_all else []
    effective_demo = _get_demo_mode(demo_mode, user=current_user)

    res = copilot_engine.run_copilot_chat(
        user_query=last_prompt,
        chat_history=prior_history,
        demo_mode=effective_demo,
        gemini_key_override=_gemini_override(),
        openai_key_override=_openai_override(),
        news_key_override=_news_override(),
    )

    saved_assistant = db.append_ai_message(
        user_id=uid,
        conversation_id=conv_id,
        role="assistant",
        content=res["reply"],
        tool_calls=res.get("tool_calls", []),
        sources=res.get("sources", []),
    )
    return {
        "ok": bool(res.get("ok")),
        "error_code": res.get("error_code"),
        "provider": res.get("provider"),
        "model": res.get("model"),
        "message": saved_assistant,
        "messages": db.get_ai_messages(uid, conv_id, limit=200),
        "conversation": db.get_ai_conversation(uid, conv_id),
    }


# Legacy single-session assistant endpoints (also user-isolated when logged in)
@app.get("/api/assistant/history")
def get_chat_history(current_user: dict[str, Any] | None = Depends(auth.get_optional_user)) -> dict[str, Any]:
    uid = int(current_user["id"]) if current_user else db.LEGACY_SYSTEM_USER_ID
    return {"messages": db.get_chat_history("default", limit=50, user_id=uid)}


@app.post("/api/assistant/chat")
def post_chat(
    req: ChatRequest,
    demo_mode: bool | None = Query(default=None),
    current_user: dict[str, Any] | None = Depends(auth.get_optional_user),
) -> dict[str, Any]:
    prompt = req.message.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    uid = int(current_user["id"]) if current_user else db.LEGACY_SYSTEM_USER_ID
    history = db.get_chat_history("default", limit=40, user_id=uid)
    db.append_chat_message("user", prompt, session_id="default", user_id=uid)

    res = copilot_engine.run_copilot_chat(
        user_query=prompt,
        chat_history=history,
        demo_mode=_get_demo_mode(demo_mode, user=current_user),
        gemini_key_override=_gemini_override(),
        openai_key_override=_openai_override(),
        news_key_override=_news_override(),
    )
    db.append_chat_message("assistant", res["reply"], session_id="default", user_id=uid)
    return {
        "reply": res["reply"],
        "used_openai": res.get("provider") == "openai",
        "provider": res.get("provider"),
        "tool_calls": res.get("tool_calls", []),
        "context_preview": "",
        "messages": db.get_chat_history("default", limit=50, user_id=uid),
    }


@app.delete("/api/assistant/history")
def clear_chat_history(current_user: dict[str, Any] | None = Depends(auth.get_optional_user)) -> dict[str, Any]:
    uid = int(current_user["id"]) if current_user else db.LEGACY_SYSTEM_USER_ID
    db.clear_chat_history("default", user_id=uid)
    return {"messages": []}



# ---------------------------------------------------------------------------
# Serve Compiled React Frontend (frontend/dist)
# ---------------------------------------------------------------------------

FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(
            str(FRONTEND_DIST / "index.html"),
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )
