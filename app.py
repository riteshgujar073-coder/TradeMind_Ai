"""
TradeMind AI — Intelligent Indian Stock Market Analysis Agent
Main Streamlit Application with 13 functional modules & institutional terminal UI.
Run locally via: streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import sys
import time
from datetime import date, timedelta
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parent / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ai_engine
import alerts as alerts_mod
import backtesting
import charts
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
    INDICATIVE_LOT_SIZES,
    THEME,
    TIMEFRAME_CONFIG,
    get_api_status_summary,
)

# ---------------------------------------------------------------------------
# Page Config & Initialization
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=f"{APP_NAME} — Intelligent Stock Market Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

db.init_db()


def _load_css() -> None:
    css_path = BASE_DIR / "assets" / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_load_css()

# Session Defaults
if "demo_mode" not in st.session_state:
    st.session_state["demo_mode"] = db.get_setting("demo_mode", "false") == "true"
if "selected_symbol" not in st.session_state:
    st.session_state["selected_symbol"] = "RELIANCE.NS"
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Dashboard"
if "session_openai_key" not in st.session_state:
    st.session_state["session_openai_key"] = ""
if "session_news_key" not in st.session_state:
    st.session_state["session_news_key"] = ""


def _demo_mode() -> bool:
    return bool(st.session_state.get("demo_mode", False))


def _openai_key_override() -> str | None:
    k = st.session_state.get("session_openai_key", "").strip()
    return k or None


def _news_key_override() -> str | None:
    k = st.session_state.get("session_news_key", "").strip()
    return k or None


def _navigate_to(page: str, symbol: str | None = None) -> None:
    if symbol:
        st.session_state["selected_symbol"] = symbol
    st.session_state["active_page"] = page
    st.rerun()


def _format_inr(val: float | int | None, decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"₹{val:,.{decimals}f}"


def _format_mcap_inr(val: float | int | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    crores = float(val) / 1e7
    if crores >= 100000:
        return f"₹{crores / 100000:,.2f} Lakh Cr"
    return f"₹{crores:,.0f} Cr"


def _logo_data_uri() -> str:
    logo_file = BASE_DIR / "assets" / "logo.svg"
    if not logo_file.exists():
        return ""
    b64 = base64.b64encode(logo_file.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


# ---------------------------------------------------------------------------
# Reusable Institutional UI Components
# ---------------------------------------------------------------------------

def _render_page_hero(eyebrow: str, title: str, subtitle: str, right_badge: str = "") -> None:
    badge_html = f"<div>{right_badge}</div>" if right_badge else ""
    st.markdown(
        f"""
        <div class="tm-page-hero">
            <div>
                <div class="tm-eyebrow">{html.escape(eyebrow)}</div>
                <h1 class="tm-hero-title">{html.escape(title)}</h1>
                <div class="tm-hero-sub">{html.escape(subtitle)}</div>
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_section_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<span class="tm-section-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f"""
        <div class="tm-section-hdr">
            <span class="tm-section-title">{html.escape(title)}</span>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(
    title: str,
    value: str,
    delta_text: str = "",
    delta_tone: str = "neu",
    footer: str = "",
    accent: str = "",
    range_html: str = "",
    tag: str = "",
) -> None:
    accent_cls = f"accent-{accent}" if accent in {"green", "red", "amber"} else ""
    tag_html = f'<span class="tm-muted" style="font-size:0.68rem;">{html.escape(tag)}</span>' if tag else ""
    delta_cls = {"pos": "tm-delta-pos", "neg": "tm-delta-neg", "neu": "tm-delta-neu"}.get(delta_tone, "tm-delta-neu")
    delta_html = f'<div class="tm-card-sub"><span class="tm-delta-pill {delta_cls}">{html.escape(delta_text)}</span></div>' if delta_text else ""
    footer_html = f'<div class="tm-muted" style="margin-top:6px;">{html.escape(footer)}</div>' if footer else ""
    st.markdown(
        f"""
        <div class="tm-card {accent_cls}">
            <div class="tm-card-title"><span>{html.escape(title)}</span>{tag_html}</div>
            <div class="tm-card-value">{html.escape(value)}</div>
            {delta_html}
            {range_html}
            {footer_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _range_bar_html(low: float | None, high: float | None, current: float | None, low_lbl: str = "L", high_lbl: str = "H") -> str:
    if low is None or high is None or current is None or high <= low:
        return ""
    pct = max(0.0, min(100.0, ((current - low) / (high - low)) * 100.0))
    return (
        f'<div class="tm-range-wrap">'
        f'<div class="tm-range-labels"><span>{low_lbl}: {low:,.1f}</span><span>{high_lbl}: {high:,.1f}</span></div>'
        f'<div class="tm-range-track">'
        f'<div class="tm-range-fill" style="width:{pct:.1f}%;"></div>'
        f'<div class="tm-range-dot" style="left:{pct:.1f}%;"></div>'
        f'</div></div>'
    )


def _render_provenance_bar(source: str, data_timestamp: str, fetched_at: str, is_demo: bool) -> None:
    if is_demo:
        st.markdown(
            f"""
            <div class="tm-demo-banner">
                ⚠️ DEMO SAMPLE MODE ACTIVE — Displayed prices are simulated sample data, NOT real market data.
                Disable Demo Mode in <b>Settings</b> to fetch real Yahoo Finance market data.
                <span style="float:right;font-weight:400;">Generated: {html.escape(fetched_at)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="tm-provenance-bar">
                <div>
                    <b>Source:</b> {html.escape(source)} &nbsp;•&nbsp;
                    <b>Market Close / Bar:</b> {html.escape(data_timestamp)} &nbsp;•&nbsp;
                    <b>Fetched:</b> {html.escape(fetched_at)}
                </div>
                <span class="tm-badge tm-badge-blue">Delayed / EOD Feed</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_stock_selector(key_prefix: str, default_symbol: str = "RELIANCE.NS", include_indices: bool = True) -> str:
    """Reusable stock/index search & select widget."""
    col_q, col_sel = st.columns([1.2, 2])
    with col_q:
        query = st.text_input(
            "Search by Company or Ticker",
            value="",
            placeholder="e.g. Reliance, TCS, HDFCBANK, NIFTY...",
            key=f"{key_prefix}_search",
        )
    matches = market_data.search_stocks(query, limit=25)
    if not include_indices:
        matches = [m for m in matches if not m["symbol"].startswith("^")]
    if not matches:
        matches = market_data.search_stocks("", limit=25)

    options = [m["symbol"] for m in matches]
    labels = {m["symbol"]: f"{m['name']} ({m['symbol']}) — {m['sector']}" for m in matches}

    default_idx = options.index(default_symbol) if default_symbol in options else 0

    with col_sel:
        selected = st.selectbox(
            "Select Stock / Index",
            options=options,
            index=default_idx,
            format_func=lambda s: labels.get(s, s),
            key=f"{key_prefix}_select",
        )
    return selected


# ---------------------------------------------------------------------------
# Sidebar Navigation (Grouped Terminal Menu with Material Icons)
# ---------------------------------------------------------------------------

NAV_GROUPS = [
    (
        "MARKET INTELLIGENCE",
        [
            ("Dashboard", ":material/space_dashboard:", "Dashboard"),
            ("Live Market", ":material/monitoring:", "Live Market"),
            ("Stock Analysis", ":material/candlestick_chart:", "Stock Analysis"),
            ("AI Trading Signals", ":material/bolt:", "AI Trading Signals"),
            ("Stock Screener", ":material/filter_alt:", "Stock Screener"),
            ("Market News", ":material/newspaper:", "Market News"),
        ],
    ),
    (
        "EXECUTION & RISK",
        [
            ("Risk Manager", ":material/shield:", "Risk Manager"),
            ("Portfolio", ":material/account_balance_wallet:", "Portfolio"),
            ("Trading Journal", ":material/menu_book:", "Trading Journal"),
            ("Backtesting", ":material/science:", "Backtesting"),
            ("Price Alerts", ":material/notifications_active:", "Price Alerts"),
        ],
    ),
    (
        "INTELLIGENCE & SYSTEM",
        [
            ("AI Assistant", ":material/smart_toy:", "AI Assistant"),
            ("Settings", ":material/tune:", "Settings"),
        ],
    ),
]

mkt_status = market_data.get_market_status()
status_val = mkt_status["status"]
badge_cls = "tm-badge-green" if status_val == "OPEN" else ("tm-badge-amber" if status_val == "PRE-OPEN" else "tm-badge-red")

with st.sidebar:
    logo_uri = _logo_data_uri()
    logo_img = f'<img src="{logo_uri}" width="40" height="40" style="border-radius:10px;" />' if logo_uri else ""
    st.markdown(
        f"""
        <div class="tm-sidebar-brand">
            {logo_img}
            <div>
                <div class="tm-sidebar-title">{html.escape(APP_NAME)}</div>
                <div class="tm-sidebar-sub">v{html.escape(APP_VERSION)} • NSE / BSE Terminal</div>
            </div>
        </div>
        <div class="tm-status-card">
            <span class="tm-badge {badge_cls}"><span class="tm-pulse-dot"></span>Market: {html.escape(status_val)}</span>
            <div class="tm-muted" style="margin-top:8px;font-family:'JetBrains Mono',monospace;font-size:0.74rem;">{html.escape(mkt_status['ist_now'])}</div>
            <div class="tm-muted" style="font-size:0.73rem;margin-top:2px;">{html.escape(mkt_status['reason'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if _demo_mode():
        st.warning("DEMO SAMPLE MODE ON", icon="⚠️")

    active_page = st.session_state["active_page"]
    active_alerts_cnt = len(db.get_alerts(active_only=True))

    for group_title, items in NAV_GROUPS:
        st.markdown(f'<div class="tm-nav-group">{group_title}</div>', unsafe_allow_html=True)
        for page_key, icon_name, label in items:
            disp_label = f"{label} ({active_alerts_cnt})" if page_key == "Price Alerts" and active_alerts_cnt > 0 else label
            is_current = active_page == page_key
            if st.button(
                disp_label,
                key=f"nav_{page_key}",
                icon=icon_name,
                type="primary" if is_current else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = page_key
                st.rerun()

    st.markdown("---")
    api_status = get_api_status_summary()
    openai_ok = api_status["openai_configured"] or bool(_openai_key_override())
    engine_badge = '<span class="tm-badge tm-badge-green">AI: OpenAI Live</span>' if openai_ok else '<span class="tm-badge tm-badge-amber">AI: Rule Engine</span>'
    st.markdown(
        f"""
        <div class="tm-status-card" style="margin-top:4px;">
            <div style="margin-bottom:6px;">{engine_badge}</div>
            <div class="tm-muted" style="font-size:0.73rem;">Feed: Yahoo Finance (Delayed/EOD)</div>
            <div class="tm-muted" style="font-size:0.72rem;margin-top:2px;">Active Stock: <b>{html.escape(st.session_state['selected_symbol'])}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# PAGE 1: DASHBOARD
# ===========================================================================

def render_dashboard() -> None:
    hdr_l, hdr_r = st.columns([4.4, 1.1])
    with hdr_l:
        _render_page_hero(
            "INDIAN EQUITIES COMMAND CENTER",
            "TradeMind AI — Market Dashboard",
            APP_TAGLINE,
        )
    with hdr_r:
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        if st.button("Refresh Data", icon=":material/refresh:", type="primary", width="stretch"):
            market_data.clear_market_cache()
            st.rerun()
        if st.button("AI Assistant", icon=":material/smart_toy:", width="stretch"):
            _navigate_to("AI Assistant")

    demo = _demo_mode()
    idx_res = market_data.get_indices_overview(demo_mode=demo)
    movers_res = market_data.get_market_movers(demo_mode=demo)
    indices = idx_res["indices"]

    nifty_meta = indices.get("NIFTY 50", {})
    _render_provenance_bar(
        source=nifty_meta.get("source") or movers_res.get("source", "Yahoo Finance (yfinance)"),
        data_timestamp=nifty_meta.get("data_timestamp") or movers_res.get("data_timestamp", "N/A"),
        fetched_at=idx_res["fetched_at"],
        is_demo=demo,
    )

    if idx_res["errors"]:
        st.warning("Some index feeds reported issues: " + " | ".join(idx_res["errors"]))

    # Top 5 Hero Cards (Indices + Market Breadth)
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, idx_name in zip([c1, c2, c3, c4], ["NIFTY 50", "BANK NIFTY", "SENSEX", "INDIA VIX"]):
        item = indices.get(idx_name, {})
        price = item.get("price")
        chg = item.get("change")
        pct = item.get("change_pct")
        with col:
            if price is not None:
                is_pos = (chg or 0) >= 0
                tone = "pos" if is_pos else "neg"
                accent = "green" if is_pos else "red"
                arrow = "▲" if is_pos else "▼"
                rng = _range_bar_html(item.get("low"), item.get("high"), price, "L", "H")
                _render_kpi_card(
                    title=idx_name,
                    tag=item.get("exchange", ""),
                    value=f"{price:,.2f}",
                    delta_text=f"{arrow} {chg:+,.2f} ({pct:+.2f}%)",
                    delta_tone=tone,
                    accent=accent,
                    range_html=rng,
                )
            else:
                _render_kpi_card(title=idx_name, value="Unavailable", footer="No market data")

    with c5:
        trend = movers_res.get("market_trend", "Unavailable")
        adv = movers_res.get("advances", 0)
        dec = movers_res.get("declines", 0)
        total_b = max(1, adv + dec)
        adv_pct = (adv / total_b) * 100.0
        dec_pct = 100.0 - adv_pct
        t_tone = "pos" if trend == "Bullish" else ("neg" if trend == "Bearish" else "neu")
        t_acc = "green" if trend == "Bullish" else ("red" if trend == "Bearish" else "amber")
        breadth_bar = (
            f'<div class="tm-breadth-bar">'
            f'<div class="tm-breadth-adv" style="width:{adv_pct:.1f}%;"></div>'
            f'<div class="tm-breadth-dec" style="width:{dec_pct:.1f}%;"></div>'
            f'</div>'
            f'<div class="tm-range-labels"><span class="tm-pos">{adv} Adv</span><span class="tm-neg">{dec} Dec</span></div>'
        )
        _render_kpi_card(
            title="Market Breadth",
            tag=mkt_status["status"],
            value=trend,
            delta_text=f"{movers_res.get('avg_change_pct', 0):+.2f}% avg move",
            delta_tone=t_tone,
            accent=t_acc,
            range_html=breadth_bar,
        )

    # Market Pulse Strip
    nifty_pct = nifty_meta.get("change_pct")
    bank_pct = indices.get("BANK NIFTY", {}).get("change_pct")
    sensex_pct = indices.get("SENSEX", {}).get("change_pct")
    summary_parts = []
    if nifty_pct is not None:
        summary_parts.append(f"NIFTY 50 <b>{nifty_pct:+.2f}%</b>")
    if bank_pct is not None:
        summary_parts.append(f"BANK NIFTY <b>{bank_pct:+.2f}%</b>")
    if sensex_pct is not None:
        summary_parts.append(f"SENSEX <b>{sensex_pct:+.2f}%</b>")
    if not movers_res.get("error"):
        summary_parts.append(
            f"Tracked NIFTY Breadth: <span class='tm-pos'><b>{movers_res['advances']} Advancing</b></span> vs "
            f"<span class='tm-neg'><b>{movers_res['declines']} Declining</b></span> "
            f"(Bias: <b>{movers_res['market_trend']}</b>)"
        )
    if summary_parts:
        st.markdown(
            f'<div class="tm-pulse-banner">📡 <b>Session Pulse:</b> &nbsp;{" &nbsp;•&nbsp; ".join(summary_parts)}</div>',
            unsafe_allow_html=True,
        )

    # Interactive Index / Stock Chart & Daily Movers
    chart_col, perf_col = st.columns([1.65, 1])
    with chart_col:
        with st.container(border=True):
            ctrl1, ctrl2 = st.columns([1.2, 1.3])
            with ctrl1:
                dash_sym = st.selectbox(
                    "Chart Symbol",
                    options=["^NSEI", "^NSEBANK", "^BSESN", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"],
                    format_func=lambda s: f"{market_data.get_company_name(s)} ({s})",
                )
            with ctrl2:
                tf_opts = ["1 Month", "3 Months", "6 Months", "1 Year"]
                dash_tf = st.pills("Timeframe", tf_opts, default="3 Months", key="dash_tf_pills") or "3 Months"

            hist = market_data.get_stock_history(dash_sym, timeframe=dash_tf, demo_mode=demo)
            if hist["error"] or hist["df"].empty:
                st.error(hist["error"] or "Chart data unavailable.")
            else:
                ind_df = technical_analysis.add_all_indicators(hist["df"])
                fig = charts.build_candlestick_chart(
                    ind_df,
                    title=f"{market_data.get_company_name(dash_sym)} ({dash_sym}) — {dash_tf}",
                    overlays=["EMA_20", "EMA_50"],
                    show_volume=not dash_sym.startswith("^"),
                    show_rsi=False,
                    show_macd=False,
                )
                st.plotly_chart(fig, width="stretch")

    with perf_col:
        with st.container(border=True):
            if not movers_res.get("error") and not movers_res["rows_df"].empty:
                fig_bar = charts.build_daily_movers_bar(movers_res["rows_df"])
                st.plotly_chart(fig_bar, width="stretch")
            else:
                st.warning(movers_res.get("error", "Daily movers chart unavailable."))

    # Top Gainers, Top Losers, Most Active
    if not movers_res.get("error"):
        _render_section_header("Market Leaders & Turnover", "Latest available NSE snapshot")
        t1, t2, t3 = st.tabs(["🟢 Top Gainers", "🔴 Top Losers", "🔥 Most Active (By Turnover)"])
        cols_show = ["Symbol", "Company", "Last Price (₹)", "Change (₹)", "Change (%)", "Volume"]
        movers_col_cfg = {
            "Last Price (₹)": st.column_config.NumberColumn("Last Price", format="₹%.2f"),
            "Change (₹)": st.column_config.NumberColumn("Change", format="₹%+.2f"),
            "Change (%)": st.column_config.NumberColumn("Change %", format="%+.2f%%"),
            "Volume": st.column_config.NumberColumn("Volume", format="compact"),
            "Turnover Est (₹ Cr)": st.column_config.NumberColumn("Est. Turnover", format="₹%.1f Cr"),
        }
        with t1:
            st.dataframe(movers_res["top_gainers"][cols_show], width="stretch", hide_index=True, column_config=movers_col_cfg)
        with t2:
            st.dataframe(movers_res["top_losers"][cols_show], width="stretch", hide_index=True, column_config=movers_col_cfg)
        with t3:
            if movers_res["most_active"].empty:
                st.info("Volume data unavailable for current selection.")
            else:
                st.dataframe(
                    movers_res["most_active"][["Symbol", "Company", "Last Price (₹)", "Change (%)", "Volume", "Turnover Est (₹ Cr)"]],
                    width="stretch",
                    hide_index=True,
                    column_config=movers_col_cfg,
                )


# ===========================================================================
# PAGE 2: LIVE MARKET
# ===========================================================================

def render_live_market() -> None:
    _render_page_hero(
        "NSE & BSE MONITOR",
        "Market Monitor & Sector Pulse",
        "Tracks latest available quotes, market breadth, and sector performance (Yahoo Finance delayed/EOD feed).",
        right_badge=f'<span class="tm-badge {badge_cls}"><span class="tm-pulse-dot"></span>Session: {html.escape(status_val)}</span>',
    )

    demo = _demo_mode()
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.1, 1.3, 1.2])
        with c1:
            if st.button("Refresh Quotes Now", icon=":material/refresh:", type="primary", width="stretch"):
                market_data.clear_market_cache()
                st.rerun()
        with c2:
            auto_poll = st.toggle("Auto-refresh polling", value=False)
        with c3:
            poll_sec = st.selectbox("Interval (seconds)", [30, 60, 120], index=1, disabled=not auto_poll, label_visibility="collapsed")

    movers = market_data.get_market_movers(demo_mode=demo)
    _render_provenance_bar(
        source=movers.get("source", "Yahoo Finance (yfinance)"),
        data_timestamp=movers.get("data_timestamp", "N/A"),
        fetched_at=movers.get("fetched_at", "N/A"),
        is_demo=demo,
    )

    if movers.get("error"):
        st.error(movers["error"])
        return

    df = movers["rows_df"].copy()
    adv = int(movers["advances"])
    dec = int(movers["declines"])
    total_cnt = max(1, len(df))
    adv_pct = (adv / total_cnt) * 100.0
    trend = movers["market_trend"]
    avg_chg = movers.get("avg_change_pct", 0.0)

    # Rich KPI Strip
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        s_acc = "green" if status_val == "OPEN" else ("amber" if status_val == "PRE-OPEN" else "red")
        _render_kpi_card("Market Session", status_val, delta_text=mkt_status["ist_now"], delta_tone="neu", accent=s_acc, footer=mkt_status["reason"])
    with b2:
        _render_kpi_card("Advancing Stocks", str(adv), delta_text=f"{adv_pct:.1f}% of universe", delta_tone="pos", accent="green", footer=f"Out of {total_cnt} tracked equities")
    with b3:
        _render_kpi_card("Declining Stocks", str(dec), delta_text=f"{100.0 - adv_pct:.1f}% of universe", delta_tone="neg", accent="red", footer=f"Flat: {max(0, total_cnt - adv - dec)}")
    with b4:
        t_tone = "pos" if trend == "Bullish" else ("neg" if trend == "Bearish" else "neu")
        t_acc = "green" if trend == "Bullish" else ("red" if trend == "Bearish" else "amber")
        breadth_html = (
            f'<div class="tm-breadth-bar">'
            f'<div class="tm-breadth-adv" style="width:{adv_pct:.1f}%;"></div>'
            f'<div class="tm-breadth-dec" style="width:{100.0 - adv_pct:.1f}%;"></div>'
            f'</div>'
        )
        _render_kpi_card("Overall Breadth Trend", trend, delta_text=f"{avg_chg:+.2f}% avg move", delta_tone=t_tone, accent=t_acc, range_html=breadth_html)

    # Sector Performance Snapshot (Chart + Table Side-by-Side)
    sector_df = (
        df.groupby("Sector", as_index=False)
        .agg(
            Stocks=("Symbol", "count"),
            Avg_Change_Pct=("Change (%)", "mean"),
            Advancers=("Change (%)", lambda s: int((s > 0).sum())),
        )
        .sort_values("Avg_Change_Pct", ascending=False)
    )
    sector_df["Avg_Change_Pct"] = sector_df["Avg_Change_Pct"].round(2)
    sector_df["Advance Ratio (%)"] = ((sector_df["Advancers"] / sector_df["Stocks"]) * 100.0).round(0)
    sector_df.columns = ["Sector", "Tracked Stocks", "Avg Change (%)", "Advancers", "Advance Ratio (%)"]

    _render_section_header("Sector Performance Snapshot", "Cross-sector momentum & advance ratio")
    sc1, sc2 = st.columns([1.15, 1])
    with sc1:
        with st.container(border=True):
            st.plotly_chart(charts.build_sector_performance_chart(sector_df), width="stretch")
    with sc2:
        with st.container(border=True):
            st.dataframe(
                sector_df,
                width="stretch",
                hide_index=True,
                height=min(460, 42 * len(sector_df) + 45),
                column_config={
                    "Avg Change (%)": st.column_config.NumberColumn("Avg Change %", format="%+.2f%%"),
                    "Advance Ratio (%)": st.column_config.ProgressColumn("Breadth", min_value=0, max_value=100, format="%.0f%%"),
                },
            )

    # Full Searchable Quotes Table + Quick Inspect Action
    _render_section_header("NSE Equity Watchlist", "Filter by ticker, company, or sector and jump straight to technicals")
    f1, f2, f3 = st.columns([1.8, 1.2, 1.3])
    with f1:
        q_filter = st.text_input("Filter Watchlist", "", placeholder="Type symbol or company name...")
    with f2:
        sec_filter = st.selectbox("Filter by Sector", ["All"] + sorted(df["Sector"].unique().tolist()))
    with f3:
        sort_mode = st.selectbox("Sort By", ["Change (%) High→Low", "Change (%) Low→High", "Turnover High→Low"])

    view_df = df.copy()
    if q_filter.strip():
        ql = q_filter.strip().lower()
        view_df = view_df[
            view_df["Symbol"].str.lower().str.contains(ql) | view_df["Company"].str.lower().str.contains(ql)
        ]
    if sec_filter != "All":
        view_df = view_df[view_df["Sector"] == sec_filter]

    if sort_mode == "Change (%) High→Low":
        view_df = view_df.sort_values("Change (%)", ascending=False)
    elif sort_mode == "Change (%) Low→High":
        view_df = view_df.sort_values("Change (%)", ascending=True)
    else:
        view_df = view_df.sort_values("Turnover Est (₹ Cr)", ascending=False)

    st.dataframe(
        view_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Last Price (₹)": st.column_config.NumberColumn("Last Price", format="₹%.2f"),
            "Change (₹)": st.column_config.NumberColumn("Change", format="₹%+.2f"),
            "Change (%)": st.column_config.NumberColumn("Change %", format="%+.2f%%"),
            "Volume": st.column_config.NumberColumn("Volume", format="compact"),
            "Turnover Est (₹ Cr)": st.column_config.NumberColumn("Est. Turnover", format="₹%.1f Cr"),
        },
    )

    if not view_df.empty:
        qa1, qa2, qa3 = st.columns([2, 1, 1])
        with qa1:
            jump_sym = st.selectbox("Quick Action on Stock", view_df["Symbol"].tolist(), label_visibility="collapsed")
        with qa2:
            if st.button("Open Chart Analysis", icon=":material/candlestick_chart:", width="stretch"):
                _navigate_to("Stock Analysis", jump_sym)
        with qa3:
            if st.button("Generate AI Signal", icon=":material/bolt:", type="primary", width="stretch"):
                _navigate_to("AI Trading Signals", jump_sym)

    if auto_poll:
        st.info(f"Auto-refresh enabled: next poll in {poll_sec} seconds (fetches latest available Yahoo Finance snapshot).")
        time.sleep(poll_sec)
        market_data.clear_market_cache()
        st.rerun()


# ===========================================================================
# PAGE 3: STOCK ANALYSIS
# ===========================================================================

def render_stock_analysis() -> None:
    _render_page_hero(
        "TECHNICAL & FUNDAMENTAL WORKBENCH",
        "Stock Search & Technical Analysis",
        "Multi-pane interactive candlesticks, moving averages, Bollinger Bands, VWAP, RSI, MACD, and Support/Resistance levels.",
    )
    demo = _demo_mode()

    with st.container(border=True):
        symbol = _render_stock_selector("analysis", default_symbol=st.session_state["selected_symbol"])
        st.session_state["selected_symbol"] = symbol

        tf_col, ov_col = st.columns([1.2, 2.2])
        with tf_col:
            tf_keys = list(TIMEFRAME_CONFIG.keys())
            timeframe = st.pills("Timeframe", tf_keys, default="1 Year", key="ana_tf_pills") or "1 Year"
        with ov_col:
            overlays = st.multiselect(
                "Chart Overlays",
                options=["EMA_20", "EMA_50", "EMA_200", "SMA_20", "SMA_50", "BB", "VWAP"],
                default=["EMA_20", "EMA_50", "BB", "VWAP"],
                format_func=lambda k: {
                    "EMA_20": "EMA 20",
                    "EMA_50": "EMA 50",
                    "EMA_200": "EMA 200",
                    "SMA_20": "SMA 20",
                    "SMA_50": "SMA 50",
                    "BB": "Bollinger Bands",
                    "VWAP": "VWAP",
                }.get(k, k),
            )

        sub1, sub2, sub3, sub4, sub5 = st.columns([1, 1, 1, 1, 1.1])
        show_sr = sub1.checkbox("Support & Resistance", value=True)
        show_vol = sub2.checkbox("Volume Pane", value=True)
        show_rsi = sub3.checkbox("RSI (14) Pane", value=True)
        show_macd = sub4.checkbox("MACD Pane", value=True)
        if sub5.button("Get AI Signal →", icon=":material/bolt:", type="primary", width="stretch"):
            _navigate_to("AI Trading Signals", symbol)

    quote = market_data.get_stock_quote_and_info(symbol, demo_mode=demo)
    hist = market_data.get_stock_history(symbol, timeframe=timeframe, demo_mode=demo)

    _render_provenance_bar(
        source=hist.get("source", quote.get("source", "Unavailable")),
        data_timestamp=hist.get("data_timestamp", "N/A"),
        fetched_at=hist.get("fetched_at", "N/A"),
        is_demo=demo,
    )

    if hist.get("error") or hist["df"].empty:
        st.error(hist.get("error") or f"No market data available for {symbol}.")
        return

    # Stock Header KPI Strip
    price = quote.get("latest_price")
    chg = quote.get("change")
    pct = quote.get("change_pct")
    is_pos = (chg or 0) >= 0

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        _render_kpi_card(
            title=quote["company_name"][:24],
            tag=symbol,
            value=_format_inr(price),
            delta_text=f"{'▲' if is_pos else '▼'} {chg:+,.2f} ({pct:+.2f}%)" if chg is not None else "N/A",
            delta_tone="pos" if is_pos else "neg",
            accent="green" if is_pos else "red",
        )
    with m2:
        _render_kpi_card(
            title="Trading Volume",
            value=f"{quote['volume']:,}" if quote.get("volume") else "N/A",
            footer=f"Exchange: {quote.get('exchange', 'NSE')}",
        )
    with m3:
        w_low = quote.get("week_52_low")
        w_high = quote.get("week_52_high")
        rng_52 = _range_bar_html(w_low, w_high, price, "52L", "52H")
        _render_kpi_card(
            title="52-Week Range",
            value=_format_inr(w_high),
            footer=f"52W Low: {_format_inr(w_low)}",
            range_html=rng_52,
        )
    with m4:
        _render_kpi_card(
            title="Market Cap",
            value=_format_mcap_inr(quote.get("market_cap")),
            footer=f"Currency: {quote.get('currency', 'INR')}",
        )
    with m5:
        _render_kpi_card(
            title="P/E Ratio",
            value=f"{quote.get('pe_ratio') or 'N/A'}",
            footer=str(quote.get("sector", "N/A"))[:28],
        )

    with st.expander("🏢 Company Profile & Fundamentals", expanded=False):
        st.write(f"**Exchange:** {quote.get('exchange')} | **Currency:** {quote.get('currency')} | **Sector:** {quote.get('sector')} | **Industry:** {quote.get('industry')}")
        st.write(quote.get("summary", "No profile summary available."))

    # Technical Calculations & Chart
    df_ind = technical_analysis.add_all_indicators(hist["df"])
    summary = technical_analysis.analyze_technicals(hist["df"])

    with st.container(border=True):
        fig = charts.build_candlestick_chart(
            df_ind,
            title=f"{quote['company_name']} ({symbol}) — {TIMEFRAME_CONFIG[timeframe]['label']}",
            overlays=overlays,
            support_levels=summary.support_levels if show_sr else [],
            resistance_levels=summary.resistance_levels if show_sr else [],
            show_volume=show_vol,
            show_rsi=show_rsi,
            show_macd=show_macd,
        )
        st.plotly_chart(fig, width="stretch")

    # Multi-Indicator Summary Strip
    _render_section_header("Multi-Indicator Technical Diagnosis", "Rule-based technical posture")
    t1, t2, t3, t4, t5 = st.columns(5)
    t_tone = "pos" if "Bull" in summary.trend else ("neg" if "Bear" in summary.trend else "neu")
    with t1:
        _render_kpi_card("Overall Trend", summary.trend, delta_text=summary.momentum, delta_tone=t_tone)
    with t2:
        r_tone = "neg" if "Overbought" in summary.rsi_condition else ("pos" if "Oversold" in summary.rsi_condition else "neu")
        _render_kpi_card("RSI (14)", f"{summary.rsi_value or 'N/A'}", delta_text=summary.rsi_condition, delta_tone=r_tone)
    with t3:
        m_tone = "pos" if "Bull" in summary.macd_signal else ("neg" if "Bear" in summary.macd_signal else "neu")
        _render_kpi_card("MACD Status", summary.macd_signal, delta_text=summary.momentum, delta_tone=m_tone)
    with t4:
        _render_kpi_card("VWAP State", summary.vwap_state, footer=summary.volume_state)
    with t5:
        _render_kpi_card("Breakout Posture", summary.breakout_status)

    # 2-Column Plain-Language Indicator Grid
    _render_section_header("Plain-Language Indicator Breakdown")
    obs_cols = st.columns(2)
    for idx, obs in enumerate(summary.observations):
        status_txt = str(obs["status"])
        b_cls = (
            "tm-badge-green" if any(w in status_txt.lower() for w in ["bull", "above", "oversold", "support", "high", "up"])
            else ("tm-badge-red" if any(w in status_txt.lower() for w in ["bear", "below", "overbought", "resist", "down"]) else "tm-badge-blue")
        )
        with obs_cols[idx % 2]:
            st.markdown(
                f"""
                <div class="tm-card">
                    <div class="tm-card-title">
                        <span>{html.escape(obs['indicator'])}</span>
                        <span class="tm-badge {b_cls}">{html.escape(status_txt)}</span>
                    </div>
                    <div style="font-size:0.9rem;color:#E2E8F0;line-height:1.45;">{html.escape(obs['explanation'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ===========================================================================
# PAGE 4: AI TRADING SIGNALS
# ===========================================================================

def render_ai_signals() -> None:
    _render_page_hero(
        "QUANT + LLM SIGNAL ENGINE",
        "AI Buy / Sell Signal Generator",
        "Deterministic multi-indicator technical scoring paired with structured plain-language AI commentary.",
    )

    demo = _demo_mode()
    with st.container(border=True):
        symbol = _render_stock_selector("signal", default_symbol=st.session_state["selected_symbol"], include_indices=True)
        st.session_state["selected_symbol"] = symbol

        c1, c2, c3 = st.columns([1.4, 1.3, 1])
        with c1:
            tf = st.pills("Analysis Timeframe", ["3 Months", "6 Months", "1 Year"], default="6 Months", key="sig_tf_pills") or "6 Months"
        with c2:
            run_ai_explain = st.toggle("Include AI Plain-Language Explanation", value=True)
        with c3:
            if st.button("Open Chart Workbench", icon=":material/candlestick_chart:", width="stretch"):
                _navigate_to("Stock Analysis", symbol)

    quote = market_data.get_stock_quote_and_info(symbol, demo_mode=demo)
    hist = market_data.get_stock_history(symbol, timeframe=tf, demo_mode=demo)

    _render_provenance_bar(
        source=hist.get("source", "Unavailable"),
        data_timestamp=hist.get("data_timestamp", "N/A"),
        fetched_at=hist.get("fetched_at", "N/A"),
        is_demo=demo,
    )

    if hist.get("error") or hist["df"].empty:
        st.error(hist.get("error") or "Insufficient market data to generate a signal.")
        return

    sig = signal_generator.generate_signal(
        df=hist["df"],
        symbol=symbol,
        company_name=quote["company_name"],
        timeframe=f"{tf} (Daily Bars)",
    )

    if not sig.data_sufficient:
        st.warning(f"Signal Status: **{sig.signal}** — {sig.reasons[0]}")
        st.markdown(f'<div class="tm-disclaimer">{html.escape(sig.disclaimer)}</div>', unsafe_allow_html=True)
        return

    sig_color = "#10B981" if sig.signal == "BUY" else ("#EF4444" if sig.signal == "SELL" else "#F59E0B")
    sig_badge = "tm-badge-green" if sig.signal == "BUY" else ("tm-badge-red" if sig.signal == "SELL" else "tm-badge-amber")

    # Hero Signal + Radial Confidence Gauge
    hero_l, hero_r = st.columns([1.8, 1])
    with hero_l:
        st.markdown(
            f"""
            <div class="tm-signal-box" style="border-left: 5px solid {sig_color}; height:100%;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                    <span class="tm-muted">{html.escape(sig.company_name)} ({html.escape(sig.symbol)}) • {html.escape(sig.timeframe)}</span>
                    <span class="tm-badge {sig_badge}">{html.escape(sig.signal)} BIAS</span>
                </div>
                <div style="display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;">
                    <h2 style="margin:4px 0;color:{sig_color};font-size:2rem;font-weight:800;">SIGNAL: {html.escape(sig.signal)}</h2>
                    <span style="font-family:'JetBrains Mono',monospace;font-size:1.15rem;color:#E2E8F0;">Last: {_format_inr(sig.current_price)}</span>
                </div>
                <div class="tm-ladder-grid" style="margin-top:14px;">
                    <div class="tm-ladder-node">
                        <div class="tm-muted" style="font-size:0.7rem;">STOP LOSS</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-weight:700;color:#F87171;">{_format_inr(sig.stop_loss)}</div>
                    </div>
                    <div class="tm-ladder-node">
                        <div class="tm-muted" style="font-size:0.7rem;">ENTRY ZONE</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-weight:700;color:#60A5FA;">{html.escape(sig.entry_zone)}</div>
                    </div>
                    <div class="tm-ladder-node">
                        <div class="tm-muted" style="font-size:0.7rem;">TARGET 1</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-weight:700;color:#34D399;">{_format_inr(sig.target_1)}</div>
                    </div>
                    <div class="tm-ladder-node">
                        <div class="tm-muted" style="font-size:0.7rem;">TARGET 2 / R:R</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-weight:700;color:#10B981;">{_format_inr(sig.target_2)} ({f'1:{sig.risk_reward_ratio}' if sig.risk_reward_ratio else 'N/A'})</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hero_r:
        with st.container(border=True):
            st.plotly_chart(charts.build_confidence_gauge(sig.confidence_score, sig.signal), width="stretch")

    # Factual Breakdown vs AI Narrative
    col_fact, col_ai = st.columns([1.05, 1.2])
    with col_fact:
        with st.container(border=True):
            st.subheader("📌 Factual Indicator Rules")
            st.caption("Deterministic rules computed directly from OHLCV price & volume.")
            for r in sig.reasons:
                st.markdown(f"- {r}")
            st.plotly_chart(charts.build_signal_breakdown_chart(sig.score_breakdown), width="stretch")

    with col_ai:
        with st.container(border=True):
            st.subheader("🤖 AI Analytical Commentary")
            st.caption("Plain-language synthesis clearly separated from deterministic signal math.")
            if run_ai_explain and sig.technical_summary is not None:
                with st.spinner("Synthesizing multi-indicator explanation..."):
                    ai_res = ai_engine.explain_signal_with_ai(
                        quote=quote,
                        tech=sig.technical_summary,
                        signal=sig,
                        api_key_override=_openai_key_override(),
                    )
                st.markdown(ai_res["text"])
            else:
                st.info("Enable 'Include AI Plain-Language Explanation' to generate narrative commentary.")

    st.markdown(f'<div class="tm-disclaimer">⚖️ {html.escape(sig.disclaimer)}</div>', unsafe_allow_html=True)


# ===========================================================================
# PAGE 5: MARKET NEWS
# ===========================================================================

def render_market_news() -> None:
    _render_page_hero(
        "FINANCIAL NEWSWIRE & SENTIMENT",
        "AI Market News & Sentiment Analyzer",
        "Aggregates verified financial headlines from NewsAPI or public financial RSS feeds with automated sentiment scoring.",
    )

    presets = [
        "Indian stock market NIFTY SENSEX",
        "Reliance Industries",
        "TCS Tata Consultancy Services",
        "HDFC Bank",
        "Infosys",
        "ICICI Bank",
        "State Bank of India",
        "Bharti Airtel",
    ]

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.5, 1.5, 0.9, 0.9, 1.1])
        with c1:
            preset = st.selectbox("Quick Topic / Company", ["Custom Query"] + presets, index=1)
        with c2:
            custom_q = st.text_input("Search Company or Topic", value="" if preset != "Custom Query" else "NIFTY 50")
        with c3:
            category = st.selectbox("Category", ["Market", "Company"])
        with c4:
            sent_filter = st.selectbox("Sentiment", ["All", "Positive", "Negative", "Neutral"])
        with c5:
            st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if st.button("Fetch Headlines", icon=":material/download:", type="primary", width="stretch"):
                news_analyzer._NEWS_CACHE.clear()

    topic = custom_q.strip() if (preset == "Custom Query" or custom_q.strip()) else preset

    with st.spinner(f"Fetching real headlines for '{topic}'..."):
        news_res = news_analyzer.fetch_financial_news(
            company_or_topic=topic,
            category=category,
            news_api_key_override=_news_key_override(),
        )

    st.caption(f"**Provider:** {news_res['provider']} • **Fetched:** {news_res['fetched_at']}")

    if news_res.get("error"):
        st.error(news_res["error"])
        st.info("Tip: Configure `NEWS_API_KEY` in `.env` or Settings, and verify your internet connection.")
        return

    articles = news_res["articles"]
    counts = news_res["counts"]

    # Sentiment KPIs + Donut Chart
    left_kpi, right_donut = st.columns([1.8, 1])
    with left_kpi:
        k1, k2 = st.columns(2)
        k3, k4 = st.columns(2)
        with k1:
            _render_kpi_card("Total Headlines", str(len(articles)), footer=f"Topic: {topic[:26]}")
        with k2:
            _render_kpi_card("Positive Sentiment", str(counts["Positive"]), delta_text="Bullish headlines", delta_tone="pos", accent="green")
        with k3:
            _render_kpi_card("Negative Sentiment", str(counts["Negative"]), delta_text="Risk / Bearish", delta_tone="neg", accent="red")
        with k4:
            _render_kpi_card("Neutral Sentiment", str(counts["Neutral"]), delta_text="Informational", delta_tone="neu", accent="amber")
    with right_donut:
        with st.container(border=True):
            st.plotly_chart(charts.build_news_sentiment_chart(counts), width="stretch")

    with st.expander("🤖 AI News Impact Synthesis", expanded=True):
        synth = ai_engine.synthesize_news_with_ai(
            articles=articles,
            topic=topic,
            api_key_override=_openai_key_override(),
        )
        st.markdown(synth["text"])

    filtered_articles = [a for a in articles if sent_filter == "All" or a["sentiment"] == sent_filter]
    _render_section_header(f"Headlines ({len(filtered_articles)})", "Click source links to verify original reporting")

    cols = st.columns(2)
    for idx, art in enumerate(filtered_articles):
        s = art["sentiment"]
        b_cls = "tm-badge-green" if s == "Positive" else ("tm-badge-red" if s == "Negative" else "tm-badge-amber")
        border_accent = "#10B981" if s == "Positive" else ("#EF4444" if s == "Negative" else "#F59E0B")
        link_html = (
            f'<a href="{html.escape(art["url"])}" target="_blank" style="color:#60A5FA;font-size:0.82rem;font-weight:600;text-decoration:none;">Read Original Source ↗</a>'
            if art.get("url") else ""
        )
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="tm-news-card" style="border-left:4px solid {border_accent};">
                    <div>
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
                            <span class="tm-badge {b_cls}">{html.escape(s)}</span>
                            <span class="tm-muted" style="font-size:0.74rem;">{html.escape(art['source'])} • {html.escape(art['published_at'])}</span>
                        </div>
                        <div style="font-size:0.98rem;font-weight:700;color:#F8FAFC;line-height:1.35;margin-bottom:8px;">{html.escape(art['title'])}</div>
                        <div style="font-size:0.83rem;color:#CBD5E1;line-height:1.4;margin-bottom:8px;"><b>Impact:</b> {html.escape(art['possible_impact'])}</div>
                    </div>
                    <div>{link_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ===========================================================================
# PAGE 6: STOCK SCREENER
# ===========================================================================

def render_stock_screener() -> None:
    hdr_l, hdr_r = st.columns([4.4, 1.1])
    with hdr_l:
        _render_page_hero(
            "MULTI-FACTOR NSE SCANNER",
            "Technical Stock Screener",
            "Scan the curated NSE equity universe using RSI, EMA trends, MACD crossovers, volume surges, and momentum.",
        )
    with hdr_r:
        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
        if st.button("Refresh Universe", icon=":material/refresh:", type="primary", width="stretch"):
            stock_screener._SCREENER_CACHE.clear()
            st.rerun()

    demo = _demo_mode()
    with st.spinner("Scanning NSE stock universe..."):
        scr = stock_screener.fetch_screener_universe(demo_mode=demo)

    _render_provenance_bar(
        source=scr.get("source", "Unavailable"),
        data_timestamp=scr.get("data_timestamp", "N/A"),
        fetched_at=scr.get("fetched_at", "N/A"),
        is_demo=demo,
    )

    if scr.get("error") or scr["df"].empty:
        st.error(scr.get("error") or "Screener data unavailable.")
        return

    df_all = scr["df"]
    available_filters = [
        "RSI below 30 (Oversold)",
        "RSI above 70 (Overbought)",
        "Price above EMA 50",
        "Price below EMA 50",
        "Bullish MACD crossover",
        "Bearish MACD crossover",
        "High trading volume",
        "Positive price momentum",
    ]

    presets = {
        "Trend + Momentum": ["Price above EMA 50", "Positive price momentum"],
        "Oversold Bounce": ["RSI below 30 (Oversold)"],
        "MACD Bullish": ["Bullish MACD crossover", "Price above EMA 50"],
        "Volume Breakout": ["High trading volume", "Positive price momentum"],
    }

    with st.container(border=True):
        preset_choice = st.pills("Quick Scan Presets", list(presets.keys()), default="Trend + Momentum", key="scr_preset")
        default_filters = presets.get(preset_choice, ["Price above EMA 50", "Positive price momentum"])

        f1, f2, f3, f4 = st.columns([2.2, 1, 1, 0.9])
        with f1:
            chosen = st.multiselect("Active Technical Filters", options=available_filters, default=default_filters)
        with f2:
            sector = st.selectbox("Sector", ["All"] + sorted(df_all["Sector"].unique().tolist()))
        with f3:
            match_mode = st.radio("Match Rule", ["ALL Filters", "ANY Filter"], horizontal=True)
        with f4:
            vol_thresh = st.number_input("High Vol >= (x avg)", min_value=1.1, max_value=5.0, value=1.5, step=0.1)

    matched = stock_screener.filter_screener_df(
        df_all,
        selected_filters=chosen,
        match_all=(match_mode == "ALL Filters"),
        sector=sector,
        vol_threshold=vol_thresh,
    )

    # Summary Strip
    s1, s2, s3 = st.columns(3)
    with s1:
        _render_kpi_card("Scanned Universe", str(len(df_all)), footer="NSE tracked equities")
    with s2:
        _render_kpi_card("Matched Stocks", str(len(matched)), delta_text=f"{(len(matched) / max(1, len(df_all))) * 100:.1f}% pass rate", delta_tone="pos" if not matched.empty else "neu", accent="green" if not matched.empty else "amber")
    with s3:
        _render_kpi_card("Match Logic", match_mode, footer=f"{len(chosen)} active filter(s)")

    if not matched.empty:
        display_cols = [
            "Symbol", "Company", "Sector", "Price (₹)", "1D Change (%)", "5D Momentum (%)",
            "RSI (14)", "EMA 20 (₹)", "EMA 50 (₹)", "Bullish MACD Cross", "Bearish MACD Cross", "Vol Ratio",
        ]
        st.dataframe(
            matched[display_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "Price (₹)": st.column_config.NumberColumn("Price", format="₹%.2f"),
                "1D Change (%)": st.column_config.NumberColumn("1D %", format="%+.2f%%"),
                "5D Momentum (%)": st.column_config.NumberColumn("5D %", format="%+.2f%%"),
                "RSI (14)": st.column_config.ProgressColumn("RSI (14)", min_value=0, max_value=100, format="%.1f"),
                "EMA 20 (₹)": st.column_config.NumberColumn("EMA 20", format="₹%.2f"),
                "EMA 50 (₹)": st.column_config.NumberColumn("EMA 50", format="₹%.2f"),
                "Vol Ratio": st.column_config.NumberColumn("Vol Ratio", format="%.2fx"),
            },
        )

        with st.container(border=True):
            qa1, qa2, qa3 = st.columns([2, 1, 1])
            with qa1:
                inspect_sym = st.selectbox("Inspect Matched Stock", matched["Symbol"].tolist(), label_visibility="collapsed")
            with qa2:
                if st.button("Open Chart Workbench", icon=":material/candlestick_chart:", width="stretch"):
                    _navigate_to("Stock Analysis", inspect_sym)
            with qa3:
                if st.button("Open AI Signal View", icon=":material/bolt:", type="primary", width="stretch"):
                    _navigate_to("AI Trading Signals", inspect_sym)
    else:
        st.info("No stocks matched all active criteria. Try switching to 'ANY Filter' or choosing another preset.")


# ===========================================================================
# PAGE 7: RISK MANAGER
# ===========================================================================

def render_risk_manager() -> None:
    _render_page_hero(
        "CAPITAL PRESERVATION ENGINE",
        "AI Risk Management & Position Sizing",
        "Size trades strictly by stop-loss distance, lot constraints, daily loss budgets, and Indian statutory/brokerage charges.",
    )

    demo = _demo_mode()
    default_cap = float(db.get_setting("default_capital", "5000") or 5000)
    default_risk = float(db.get_setting("default_risk_pct", "1.0") or 1.0)

    with st.expander("📥 Auto-fill Entry, Stop-Loss & Target from a Stock Quote", expanded=False):
        r_sym = _render_stock_selector("risk_lookup", default_symbol=st.session_state["selected_symbol"])
        if st.button("Load Latest Price into Calculator", icon=":material/download:"):
            q = market_data.get_stock_quote_and_info(r_sym, demo_mode=demo)
            if q.get("latest_price"):
                st.session_state["rm_entry_price"] = float(q["latest_price"])
                st.session_state["rm_sl_price"] = round(float(q["latest_price"]) * 0.97, 2)
                st.session_state["rm_target_price"] = round(float(q["latest_price"]) * 1.06, 2)
                st.success(f"Loaded {r_sym} latest price: ₹{q['latest_price']:,.2f}")
            else:
                st.error("Unable to fetch latest price for that ticker.")

    left_panel, right_panel = st.columns([1.05, 1.3])
    with left_panel:
        with st.container(border=True):
            _render_section_header("Trade & Capital Parameters")
            capital = st.number_input("Total Trading Capital (₹)", min_value=100.0, value=default_cap, step=500.0)
            p1, p2 = st.columns(2)
            risk_pct = p1.number_input("Risk Per Trade (%)", min_value=0.1, max_value=20.0, value=default_risk, step=0.25)
            daily_loss_pct = p2.number_input("Daily Loss Limit (%)", min_value=0.5, max_value=25.0, value=3.0, step=0.5)

            side = st.segmented_control("Trade Direction", ["LONG", "SHORT"], default="LONG") or "LONG"

            entry_default = float(st.session_state.get("rm_entry_price", 250.0))
            sl_default = float(st.session_state.get("rm_sl_price", 245.0))
            tgt_default = float(st.session_state.get("rm_target_price", 265.0))

            pr1, pr2, pr3 = st.columns(3)
            entry_price = pr1.number_input("Entry (₹)", min_value=0.05, value=entry_default, step=1.0)
            stop_loss = pr2.number_input("Stop-Loss (₹)", min_value=0.05, value=sl_default, step=1.0)
            target_price = pr3.number_input("Target (₹)", min_value=0.0, value=tgt_default, step=1.0)

            segment = st.selectbox("Market Segment", ["Equity Delivery (CNC)", "Equity Intraday (MIS)"])
            lot_preset = st.selectbox("Lot Size Mode", list(INDICATIVE_LOT_SIZES.keys()))
            if lot_preset == "Custom Lot Size":
                lot_size = int(st.number_input("Custom Lot Size", min_value=1, value=1, step=1))
            else:
                lot_size = INDICATIVE_LOT_SIZES[lot_preset]
            allow_leverage = st.toggle("Allow Intraday Leverage (>100% capital utilization)", value=False)

    res = risk_manager.calculate_position_risk(
        capital=capital,
        risk_pct=risk_pct,
        entry_price=entry_price,
        stop_loss_price=stop_loss,
        target_price=target_price if target_price > 0 else None,
        side=side,
        lot_size=lot_size,
        daily_loss_limit_pct=daily_loss_pct,
        trade_segment=segment,
        allow_leverage=allow_leverage,
    )

    with right_panel:
        if not res.is_valid:
            st.error(res.error_message)
            return

        # Hero Sizing Blueprint
        st.markdown(
            f"""
            <div class="tm-signal-box" style="border-left:5px solid #3B82F6;">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">
                    <div>
                        <div class="tm-muted">RECOMMENDED POSITION SIZE ({html.escape(side)})</div>
                        <h2 style="margin:4px 0;color:#F8FAFC;font-family:'JetBrains Mono',monospace;">{res.recommended_quantity} units <span style="font-size:1rem;color:#60A5FA;">({res.recommended_lots} lots × {res.lot_size})</span></h2>
                    </div>
                    <div style="text-align:right;">
                        <div class="tm-muted">Position Value</div>
                        <div style="font-size:1.35rem;font-weight:700;font-family:'JetBrains Mono',monospace;color:#34D399;">{_format_inr(res.position_value)}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        r1, r2, r3 = st.columns(3)
        with r1:
            _render_kpi_card("Max Risk Budget", _format_inr(res.max_risk_amount), delta_text=f"{res.risk_pct:.2f}% of capital", delta_tone="neu")
        with r2:
            _render_kpi_card("Actual Trade Risk", _format_inr(res.actual_risk_amount), delta_text=f"{res.actual_risk_pct:.2f}% of capital", delta_tone="neg", accent="red")
        with r3:
            rr_val = f"1 : {res.risk_reward_ratio}" if res.risk_reward_ratio else "N/A"
            rr_tone = "pos" if (res.risk_reward_ratio or 0) >= 2.0 else "neu"
            _render_kpi_card("Risk : Reward", rr_val, delta_text=f"Risk/Sh: {_format_inr(res.risk_per_share)}", delta_tone=rr_tone)

        r4, r5, r6 = st.columns(3)
        with r4:
            _render_kpi_card("Capital Utilized", f"{res.capital_utilization_pct:.1f}%", footer=segment[:22])
        with r5:
            _render_kpi_card("Daily Loss Limit", _format_inr(res.daily_loss_limit_amount), footer=f"~{res.max_trades_before_daily_limit} max losing trades/day")
        with r6:
            _render_kpi_card(
                "Projected Net Profit",
                _format_inr(res.potential_profit_net),
                footer=f"Charges: {_format_inr(res.estimated_charges)}",
                accent="green" if (res.potential_profit_net or 0) > 0 else "",
            )

        with st.container(border=True):
            st.plotly_chart(
                charts.build_risk_reward_chart(res.actual_risk_amount, res.potential_profit_net, res.estimated_charges),
                width="stretch",
            )

        if res.warnings:
            for w in res.warnings:
                st.warning(f"⚠️ {w}")
        else:
            st.success("✅ Position sizing and risk parameters pass all core capital-preservation checks.")


# ===========================================================================
# PAGE 8: PORTFOLIO
# ===========================================================================

def render_portfolio() -> None:
    _render_page_hero(
        "HOLDINGS & P&L TRACKER",
        "Personal Investment Portfolio",
        "Local SQLite-backed portfolio ledger with live Yahoo Finance delayed/EOD valuation and allocation breakdown.",
    )

    demo = _demo_mode()
    eval_res = portfolio_mod.evaluate_portfolio(demo_mode=demo)
    holdings_df = eval_res["holdings_df"]

    # Top KPI Strip
    if not holdings_df.empty:
        pnl = eval_res["total_unrealized_pnl"]
        ret = eval_res["total_return_pct"]
        is_pos = pnl >= 0
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            _render_kpi_card("Total Invested", _format_inr(eval_res["total_invested"]))
        with m2:
            _render_kpi_card("Current Value", _format_inr(eval_res["total_current_value"]), accent="green" if is_pos else "red")
        with m3:
            _render_kpi_card("Unrealized P&L", _format_inr(pnl), delta_text=f"{ret:+.2f}%", delta_tone="pos" if is_pos else "neg", accent="green" if is_pos else "red")
        with m4:
            _render_kpi_card("Active Holdings", str(len(holdings_df)), footer=f"Priced: {eval_res['priced_count']}/{len(holdings_df)}")

        if eval_res["missing_prices"]:
            st.warning("Could not fetch latest prices for: " + ", ".join(eval_res["missing_prices"]))

    tab_hold, tab_add, tab_tx = st.tabs(["📊 Holdings & Allocation", "➕ Record Transaction", "📜 Transaction History"])

    with tab_hold:
        if holdings_df.empty:
            st.info("Your portfolio is currently empty. Switch to the **Record Transaction** tab to add your first holding.")
        else:
            st.dataframe(
                holdings_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Avg Buy (₹)": st.column_config.NumberColumn("Avg Buy", format="₹%.2f"),
                    "Latest Price (₹)": st.column_config.NumberColumn("Latest Price", format="₹%.2f"),
                    "Invested (₹)": st.column_config.NumberColumn("Invested", format="₹%.2f"),
                    "Current Value (₹)": st.column_config.NumberColumn("Current Value", format="₹%.2f"),
                    "Unrealized P&L (₹)": st.column_config.NumberColumn("Unrealized P&L", format="₹%+.2f"),
                    "Return (%)": st.column_config.NumberColumn("Return %", format="%+.2f%%"),
                },
            )

            ch1, ch2 = st.columns(2)
            with ch1:
                with st.container(border=True):
                    st.plotly_chart(charts.build_portfolio_allocation_chart(holdings_df), width="stretch")
            with ch2:
                with st.container(border=True):
                    bar_colors = [THEME["green"] if v >= 0 else THEME["red"] for v in holdings_df["Unrealized P&L (₹)"]]
                    fig_pnl = go.Figure(
                        go.Bar(
                            x=holdings_df["Symbol"].str.replace(".NS", "", regex=False),
                            y=holdings_df["Unrealized P&L (₹)"],
                            marker_color=bar_colors,
                            text=[f"{v:+.2f}%" for v in holdings_df["Return (%)"]],
                            textposition="outside",
                            cliponaxis=False,
                        )
                    )
                    fig_pnl = charts._base_layout(fig_pnl, "Stock-wise Unrealized P&L (₹)", height=360)
                    st.plotly_chart(fig_pnl, width="stretch")

            with st.expander("🗑️ Remove Holding Entry"):
                del_sym = st.selectbox("Select Holding to Delete", holdings_df["Symbol"].tolist())
                if st.button("Delete Selected Holding", icon=":material/delete:"):
                    db.delete_portfolio_holding(del_sym)
                    st.success(f"Removed {del_sym} from active holdings.")
                    st.rerun()

    with tab_add:
        with st.container(border=True):
            p_sym = _render_stock_selector("port_tx", default_symbol=st.session_state["selected_symbol"], include_indices=False)
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                tx_type = st.selectbox("Action", ["BUY", "SELL"])
            with c2:
                qty = st.number_input("Quantity (Shares)", min_value=0.01, value=10.0, step=1.0)
            with c3:
                q_info = market_data.get_stock_quote_and_info(p_sym, demo_mode=demo)
                default_px = float(q_info.get("latest_price") or 100.0)
                px = st.number_input("Execution Price (₹)", min_value=0.05, value=default_px, step=1.0, key=f"port_px_{p_sym}")
            with c4:
                tx_date = st.date_input("Transaction Date", value=date.today()).strftime("%Y-%m-%d")

            n1, n2 = st.columns([1, 2])
            fees = n1.number_input("Brokerage & Taxes (₹)", min_value=0.0, value=0.0, step=5.0)
            notes = n2.text_input("Notes", placeholder="e.g. Swing entry near EMA 50 support")

            if st.button("Save Transaction to Portfolio", icon=":material/save:", type="primary"):
                try:
                    if tx_type == "BUY":
                        portfolio_mod.add_buy_position(
                            symbol=p_sym,
                            company_name=q_info["company_name"],
                            quantity=qty,
                            price=px,
                            exchange=q_info.get("exchange", "NSE"),
                            fees=fees,
                            tx_date=tx_date,
                            notes=notes,
                        )
                        st.success(f"Recorded BUY of {qty} {p_sym} @ ₹{px:,.2f}")
                    else:
                        portfolio_mod.sell_position(
                            symbol=p_sym,
                            quantity=qty,
                            price=px,
                            fees=fees,
                            tx_date=tx_date,
                            notes=notes,
                        )
                        st.success(f"Recorded SELL of {qty} {p_sym} @ ₹{px:,.2f}")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    with tab_tx:
        txs = db.get_portfolio_transactions()
        if txs:
            st.dataframe(pd.DataFrame(txs), width="stretch", hide_index=True)
        else:
            st.info("No transactions logged yet.")


# ===========================================================================
# PAGE 9: TRADING JOURNAL
# ===========================================================================

def render_trading_journal() -> None:
    _render_page_hero(
        "EXECUTION ANALYTICS & DISCIPLINE",
        "AI Trading Journal",
        "Log every trade, monitor win rate & profit factor, and detect recurring behavioral patterns with AI review.",
    )

    with st.expander("➕ Log New Trade", expanded=False):
        j_sym = _render_stock_selector("journal_add", default_symbol=st.session_state["selected_symbol"], include_indices=False)
        c1, c2, c3, c4 = st.columns(4)
        side = c1.selectbox("Side", ["LONG", "SHORT"], key="j_side")
        entry_px = c2.number_input("Entry Price (₹)", min_value=0.05, value=1000.0, step=1.0, key="j_entry")
        exit_px = c3.number_input("Exit Price (₹, 0 = Still Open)", min_value=0.0, value=1050.0, step=1.0, key="j_exit")
        qty = c4.number_input("Quantity", min_value=0.01, value=10.0, step=1.0, key="j_qty")

        d1, d2, d3, d4 = st.columns(4)
        sl = d1.number_input("Stop-Loss (₹, 0 = None)", min_value=0.0, value=975.0, step=1.0, key="j_sl")
        tgt = d2.number_input("Target (₹, 0 = None)", min_value=0.0, value=1080.0, step=1.0, key="j_tgt")
        t_date = d3.date_input("Trade Entry Date", value=date.today(), key="j_tdate").strftime("%Y-%m-%d")
        e_date = d4.date_input("Exit Date", value=date.today(), key="j_edate").strftime("%Y-%m-%d")

        s1, s2 = st.columns([1, 2])
        strategy = s1.text_input("Strategy Tag", placeholder="e.g. EMA Breakout, RSI Reversal")
        notes = s2.text_input("Trade Notes & Mindset", placeholder="Why did you enter/exit?")

        if st.button("Save Trade to Journal", icon=":material/save:", type="primary"):
            comp = market_data.get_company_name(j_sym)
            trading_journal.record_trade(
                symbol=j_sym,
                company_name=comp,
                side=side,
                entry_price=entry_px,
                exit_price=exit_px if exit_px > 0 else None,
                quantity=qty,
                stop_loss=sl if sl > 0 else None,
                target_price=tgt if tgt > 0 else None,
                trade_date=t_date,
                exit_date=e_date if exit_px > 0 else None,
                strategy=strategy,
                notes=notes,
            )
            st.success(f"Logged {side} trade for {j_sym}.")
            st.rerun()

    analytics = trading_journal.get_journal_analytics()
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        _render_kpi_card("Total Trades", str(analytics["total_trades"]), footer=f"Open: {analytics['open_trades']}")
    with m2:
        _render_kpi_card("Winning", str(analytics["winning_trades"]), accent="green")
    with m3:
        _render_kpi_card("Losing", str(analytics["losing_trades"]), accent="red")
    with m4:
        _render_kpi_card("Win Rate", f"{analytics['win_rate_pct']:.1f}%", delta_tone="pos" if analytics["win_rate_pct"] >= 50 else "neg")
    with m5:
        pnl_v = analytics["total_pnl"]
        _render_kpi_card("Total P&L", _format_inr(pnl_v), accent="green" if pnl_v >= 0 else "red")
    with m6:
        _render_kpi_card("Avg P&L", _format_inr(analytics["avg_pnl"]), footer=f"Profit Factor: {analytics['profit_factor'] or 'N/A'}")

    j_df = analytics["df"]
    if j_df.empty:
        st.info("No trades logged yet. Expand **Log New Trade** above to record your first trade.")
        return

    closed = j_df[j_df["status"] == "CLOSED"].sort_values("trade_date")
    if not closed.empty:
        closed["Cumulative PnL"] = closed["pnl"].astype(float).cumsum()
        ch_l, ch_r = st.columns([1.6, 1])
        with ch_l:
            with st.container(border=True):
                c_end = float(closed["Cumulative PnL"].iloc[-1])
                fig = go.Figure(
                    go.Scatter(
                        x=list(range(1, len(closed) + 1)),
                        y=closed["Cumulative PnL"],
                        mode="lines+markers",
                        line=dict(color=THEME["green"] if c_end >= 0 else THEME["red"], width=2.5),
                        fill="tozeroy",
                        fillcolor="rgba(16, 185, 129, 0.12)" if c_end >= 0 else "rgba(239, 68, 68, 0.12)",
                        text=closed["symbol"] + " (" + closed["trade_date"] + ")",
                    )
                )
                fig.update_xaxes(title_text="Closed Trade #")
                fig.update_yaxes(title_text="Cumulative P&L (₹)")
                fig = charts._base_layout(fig, "Cumulative Realized P&L Curve (₹)", height=320)
                st.plotly_chart(fig, width="stretch")
        with ch_r:
            with st.container(border=True):
                fig_wl = go.Figure(
                    go.Pie(
                        labels=["Winning", "Losing"],
                        values=[analytics["winning_trades"], analytics["losing_trades"]],
                        hole=0.6,
                        marker=dict(colors=[THEME["green"], THEME["red"]], line=dict(color="#070B14", width=2)),
                    )
                )
                fig_wl = charts._base_layout(fig_wl, "Win / Loss Split", height=320)
                st.plotly_chart(fig_wl, width="stretch")

    with st.container(border=True):
        if st.button("🤖 Analyze My Past Trades for Mistakes", icon=":material/psychology:", type="primary"):
            with st.spinner("Reviewing trade history..."):
                entries = db.get_journal_entries()
                ai_rev = ai_engine.review_journal_with_ai(
                    analytics=analytics,
                    entries=entries,
                    api_key_override=_openai_key_override(),
                )
            st.markdown(ai_rev["text"])

    _render_section_header("Trade History Log")
    st.dataframe(j_df, width="stretch", hide_index=True)

    d1, d2 = st.columns([1.2, 3])
    del_id = d1.selectbox("Select Trade ID", j_df["id"].tolist(), label_visibility="collapsed")
    if d2.button("Delete Trade Entry", icon=":material/delete:"):
        trading_journal.remove_trade(int(del_id))
        st.success(f"Deleted trade #{del_id}.")
        st.rerun()


# ===========================================================================
# PAGE 10: BACKTESTING
# ===========================================================================

def render_backtesting() -> None:
    _render_page_hero(
        "STRATEGY SIMULATION LAB",
        "Historical Strategy Backtesting",
        "Simulate rule-based technical strategies on historical NSE bars and benchmark equity, alpha, and drawdown vs Buy & Hold.",
    )

    demo = _demo_mode()
    with st.container(border=True):
        symbol = _render_stock_selector("backtest", default_symbol=st.session_state["selected_symbol"])

        c1, c2, c3, c4 = st.columns([1.6, 1, 1, 1])
        with c1:
            strategy = st.selectbox("Select Strategy", list(backtesting.AVAILABLE_STRATEGIES.keys()))
        with c2:
            start_d = st.date_input("Start Date", value=date.today() - timedelta(days=365))
        with c3:
            end_d = st.date_input("End Date", value=date.today())
        with c4:
            init_cap = st.number_input("Initial Capital (₹)", min_value=1000.0, value=100000.0, step=10000.0)

        s1, s2 = st.columns([2.4, 1])
        with s1:
            cost_pct = st.slider("Assumed Transaction Cost per Side (%)", min_value=0.0, max_value=0.5, value=0.1, step=0.02)
            st.caption(f"**Strategy Logic:** {backtesting.AVAILABLE_STRATEGIES[strategy]}")
        with s2:
            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            run_bt = st.button("Run Backtest", icon=":material/play_arrow:", type="primary", width="stretch")

    if run_bt:
        if start_d >= end_d:
            st.error("Start Date must be earlier than End Date.")
            return

        with st.spinner(f"Fetching historical data and backtesting {strategy} on {symbol}..."):
            hist = market_data.get_stock_history_range(
                symbol=symbol,
                start_date=start_d.strftime("%Y-%m-%d"),
                end_date=end_d.strftime("%Y-%m-%d"),
                demo_mode=demo,
            )
            _render_provenance_bar(
                source=hist.get("source", "Unavailable"),
                data_timestamp=hist.get("data_timestamp", "N/A"),
                fetched_at=hist.get("fetched_at", "N/A"),
                is_demo=demo,
            )

            if hist.get("error") or hist["df"].empty:
                st.error(hist.get("error") or "No historical bars found for selected range.")
                return

            bt = backtesting.run_backtest(
                df=hist["df"],
                symbol=symbol,
                strategy_name=strategy,
                initial_capital=init_cap,
                cost_per_side_pct=cost_pct / 100.0,
            )

        if not bt.is_valid:
            st.error(bt.error_message)
            return

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            _render_kpi_card("Final Strategy Equity", _format_inr(bt.final_capital), delta_text=f"{bt.strategy_return_pct:+.2f}%", delta_tone="pos" if bt.strategy_return_pct >= 0 else "neg", accent="green" if bt.strategy_return_pct >= 0 else "red")
        with k2:
            _render_kpi_card("Buy & Hold Benchmark", f"{bt.benchmark_return_pct:+.2f}%", delta_text=f"Alpha: {bt.alpha_pct:+.2f}%", delta_tone="pos" if bt.alpha_pct >= 0 else "neg")
        with k3:
            _render_kpi_card("Max Drawdown", f"{bt.max_drawdown_pct:.2f}%", footer=f"B&H DD: {bt.benchmark_max_drawdown_pct:.2f}%", accent="red")
        with k4:
            _render_kpi_card("Win Rate", f"{bt.win_rate_pct:.1f}%", footer=f"{bt.winning_trades}W / {bt.losing_trades}L")
        with k5:
            _render_kpi_card("Total Trades", str(bt.total_trades), footer=f"{bt.start_date} → {bt.end_date}")

        with st.container(border=True):
            st.plotly_chart(charts.build_backtest_equity_chart(bt.equity_curve, symbol, strategy), width="stretch")
        with st.container(border=True):
            st.plotly_chart(charts.build_drawdown_chart(bt.equity_curve), width="stretch")
        with st.container(border=True):
            st.plotly_chart(charts.build_backtest_signals_chart(hist["df"], bt.signals_df, symbol), width="stretch")

        if bt.trades_log:
            _render_section_header("Simulated Trades Log")
            st.dataframe(pd.DataFrame(bt.trades_log), width="stretch", hide_index=True)
        else:
            st.info("No entry/exit triggers fired under this strategy and date range.")

        st.markdown(f'<div class="tm-disclaimer">⚠️ {html.escape(bt.disclaimer)}</div>', unsafe_allow_html=True)


# ===========================================================================
# PAGE 11: PRICE ALERTS
# ===========================================================================

def render_price_alerts() -> None:
    _render_page_hero(
        "PRICE & RSI WATCHDOG",
        "Price & Indicator Alert System",
        "Evaluates active price and RSI(14) rules against latest Yahoo Finance delayed/EOD market snapshots.",
    )

    demo = _demo_mode()
    all_alerts = db.get_alerts(active_only=False)
    active_cnt = sum(1 for a in all_alerts if a["is_active"] and not a["triggered"])
    trig_cnt = sum(1 for a in all_alerts if a["triggered"])

    a1, a2, a3 = st.columns(3)
    with a1:
        _render_kpi_card("Total Alerts", str(len(all_alerts)))
    with a2:
        _render_kpi_card("Armed & Active", str(active_cnt), accent="green")
    with a3:
        _render_kpi_card("Triggered", str(trig_cnt), accent="amber" if trig_cnt > 0 else "")

    with st.container(border=True):
        _render_section_header("Create New Alert")
        a_sym = _render_stock_selector("alert_add", default_symbol=st.session_state["selected_symbol"])
        c1, c2, c3, c4 = st.columns([1.4, 1, 1.4, 1])
        with c1:
            cond = st.selectbox(
                "Condition",
                options=list(alerts_mod.CONDITION_LABELS.keys()),
                format_func=lambda k: alerts_mod.CONDITION_LABELS[k],
            )
        with c2:
            default_thr = 70.0 if "RSI" in cond else 1500.0
            threshold = st.number_input("Threshold Value", min_value=0.01, value=default_thr, step=5.0)
        with c3:
            notes = st.text_input("Alert Note", placeholder="e.g. Breakout level watch")
        with c4:
            st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if st.button("Create Alert", icon=":material/add_alert:", type="primary", width="stretch"):
                alerts_mod.create_alert(a_sym, cond, threshold, notes)
                st.success(f"Created alert for {a_sym}: {alerts_mod.CONDITION_LABELS[cond]} {threshold}")
                st.rerun()

    col_chk, col_info = st.columns([1.1, 2.5])
    with col_chk:
        check_now = st.button("Check Active Alerts Now", icon=":material/fact_check:", width="stretch", type="primary")
    with col_info:
        st.caption("Evaluates all active alerts against latest available Yahoo Finance closing/delayed prices and RSI(14).")

    if check_now:
        with st.spinner("Evaluating active alerts..."):
            res = alerts_mod.evaluate_active_alerts(demo_mode=demo)
        if res["errors"]:
            st.warning("Some symbols failed to refresh: " + " | ".join(res["errors"]))
        if res["newly_triggered"]:
            for trig in res["newly_triggered"]:
                st.error(
                    f"🚨 ALERT TRIGGERED: **{trig['company_name']} ({trig['symbol']})** — "
                    f"{alerts_mod.CONDITION_LABELS[trig['condition_type']]} `{trig['threshold_value']}` "
                    f"(Observed: `{trig['observed_value']}` as of {trig['data_timestamp']})"
                )
        else:
            st.info(f"Checked {res['checked_count']} active alert(s). No new triggers right now.")
        all_alerts = db.get_alerts(active_only=False)

    if not all_alerts:
        st.info("No alerts configured yet.")
        return

    _render_section_header("Configured Alerts")
    alerts_df = pd.DataFrame(all_alerts)
    alerts_df["Condition"] = alerts_df["condition_type"].map(alerts_mod.CONDITION_LABELS)
    alerts_df["State"] = alerts_df.apply(
        lambda r: "🔴 TRIGGERED" if r["triggered"] else ("🟢 ACTIVE" if r["is_active"] else "⏸️ PAUSED"), axis=1
    )
    show_cols = [
        "id", "symbol", "company_name", "Condition", "threshold_value",
        "State", "last_observed_value", "last_checked_at", "triggered_at", "notes",
    ]
    st.dataframe(alerts_df[show_cols], width="stretch", hide_index=True)

    act1, act2, act3 = st.columns([1.2, 1, 1])
    sel_id = act1.selectbox("Select Alert ID", alerts_df["id"].tolist(), label_visibility="collapsed")
    if act2.button("Re-Arm Selected Alert", icon=":material/restart_alt:", width="stretch"):
        db.reset_alert(int(sel_id))
        st.success(f"Re-armed alert #{sel_id}.")
        st.rerun()
    if act3.button("Delete Selected Alert", icon=":material/delete:", width="stretch"):
        db.delete_alert(int(sel_id))
        st.success(f"Deleted alert #{sel_id}.")
        st.rerun()


# ===========================================================================
# PAGE 12: AI ASSISTANT
# ===========================================================================

def render_ai_assistant() -> None:
    hdr_l, hdr_r = st.columns([4.5, 1])
    with hdr_l:
        _render_page_hero(
            "CONTEXT-GROUNDED COPILOT",
            "TradeMind AI Trading Assistant",
            "Ask natural-language questions grounded in live NSE/BSE technicals, screener data, and your portfolio.",
        )
    with hdr_r:
        st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
        if st.button("Clear Chat", icon=":material/delete_sweep:", width="stretch"):
            db.clear_chat_history("default")
            st.rerun()

    demo = _demo_mode()
    quick_prompts = [
        "Analyze Reliance Industries",
        "What is the current NIFTY trend?",
        "Explain RSI in simple language",
        "Compare TCS and Infosys",
        "Which stocks are showing bullish technical indicators?",
        "Explain today's market movement",
    ]
    triggered_prompt = st.pills("Quick Prompts", quick_prompts, default=None, key="ai_quick_pills")

    history = db.get_chat_history("default", limit=40)
    if not history and not triggered_prompt:
        st.markdown(
            """
            <div class="tm-card" style="text-align:center;padding:26px;">
                <div style="font-size:1.1rem;font-weight:700;color:#F8FAFC;margin-bottom:6px;">Ask anything about Indian equities, NIFTY 50, technical indicators, or your holdings</div>
                <div class="tm-muted">Select a quick prompt above or type your question in the input bar below.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask TradeMind AI about any Indian stock, NIFTY trend, indicators, or risk...")
    final_prompt = triggered_prompt or user_input

    if final_prompt:
        db.append_chat_message("user", final_prompt, session_id="default")
        with st.chat_message("user"):
            st.markdown(final_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Gathering market data and analyzing..."):
                res = ai_engine.answer_trading_assistant(
                    user_query=final_prompt,
                    chat_history=history,
                    demo_mode=demo,
                    api_key_override=_openai_key_override(),
                )
            st.markdown(res["reply"])
            if res.get("context_preview"):
                with st.expander("🔍 Verified Market Context Used by AI"):
                    st.text(res["context_preview"])

        db.append_chat_message("assistant", res["reply"], session_id="default")


# ===========================================================================
# PAGE 13: SETTINGS
# ===========================================================================

def render_settings() -> None:
    _render_page_hero(
        "ENVIRONMENT & PREFERENCES",
        "Settings & API Configuration",
        "Manage data modes, session-only runtime API credentials, default capital/risk settings, and in-memory caches.",
    )

    status = get_api_status_summary()
    _render_section_header("Environment API Status", "Read from .env (raw keys are never displayed)")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        ok = status["openai_configured"] or bool(_openai_key_override())
        _render_kpi_card("OpenAI API", "Connected" if ok else "Not Set", accent="green" if ok else "amber", footer="LLM Commentary & Chat")
    with s2:
        ok = status["newsapi_configured"] or bool(_news_key_override())
        _render_kpi_card("NewsAPI", "Configured" if ok else "RSS Fallback", accent="green" if ok else "amber", footer="Financial Headlines")
    with s3:
        ok = status["alpha_vantage_configured"]
        _render_kpi_card("Alpha Vantage", "Configured" if ok else "Not Set", accent="green" if ok else "")
    with s4:
        ok = status["finnhub_configured"]
        _render_kpi_card("Finnhub", "Configured" if ok else "Not Set", accent="green" if ok else "")

    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            _render_section_header("Session-Only Runtime API Overrides", "Stored in memory only")
            new_oai = st.text_input(
                "Session OpenAI API Key",
                value=st.session_state.get("session_openai_key", ""),
                type="password",
                placeholder="sk-...",
            )
            new_news = st.text_input(
                "Session NewsAPI Key",
                value=st.session_state.get("session_news_key", ""),
                type="password",
                placeholder="Optional NewsAPI key",
            )
            if st.button("Apply Session Keys", icon=":material/key:", type="primary"):
                st.session_state["session_openai_key"] = new_oai.strip()
                st.session_state["session_news_key"] = new_news.strip()
                st.success("Session API overrides updated in memory.")

    with col_r:
        with st.container(border=True):
            _render_section_header("Data Mode & Risk Preferences", "Persisted to local SQLite")
            demo_toggle = st.toggle(
                "Enable Demo Sample Mode (Simulated Data — Offline Testing Only)",
                value=_demo_mode(),
            )
            if demo_toggle != _demo_mode():
                st.session_state["demo_mode"] = demo_toggle
                db.set_setting("demo_mode", "true" if demo_toggle else "false")
                market_data.clear_market_cache()
                st.rerun()

            def_cap = float(db.get_setting("default_capital", "5000") or 5000)
            def_risk = float(db.get_setting("default_risk_pct", "1.0") or 1.0)
            c1, c2 = st.columns(2)
            new_cap = c1.number_input("Default Capital (₹)", min_value=500.0, value=def_cap, step=500.0)
            new_risk = c2.number_input("Default Risk (%)", min_value=0.1, max_value=10.0, value=def_risk, step=0.25)

            b1, b2 = st.columns(2)
            if b1.button("Save Preferences", icon=":material/save:", type="primary", width="stretch"):
                db.set_setting("default_capital", str(new_cap))
                db.set_setting("default_risk_pct", str(new_risk))
                st.success("Default trading preferences saved.")
            if b2.button("Clear All Caches", icon=":material/cleaning_services:", width="stretch"):
                market_data.clear_market_cache()
                stock_screener._SCREENER_CACHE.clear()
                news_analyzer._NEWS_CACHE.clear()
                st.success("Cleared in-memory caches.")

    st.markdown(
        """
        <div class="tm-disclaimer">
            <b>Data Transparency & Educational Notice:</b> TradeMind AI uses Yahoo Finance (<code>yfinance</code>)
            for historical and delayed Indian equity/index data, and NewsAPI / public financial RSS feeds for news.
            Delayed or EOD quotes are never presented as real-time exchange tick data. All AI explanations,
            signals, and backtests are for educational analysis only and do not constitute SEBI-registered investment advice.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

PAGE_HANDLERS = {
    "Dashboard": render_dashboard,
    "Live Market": render_live_market,
    "Stock Analysis": render_stock_analysis,
    "AI Trading Signals": render_ai_signals,
    "Market News": render_market_news,
    "Stock Screener": render_stock_screener,
    "Risk Manager": render_risk_manager,
    "Portfolio": render_portfolio,
    "Trading Journal": render_trading_journal,
    "Backtesting": render_backtesting,
    "Price Alerts": render_price_alerts,
    "AI Assistant": render_ai_assistant,
    "Settings": render_settings,
}

PAGE_HANDLERS.get(active_page, render_dashboard)()
