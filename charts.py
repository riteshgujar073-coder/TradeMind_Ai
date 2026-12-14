"""
Interactive Plotly Financial Chart Builders for TradeMind AI.
Uses an institutional dark navy & glassmorphic palette with emerald/crimson directional highlights.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import THEME

_CHART_PALETTE = [
    "#3B82F6", "#10B981", "#06B6D4", "#8B5CF6",
    "#F59E0B", "#EC4899", "#14B8A6", "#6366F1",
]


def _base_layout(fig: go.Figure, title: str, height: int = 620) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=THEME["text_primary"], family="Inter, sans-serif"), x=0.01),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14, 21, 37, 0.55)",
        font=dict(color=THEME["text_primary"], family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=10, r=14, t=46, b=16),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#334155", font=dict(color="#F8FAFC", size=12)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(14, 21, 37, 0.72)",
            bordercolor="rgba(148, 163, 184, 0.14)",
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis_rangeslider_visible=False,
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        zerolinecolor="rgba(148, 163, 184, 0.12)",
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        zerolinecolor="rgba(148, 163, 184, 0.12)",
    )
    return fig


def build_candlestick_chart(
    df: pd.DataFrame,
    title: str,
    overlays: list[str] | None = None,
    support_levels: list[float] | None = None,
    resistance_levels: list[float] | None = None,
    show_volume: bool = True,
    show_rsi: bool = True,
    show_macd: bool = True,
) -> go.Figure:
    """
    Build an interactive multi-pane Plotly chart with Candlesticks, selected overlay indicators,
    Support/Resistance lines, Volume, RSI(14), and MACD(12,26,9).
    """
    overlays = overlays or []
    has_vol = show_volume and ("Volume" in df.columns) and (df["Volume"].fillna(0).sum() > 0)
    has_rsi = show_rsi and ("RSI_14" in df.columns)
    has_macd = show_macd and ("MACD" in df.columns)

    rows = 1 + int(has_vol) + int(has_rsi) + int(has_macd)
    if rows == 1:
        row_heights = [1.0]
    elif rows == 2:
        row_heights = [0.74, 0.26]
    elif rows == 3:
        row_heights = [0.58, 0.20, 0.22]
    else:
        row_heights = [0.50, 0.14, 0.18, 0.18]

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=row_heights,
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing_line_color=THEME["green"],
            decreasing_line_color=THEME["red"],
            increasing_fillcolor=THEME["green"],
            decreasing_fillcolor=THEME["red"],
        ),
        row=1,
        col=1,
    )

    overlay_styles = {
        "EMA_20": ("EMA 20", "#38BDF8", "solid"),
        "EMA_50": ("EMA 50", "#F59E0B", "solid"),
        "EMA_200": ("EMA 200", "#A855F7", "dash"),
        "SMA_20": ("SMA 20", "#22D3EE", "dot"),
        "SMA_50": ("SMA 50", "#FB923C", "dot"),
        "VWAP": ("VWAP", "#F472B6", "dashdot"),
    }
    for col_name, (label, color, dash) in overlay_styles.items():
        if col_name in overlays and col_name in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[col_name],
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=1.6, dash=dash),
                ),
                row=1,
                col=1,
            )

    if "BB" in overlays and {"BB_Upper", "BB_Lower"}.issubset(df.columns):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_Upper"],
                mode="lines",
                name="BB Upper",
                line=dict(color="rgba(96, 165, 250, 0.65)", width=1.1, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_Lower"],
                mode="lines",
                name="BB Lower",
                line=dict(color="rgba(96, 165, 250, 0.65)", width=1.1, dash="dot"),
                fill="tonexty",
                fillcolor="rgba(59, 130, 246, 0.08)",
            ),
            row=1,
            col=1,
        )

    for sup in (support_levels or [])[:2]:
        fig.add_hline(
            y=sup,
            line_dash="dash",
            line_color="rgba(16, 185, 129, 0.65)",
            annotation_text=f"Sup ₹{sup:,.1f}",
            annotation_position="bottom left",
            row=1,
            col=1,
        )
    for res in (resistance_levels or [])[:2]:
        fig.add_hline(
            y=res,
            line_dash="dash",
            line_color="rgba(239, 68, 68, 0.65)",
            annotation_text=f"Res ₹{res:,.1f}",
            annotation_position="top left",
            row=1,
            col=1,
        )

    cur_row = 2
    if has_vol:
        colors = [
            THEME["green"] if c >= o else THEME["red"]
            for o, c in zip(df["Open"], df["Close"])
        ]
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["Volume"],
                name="Volume",
                marker_color=colors,
                opacity=0.72,
            ),
            row=cur_row,
            col=1,
        )
        if "Vol_SMA_20" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["Vol_SMA_20"],
                    mode="lines",
                    name="Vol Avg (20)",
                    line=dict(color="#FBBF24", width=1.2),
                ),
                row=cur_row,
                col=1,
            )
        fig.update_yaxes(title_text="Vol", row=cur_row, col=1)
        cur_row += 1

    if has_rsi:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["RSI_14"],
                mode="lines",
                name="RSI (14)",
                line=dict(color="#A78BFA", width=1.8),
            ),
            row=cur_row,
            col=1,
        )
        fig.add_hrect(y0=30, y1=70, fillcolor="rgba(59, 130, 246, 0.05)", line_width=0, row=cur_row, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="rgba(239,68,68,0.65)", row=cur_row, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="rgba(16,185,129,0.65)", row=cur_row, col=1)
        fig.update_yaxes(title_text="RSI", range=[0, 100], row=cur_row, col=1)
        cur_row += 1

    if has_macd:
        hist_colors = [
            THEME["green"] if v >= 0 else THEME["red"]
            for v in df["MACD_Hist"].fillna(0)
        ]
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["MACD_Hist"],
                name="MACD Hist",
                marker_color=hist_colors,
                opacity=0.65,
            ),
            row=cur_row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["MACD"],
                mode="lines",
                name="MACD",
                line=dict(color="#38BDF8", width=1.6),
            ),
            row=cur_row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["MACD_Signal"],
                mode="lines",
                name="Signal",
                line=dict(color="#F59E0B", width=1.4),
            ),
            row=cur_row,
            col=1,
        )
        fig.update_yaxes(title_text="MACD", row=cur_row, col=1)

    height = 430 + (rows - 1) * 115
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    return _base_layout(fig, title, height=height)


def build_area_chart(df: pd.DataFrame, title: str, positive: bool = True, height: int = 320) -> go.Figure:
    """Clean area chart for index or daily overview."""
    color = THEME["green"] if positive else THEME["red"]
    fill_color = "rgba(16, 185, 129, 0.16)" if positive else "rgba(239, 68, 68, 0.16)"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Close"],
            mode="lines",
            name="Close",
            line=dict(color=color, width=2.2),
            fill="tozeroy",
            fillcolor=fill_color,
        )
    )
    return _base_layout(fig, title, height=height)


def build_portfolio_allocation_chart(df: pd.DataFrame) -> go.Figure:
    total_val = float(df["Current Value (₹)"].sum()) if not df.empty else 0.0
    fig = go.Figure(
        data=[
            go.Pie(
                labels=df["Symbol"].str.replace(".NS", "", regex=False),
                values=df["Current Value (₹)"],
                hole=0.58,
                textinfo="label+percent",
                marker=dict(colors=_CHART_PALETTE, line=dict(color="#070B14", width=2)),
            )
        ]
    )
    fig = _base_layout(fig, "Portfolio Allocation by Value", height=360)
    fig.update_layout(
        annotations=[
            dict(
                text=f"<b>₹{total_val:,.0f}</b><br><span style='font-size:11px;color:#94A3B8;'>Total</span>",
                x=0.5,
                y=0.5,
                font_size=14,
                showarrow=False,
            )
        ],
        showlegend=True,
    )
    return fig


def build_backtest_equity_chart(
    equity_df: pd.DataFrame,
    symbol: str,
    strategy_name: str,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=equity_df["Strategy Equity"],
            mode="lines",
            name=f"{strategy_name}",
            line=dict(color=THEME["green"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.10)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=equity_df["Buy & Hold Benchmark"],
            mode="lines",
            name="Buy & Hold Benchmark",
            line=dict(color=THEME["blue"], width=1.9, dash="dash"),
        )
    )
    fig.update_yaxes(title_text="Portfolio Equity (₹)")
    return _base_layout(fig, f"Equity Curve: {symbol} — {strategy_name} vs Buy & Hold", height=380)


def build_drawdown_chart(equity_df: pd.DataFrame) -> go.Figure:
    """Underwater drawdown curve for strategy vs Buy & Hold."""
    strat_eq = equity_df["Strategy Equity"]
    strat_dd = ((strat_eq / strat_eq.cummax()) - 1.0) * 100.0
    bh_eq = equity_df["Buy & Hold Benchmark"]
    bh_dd = ((bh_eq / bh_eq.cummax()) - 1.0) * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=strat_dd,
            mode="lines",
            name="Strategy Drawdown (%)",
            line=dict(color=THEME["red"], width=2.0),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.16)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=bh_dd,
            mode="lines",
            name="Benchmark Drawdown (%)",
            line=dict(color="#64748B", width=1.4, dash="dot"),
        )
    )
    fig.update_yaxes(title_text="Drawdown (%)")
    return _base_layout(fig, "Underwater Drawdown Curve (%)", height=260)


def build_backtest_signals_chart(
    price_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    symbol: str,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=price_df.index,
            y=price_df["Close"],
            mode="lines",
            name="Close Price",
            line=dict(color="#CBD5E1", width=1.7),
        )
    )
    if signals_df is not None and not signals_df.empty:
        buys = signals_df[signals_df["Action"] == "BUY"]
        sells = signals_df[signals_df["Action"] == "SELL"]
        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=buys["Date"],
                    y=buys["Price"],
                    mode="markers",
                    name="BUY Signal",
                    marker=dict(symbol="triangle-up", size=12, color=THEME["green"], line=dict(width=1, color="#FFFFFF")),
                )
            )
        if not sells.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells["Date"],
                    y=sells["Price"],
                    mode="markers",
                    name="SELL Signal",
                    marker=dict(symbol="triangle-down", size=12, color=THEME["red"], line=dict(width=1, color="#FFFFFF")),
                )
            )
    fig.update_yaxes(title_text="Price (₹)")
    return _base_layout(fig, f"Historical Trade Signals — {symbol}", height=360)


def build_daily_movers_bar(movers_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart showing daily % performance of top movers."""
    top_n = pd.concat([movers_df.nlargest(5, "Change (%)"), movers_df.nsmallest(5, "Change (%)")]).drop_duplicates(subset=["Symbol"])
    top_n = top_n.sort_values("Change (%)", ascending=True)
    colors = [THEME["green"] if v >= 0 else THEME["red"] for v in top_n["Change (%)"]]
    fig = go.Figure(
        go.Bar(
            x=top_n["Change (%)"],
            y=top_n["Symbol"].str.replace(".NS", "", regex=False),
            orientation="h",
            marker_color=colors,
            marker_line_width=0,
            text=[f"{v:+.2f}%" for v in top_n["Change (%)"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(title_text="Daily Change (%)", zeroline=True, zerolinecolor="rgba(148,163,184,0.35)")
    return _base_layout(fig, "Top Gainers & Losers (%)", height=390)


def build_sector_performance_chart(sector_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of average sector daily performance."""
    s_sorted = sector_df.sort_values("Avg Change (%)", ascending=True)
    colors = [THEME["green"] if v >= 0 else THEME["red"] for v in s_sorted["Avg Change (%)"]]
    fig = go.Figure(
        go.Bar(
            x=s_sorted["Avg Change (%)"],
            y=s_sorted["Sector"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}% ({int(n)})" for v, n in zip(s_sorted["Avg Change (%)"], s_sorted["Tracked Stocks"])],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(title_text="Avg Change (%)", zeroline=True, zerolinecolor="rgba(148,163,184,0.35)")
    height = max(320, 42 * len(s_sorted) + 90)
    return _base_layout(fig, "Sector Momentum Heatmap (%)", height=height)


def build_confidence_gauge(score: int, signal: str) -> go.Figure:
    """Radial confidence score gauge for AI Trading Signals."""
    bar_color = THEME["green"] if signal == "BUY" else (THEME["red"] if signal == "SELL" else THEME["amber"])
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 24, "color": "#F8FAFC", "family": "JetBrains Mono"}},
            title={"text": f"{signal} Confidence", "font": {"size": 13, "color": "#94A3B8"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569"},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "rgba(15, 23, 42, 0.9)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.2)",
                "steps": [
                    {"range": [0, 40], "color": "rgba(239, 68, 68, 0.12)"},
                    {"range": [40, 70], "color": "rgba(245, 158, 11, 0.12)"},
                    {"range": [70, 100], "color": "rgba(16, 185, 129, 0.14)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F1F5F9", family="Inter, sans-serif"),
        height=210,
        margin=dict(l=18, r=18, t=34, b=8),
    )
    return fig


def build_signal_breakdown_chart(breakdown: dict[str, float | int]) -> go.Figure:
    """Visual horizontal bar chart of signal component score contributions."""
    if not breakdown:
        return _base_layout(go.Figure(), "Score Breakdown", height=240)
    labels = [str(k).replace("_", " ").title() for k in breakdown.keys()]
    values = [float(v) for v in breakdown.values()]
    colors = [THEME["green"] if v >= 0 else THEME["red"] for v in values]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(title_text="Score Impact", zeroline=True, zerolinecolor="rgba(148,163,184,0.35)")
    return _base_layout(fig, "Component Score Contributions", height=max(240, 36 * len(labels) + 70))


def build_news_sentiment_chart(counts: dict[str, int]) -> go.Figure:
    """Compact donut chart of Positive / Negative / Neutral news counts."""
    labels = ["Positive", "Neutral", "Negative"]
    values = [counts.get("Positive", 0), counts.get("Neutral", 0), counts.get("Negative", 0)]
    colors = [THEME["green"], THEME["amber"], THEME["red"]]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker=dict(colors=colors, line=dict(color="#070B14", width=2)),
                textinfo="label+value",
            )
        ]
    )
    fig = _base_layout(fig, "Headline Sentiment Mix", height=250)
    fig.update_layout(showlegend=False, margin=dict(l=8, r=8, t=38, b=8))
    return fig


def build_risk_reward_chart(
    actual_risk: float,
    potential_net: float | None,
    estimated_charges: float,
) -> go.Figure:
    """Visual Risk vs Net Reward vs Charges bar chart for Risk Manager."""
    labels = ["Actual Trade Risk", "Est. Charges & Taxes"]
    values = [actual_risk, estimated_charges]
    colors = [THEME["red"], THEME["amber"]]
    if potential_net is not None:
        labels.append("Projected Net Profit")
        values.append(max(0.0, potential_net))
        colors.append(THEME["green"])

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"₹{v:,.0f}" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_yaxes(title_text="Amount (₹)")
    return _base_layout(fig, "Risk / Cost / Reward Profile (₹)", height=290)
