"""
Comprehensive test suite for TradeMind AI modules.
Run with: pytest -v
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import ai_engine
import backtesting
import config
import database as db
import market_data
import news_analyzer
import risk_manager
import signal_generator
import stock_screener
import technical_analysis


def _make_sample_ohlcv(n: int = 120, trend: str = "up") -> pd.DataFrame:
    idx = pd.bdate_range(end="2026-12-10", periods=n)
    if trend == "up":
        close = np.linspace(1000.0, 1450.0, n) + np.sin(np.linspace(0, 8, n)) * 8.0
    elif trend == "down":
        close = np.linspace(1450.0, 950.0, n) - np.sin(np.linspace(0, 8, n)) * 8.0
    else:
        close = 1200.0 + np.sin(np.linspace(0, 12, n)) * 12.0

    open_p = close * 0.997
    high = np.maximum(open_p, close) * 1.008
    low = np.minimum(open_p, close) * 0.992
    vol = np.full(n, 1_200_000.0)
    vol[-1] = 2_400_000.0
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


def test_config_placeholder_detection():
    assert config.is_placeholder_key("") is True
    assert config.is_placeholder_key("your_openai_api_key_here") is True
    assert config.is_placeholder_key("sk-realkey123456") is False


def test_database_portfolio_journal_alerts_chat(tmp_path):
    db_file = tmp_path / "test_trademind.db"
    db.init_db(db_file)

    # Portfolio Buy & Weighted Avg
    db.upsert_portfolio_buy("RELIANCE.NS", "Reliance Industries", 10, 1200.0, db_path=db_file)
    db.upsert_portfolio_buy("RELIANCE.NS", "Reliance Industries", 10, 1400.0, db_path=db_file)
    holdings = db.get_portfolio_holdings(db_path=db_file)
    assert len(holdings) == 1
    assert holdings[0]["quantity"] == 20
    assert holdings[0]["avg_buy_price"] == 1300.0

    # Oversell rejected
    with pytest.raises(ValueError):
        db.record_portfolio_sell("RELIANCE.NS", 25, 1450.0, db_path=db_file)

    # Valid partial sell
    db.record_portfolio_sell("RELIANCE.NS", 5, 1450.0, db_path=db_file)
    holdings = db.get_portfolio_holdings(db_path=db_file)
    assert holdings[0]["quantity"] == 15
    txs = db.get_portfolio_transactions(db_path=db_file)
    assert len(txs) == 3

    # Trading Journal
    jid = db.add_journal_entry(
        symbol="TCS.NS",
        company_name="TCS",
        side="LONG",
        entry_price=4000.0,
        exit_price=4200.0,
        quantity=5,
        stop_loss=3900.0,
        target_price=4300.0,
        trade_date="2026-12-01",
        exit_date="2026-12-05",
        strategy="EMA Cross",
        notes="Clean breakout",
        db_path=db_file,
    )
    assert jid > 0
    entries = db.get_journal_entries(db_path=db_file)
    assert len(entries) == 1
    assert entries[0]["pnl"] == 1000.0
    assert entries[0]["pnl_pct"] == 5.0

    # Alerts
    aid = db.add_alert("INFY.NS", "Infosys", "PRICE_ABOVE", 1900.0, db_path=db_file)
    active = db.get_alerts(active_only=True, db_path=db_file)
    assert len(active) == 1
    db.update_alert_status(aid, 1925.0, True, db_path=db_file)
    assert len(db.get_alerts(active_only=True, db_path=db_file)) == 0
    db.reset_alert(aid, db_path=db_file)
    assert len(db.get_alerts(active_only=True, db_path=db_file)) == 1

    # Chat history
    db.append_chat_message("user", "Analyze Reliance", db_path=db_file)
    db.append_chat_message("assistant", "Here is the analysis", db_path=db_file)
    chat = db.get_chat_history(db_path=db_file)
    assert len(chat) == 2
    db.clear_chat_history(db_path=db_file)
    assert len(db.get_chat_history(db_path=db_file)) == 0


def test_technical_indicators_and_summary():
    df_up = _make_sample_ohlcv(120, "up")
    ind = technical_analysis.add_all_indicators(df_up)
    expected_cols = {
        "RSI_14", "MACD", "MACD_Signal", "MACD_Hist",
        "EMA_20", "EMA_50", "EMA_200", "SMA_20", "SMA_50",
        "BB_Upper", "BB_Mid", "BB_Lower", "VWAP", "Vol_SMA_20", "Vol_Ratio",
    }
    assert expected_cols.issubset(set(ind.columns))
    assert 0 <= ind["RSI_14"].iloc[-1] <= 100

    summary = technical_analysis.analyze_technicals(df_up)
    assert summary.trend == "Bullish"
    assert len(summary.observations) >= 5


def test_signal_generator_and_insufficient_data_guard():
    # Guard when bars < 35
    short_df = _make_sample_ohlcv(15, "up")
    sig_short = signal_generator.generate_signal(short_df, "RELIANCE.NS", "Reliance Industries")
    assert sig_short.signal == "INSUFFICIENT_DATA"
    assert sig_short.data_sufficient is False

    # Valid uptrend
    df_up = _make_sample_ohlcv(120, "up")
    sig_up = signal_generator.generate_signal(df_up, "RELIANCE.NS", "Reliance Industries")
    assert sig_up.data_sufficient is True
    assert sig_up.signal in {"BUY", "HOLD", "WAIT"}
    assert sig_up.stop_loss is not None
    assert sig_up.target_1 is not None
    assert "not guaranteed" in sig_up.disclaimer.lower() or "do not guarantee" in sig_up.disclaimer.lower()

    # Valid downtrend
    df_dn = _make_sample_ohlcv(120, "down")
    sig_dn = signal_generator.generate_signal(df_dn, "RELIANCE.NS", "Reliance Industries")
    assert sig_dn.signal in {"SELL", "WAIT"}


def test_risk_manager_example_and_lot_constraints():
    # Prompt example: Capital Rs 5,000, Risk 1% => Max Risk Rs 50
    res = risk_manager.calculate_position_risk(
        capital=5000.0,
        risk_pct=1.0,
        entry_price=250.0,
        stop_loss_price=245.0,
        target_price=260.0,
        side="LONG",
        lot_size=1,
    )
    assert res.is_valid is True
    assert res.max_risk_amount == 50.0
    assert res.risk_per_share == 5.0
    assert res.recommended_quantity == 10
    assert res.position_value == 2500.0
    assert res.risk_reward_ratio == 2.0
    assert res.potential_profit_gross == 100.0
    assert res.estimated_charges > 0

    # Invalid SL for LONG
    bad = risk_manager.calculate_position_risk(5000, 1.0, 250, 260, side="LONG")
    assert bad.is_valid is False


def test_backtesting_all_strategies():
    df = _make_sample_ohlcv(180, "up")
    for strat in backtesting.AVAILABLE_STRATEGIES:
        res = backtesting.run_backtest(df, "TCS.NS", strat, initial_capital=100000.0)
        assert res.is_valid is True
        assert not res.equity_curve.empty
        assert res.max_drawdown_pct <= 0.0
        assert "does not guarantee" in res.disclaimer.lower()


def test_news_sentiment_and_screener_filters():
    pos = news_analyzer.classify_sentiment("Reliance surges 5% on record profit beat and strong growth")
    assert pos["sentiment"] == "Positive"
    neg = news_analyzer.classify_sentiment("Company faces regulatory penalty and weak earnings slump")
    assert neg["sentiment"] == "Negative"

    demo_scr = stock_screener.fetch_screener_universe(demo_mode=True)
    assert not demo_scr["df"].empty
    above_ema = stock_screener.filter_screener_df(demo_scr["df"], ["Price above EMA 50"])
    assert all(above_ema["Above EMA 50"])


def test_market_status_ist_and_demo_provenance():
    ist = ZoneInfo("Asia/Kolkata")
    open_dt = datetime(2026, 12, 11, 11, 0, tzinfo=ist)   # Friday 11:00 IST
    closed_dt = datetime(2026, 12, 12, 11, 0, tzinfo=ist) # Saturday 11:00 IST
    assert market_data.get_market_status(open_dt)["status"] == "OPEN"
    assert market_data.get_market_status(closed_dt)["status"] == "CLOSED"

    demo_hist = market_data.get_stock_history("RELIANCE.NS", "1 Year", demo_mode=True)
    assert demo_hist["is_demo"] is True
    assert "DEMO SAMPLE DATA" in demo_hist["source"]
    assert not demo_hist["df"].empty


def test_ai_engine_symbol_extraction_and_fallback():
    syms = ai_engine._extract_mentioned_symbols("Compare TCS and Infosys vs NIFTY")
    assert "TCS.NS" in syms
    assert "INFY.NS" in syms
    assert "^NSEI" in syms

