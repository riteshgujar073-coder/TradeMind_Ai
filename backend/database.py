"""
SQLite relational persistence layer & schema migration engine for TradeMind AI SaaS.
Supports full multi-user data isolation, RBAC, sessions, watchlists, portfolios,
paper trading, AI conversations, saved analyses, alerts, notifications, backtests,
audit logs, and API usage tracking while preserving backward compatibility for legacy callers.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import DATABASE_PATH, SUBSCRIPTION_PLANS

LEGACY_SYSTEM_USER_ID = 1
LEGACY_SYSTEM_EMAIL = "local-workspace@trademind.internal"


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled and auto-commit/rollback."""
    target = Path(db_path) if db_path else DATABASE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(r["name"] == column for r in rows)


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def _ensure_legacy_system_user(conn: sqlite3.Connection) -> None:
    """Ensure system placeholder row id=1 exists for legacy Streamlit/CLI single-user calls."""
    existing = conn.execute("SELECT id FROM users WHERE id = ?", (LEGACY_SYSTEM_USER_ID,)).fetchone()
    if not existing:
        now = _now_iso()
        conn.execute(
            """
            INSERT OR IGNORE INTO users (
                id, full_name, email, password_hash, role, is_verified,
                is_active, subscription_plan, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 0, 0, 'free', ?, ?)
            """,
            (
                LEGACY_SYSTEM_USER_ID,
                "Legacy Local Workspace",
                LEGACY_SYSTEM_EMAIL,
                "!disabled-internal-workspace!",
                "user",
                now,
                now,
            ),
        )


def _run_migrations(conn: sqlite3.Connection) -> None:
    """Run idempotent, versioned schema migrations."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )

    applied = {
        int(r["version"])
        for r in conn.execute("SELECT version FROM schema_migrations").fetchall()
    }

    now = _now_iso()

    # Migration 1: Core SaaS Auth, Roles, Sessions, Subscriptions, Preferences
    if 1 not in applied:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS roles (
                name TEXT PRIMARY KEY,
                description TEXT NOT NULL
            )
            """
        )
        for r_name, r_desc in [
            ("user", "Standard registered trader/investor account"),
            ("analyst", "Extended research & screener analyst"),
            ("admin", "Platform administrator with system & user management access"),
        ]:
            conn.execute(
                "INSERT OR IGNORE INTO roles (name, description) VALUES (?, ?)",
                (r_name, r_desc),
            )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user' REFERENCES roles(name),
                is_verified INTEGER NOT NULL DEFAULT 0,
                verification_token TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                subscription_plan TEXT NOT NULL DEFAULT 'free',
                profile_image TEXT DEFAULT '',
                last_login_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)")

        _ensure_legacy_system_user(conn)

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                token_hash TEXT NOT NULL UNIQUE,
                user_agent TEXT DEFAULT '',
                ip_address TEXT DEFAULT '',
                remember_me INTEGER NOT NULL DEFAULT 0,
                expires_at TEXT NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user ON user_sessions(user_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_token ON user_sessions(token_hash)")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at TEXT NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS login_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL,
                ip_address TEXT DEFAULT '',
                success INTEGER NOT NULL,
                attempted_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_login_attempts_email ON login_attempts(email, attempted_at)")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                default_market TEXT NOT NULL DEFAULT 'NSE',
                preferred_timeframe TEXT NOT NULL DEFAULT '6 Months',
                preferred_language TEXT NOT NULL DEFAULT 'English',
                default_watchlist_id INTEGER,
                dashboard_layout TEXT NOT NULL DEFAULT 'institutional',
                theme TEXT NOT NULL DEFAULT 'dark_navy',
                ai_language TEXT NOT NULL DEFAULT 'English',
                ai_detail_level TEXT NOT NULL DEFAULT 'balanced',
                ai_research_timeframe TEXT NOT NULL DEFAULT '6 Months',
                default_capital REAL NOT NULL DEFAULT 100000.0,
                default_risk_pct REAL NOT NULL DEFAULT 1.0,
                demo_mode INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS subscriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
                plan_code TEXT NOT NULL DEFAULT 'free',
                status TEXT NOT NULL DEFAULT 'active',
                ai_daily_limit INTEGER NOT NULL DEFAULT 25,
                max_watchlists INTEGER NOT NULL DEFAULT 2,
                max_alerts INTEGER NOT NULL DEFAULT 5,
                started_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (1, 'auth_users_sessions_prefs', ?)",
            (now,),
        )

    # Migration 2: Upgrade existing legacy tables to multi-user & add SaaS domain tables
    if 2 not in applied:
        _ensure_legacy_system_user(conn)

        # Portfolio holdings: migrate to composite (user_id, symbol) uniqueness
        if _table_exists(conn, "portfolio_holdings"):
            if not _column_exists(conn, "portfolio_holdings", "user_id"):
                conn.execute(
                    """
                    CREATE TABLE portfolio_holdings_v2 (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL DEFAULT 1 REFERENCES users(id) ON DELETE CASCADE,
                        symbol TEXT NOT NULL,
                        company_name TEXT NOT NULL,
                        exchange TEXT NOT NULL DEFAULT 'NSE',
                        quantity REAL NOT NULL,
                        avg_buy_price REAL NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE(user_id, symbol)
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO portfolio_holdings_v2
                        (id, user_id, symbol, company_name, exchange, quantity, avg_buy_price, created_at, updated_at)
                    SELECT id, 1, symbol, company_name, exchange, quantity, avg_buy_price, created_at, updated_at
                    FROM portfolio_holdings
                    """
                )
                conn.execute("DROP TABLE portfolio_holdings")
                conn.execute("ALTER TABLE portfolio_holdings_v2 RENAME TO portfolio_holdings")
        else:
            conn.execute(
                """
                CREATE TABLE portfolio_holdings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL DEFAULT 1 REFERENCES users(id) ON DELETE CASCADE,
                    symbol TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    exchange TEXT NOT NULL DEFAULT 'NSE',
                    quantity REAL NOT NULL,
                    avg_buy_price REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, symbol)
                )
                """
            )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_holdings_user ON portfolio_holdings(user_id)")

        # Portfolio transactions
        if _table_exists(conn, "portfolio_transactions"):
            if not _column_exists(conn, "portfolio_transactions", "user_id"):
                conn.execute("ALTER TABLE portfolio_transactions ADD COLUMN user_id INTEGER NOT NULL DEFAULT 1")
        else:
            conn.execute(
                """
                CREATE TABLE portfolio_transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL DEFAULT 1 REFERENCES users(id) ON DELETE CASCADE,
                    symbol TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    tx_type TEXT NOT NULL CHECK(tx_type IN ('BUY', 'SELL')),
                    quantity REAL NOT NULL,
                    price REAL NOT NULL,
                    fees REAL NOT NULL DEFAULT 0.0,
                    tx_date TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tx_user ON portfolio_transactions(user_id)")

        # Trading journal
        if _table_exists(conn, "trading_journal"):
            if not _column_exists(conn, "trading_journal", "user_id"):
                conn.execute("ALTER TABLE trading_journal ADD COLUMN user_id INTEGER NOT NULL DEFAULT 1")
            if not _column_exists(conn, "trading_journal", "emotions"):
                conn.execute("ALTER TABLE trading_journal ADD COLUMN emotions TEXT DEFAULT ''")
            if not _column_exists(conn, "trading_journal", "mistakes"):
                conn.execute("ALTER TABLE trading_journal ADD COLUMN mistakes TEXT DEFAULT ''")
        else:
            conn.execute(
                """
                CREATE TABLE trading_journal (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL DEFAULT 1 REFERENCES users(id) ON DELETE CASCADE,
                    symbol TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    side TEXT NOT NULL DEFAULT 'LONG' CHECK(side IN ('LONG', 'SHORT')),
                    entry_price REAL NOT NULL,
                    exit_price REAL,
                    quantity REAL NOT NULL,
                    stop_loss REAL,
                    target_price REAL,
                    pnl REAL,
                    pnl_pct REAL,
                    status TEXT NOT NULL DEFAULT 'CLOSED' CHECK(status IN ('OPEN', 'CLOSED')),
                    trade_date TEXT NOT NULL,
                    exit_date TEXT,
                    strategy TEXT DEFAULT '',
                    emotions TEXT DEFAULT '',
                    mistakes TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_journal_user ON trading_journal(user_id)")

        # Price alerts (recreate with expanded condition_type CHECK + user_id)
        if _table_exists(conn, "price_alerts"):
            if not _column_exists(conn, "price_alerts", "user_id"):
                conn.execute(
                    """
                    CREATE TABLE price_alerts_v2 (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL DEFAULT 1 REFERENCES users(id) ON DELETE CASCADE,
                        symbol TEXT NOT NULL,
                        company_name TEXT NOT NULL,
                        condition_type TEXT NOT NULL CHECK(
                            condition_type IN (
                                'PRICE_ABOVE', 'PRICE_BELOW', 'RSI_ABOVE', 'RSI_BELOW',
                                'EMA_CROSS_ABOVE', 'EMA_CROSS_BELOW', 'VOLUME_BREAKOUT', 'PORTFOLIO_LOSS_PCT'
                            )
                        ),
                        threshold_value REAL NOT NULL,
                        is_active INTEGER NOT NULL DEFAULT 1,
                        triggered INTEGER NOT NULL DEFAULT 0,
                        last_checked_at TEXT,
                        last_observed_value REAL,
                        triggered_at TEXT,
                        notes TEXT DEFAULT '',
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO price_alerts_v2
                        (id, user_id, symbol, company_name, condition_type, threshold_value,
                         is_active, triggered, last_checked_at, last_observed_value, triggered_at, notes, created_at)
                    SELECT id, 1, symbol, company_name, condition_type, threshold_value,
                           is_active, triggered, last_checked_at, last_observed_value, triggered_at, notes, created_at
                    FROM price_alerts
                    """
                )
                conn.execute("DROP TABLE price_alerts")
                conn.execute("ALTER TABLE price_alerts_v2 RENAME TO price_alerts")
        else:
            conn.execute(
                """
                CREATE TABLE price_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL DEFAULT 1 REFERENCES users(id) ON DELETE CASCADE,
                    symbol TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    condition_type TEXT NOT NULL CHECK(
                        condition_type IN (
                            'PRICE_ABOVE', 'PRICE_BELOW', 'RSI_ABOVE', 'RSI_BELOW',
                            'EMA_CROSS_ABOVE', 'EMA_CROSS_BELOW', 'VOLUME_BREAKOUT', 'PORTFOLIO_LOSS_PCT'
                        )
                    ),
                    threshold_value REAL NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    triggered INTEGER NOT NULL DEFAULT 0,
                    last_checked_at TEXT,
                    last_observed_value REAL,
                    triggered_at TEXT,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_user ON price_alerts(user_id)")

        # Legacy chat_history
        if not _table_exists(conn, "chat_history"):
            conn.execute(
                """
                CREATE TABLE chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL DEFAULT 1,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
        elif not _column_exists(conn, "chat_history", "user_id"):
            conn.execute("ALTER TABLE chat_history ADD COLUMN user_id INTEGER NOT NULL DEFAULT 1")

        if not _table_exists(conn, "app_settings"):
            conn.execute(
                """
                CREATE TABLE app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

        # Watchlists
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS watchlists (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS watchlist_stocks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                watchlist_id INTEGER NOT NULL REFERENCES watchlists(id) ON DELETE CASCADE,
                symbol TEXT NOT NULL,
                company_name TEXT NOT NULL,
                added_at TEXT NOT NULL,
                UNIQUE(watchlist_id, symbol)
            )
            """
        )

        # AI Conversations & Messages
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'chat' CHECK(mode IN ('chat', 'research')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ai_conv_user ON ai_conversations(user_id, updated_at)")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL REFERENCES ai_conversations(id) ON DELETE CASCADE,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                tool_calls_json TEXT DEFAULT '[]',
                agent_trace_json TEXT DEFAULT '[]',
                sources_json TEXT DEFAULT '[]',
                is_saved INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ai_msg_conv ON ai_messages(conversation_id)")

        # Saved Stock Analyses
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS saved_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                symbol TEXT NOT NULL,
                company_name TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                data_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_saved_analyses_user ON saved_analyses(user_id)")

        # Paper Trading
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_accounts (
                user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                initial_capital REAL NOT NULL DEFAULT 1000000.0,
                cash_balance REAL NOT NULL DEFAULT 1000000.0,
                slippage_bps REAL NOT NULL DEFAULT 5.0,
                brokerage_pct REAL NOT NULL DEFAULT 0.03,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                symbol TEXT NOT NULL,
                company_name TEXT NOT NULL,
                side TEXT NOT NULL DEFAULT 'LONG' CHECK(side IN ('LONG', 'SHORT')),
                quantity REAL NOT NULL,
                avg_entry_price REAL NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, symbol, side)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                symbol TEXT NOT NULL,
                company_name TEXT NOT NULL,
                action TEXT NOT NULL CHECK(action IN ('BUY', 'SELL')),
                position_side TEXT NOT NULL DEFAULT 'LONG' CHECK(position_side IN ('LONG', 'SHORT')),
                quantity REAL NOT NULL,
                requested_price REAL NOT NULL,
                executed_price REAL NOT NULL,
                charges REAL NOT NULL DEFAULT 0.0,
                slippage_cost REAL NOT NULL DEFAULT 0.0,
                realized_pnl REAL,
                status TEXT NOT NULL DEFAULT 'FILLED',
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_paper_orders_user ON paper_orders(user_id, created_at)")

        # Notifications, Saved Screeners, Backtest Results, Logs, Contact
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'alert',
                is_read INTEGER NOT NULL DEFAULT 0,
                link_page TEXT DEFAULT 'alerts',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_notif_user ON notifications(user_id, is_read)")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS saved_screeners (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                filters_json TEXT NOT NULL,
                nl_query TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS backtest_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                symbol TEXT NOT NULL,
                strategy_name TEXT NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                initial_capital REAL NOT NULL,
                final_capital REAL NOT NULL,
                return_pct REAL NOT NULL,
                sharpe_ratio REAL,
                max_drawdown_pct REAL NOT NULL,
                win_rate_pct REAL NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_usage_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                endpoint TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT 'internal',
                tokens_used INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                status_code INTEGER NOT NULL DEFAULT 200,
                error_detail TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_created ON api_usage_logs(created_at)")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                action TEXT NOT NULL,
                resource TEXT NOT NULL,
                details TEXT DEFAULT '',
                ip_address TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at)")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS contact_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                subject TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (2, 'multi_user_saas_tables', ?)",
            (now,),
        )


def init_db(db_path: Path | str | None = None) -> None:
    """Initialize database schema and apply all pending migrations."""
    with get_connection(db_path) as conn:
        _run_migrations(conn)


# ---------------------------------------------------------------------------
# App Settings Helpers (Global / Legacy non-secret preferences)
# ---------------------------------------------------------------------------

def get_setting(key: str, default: str = "", db_path: Path | str | None = None) -> str:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default


def set_setting(key: str, value: str, db_path: Path | str | None = None) -> None:
    now = _now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, str(value), now),
        )


# ---------------------------------------------------------------------------
# User Management, Sessions, Preferences, Subscriptions
# ---------------------------------------------------------------------------

def create_user(
    full_name: str,
    email: str,
    password_hash: str,
    role: str = "user",
    is_verified: bool = False,
    verification_token: str | None = None,
    subscription_plan: str = "free",
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    now = _now_iso()
    email_norm = email.strip().lower()
    plan_cfg = SUBSCRIPTION_PLANS.get(subscription_plan, SUBSCRIPTION_PLANS["free"])
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO users (
                full_name, email, password_hash, role, is_verified,
                verification_token, is_active, subscription_plan, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
            """,
            (
                full_name.strip(),
                email_norm,
                password_hash,
                role,
                1 if is_verified else 0,
                verification_token,
                subscription_plan,
                now,
                now,
            ),
        )
        uid = int(cur.lastrowid)

        # Provision isolated workspace defaults
        conn.execute(
            """
            INSERT INTO user_preferences (user_id, updated_at)
            VALUES (?, ?)
            """,
            (uid, now),
        )
        conn.execute(
            """
            INSERT INTO subscriptions (user_id, plan_code, status, ai_daily_limit, max_watchlists, max_alerts, started_at, updated_at)
            VALUES (?, ?, 'active', ?, ?, ?, ?, ?)
            """,
            (
                uid,
                subscription_plan,
                int(plan_cfg["ai_daily_limit"]),
                int(plan_cfg["max_watchlists"]),
                int(plan_cfg["max_alerts"]),
                now,
                now,
            ),
        )
        # Default watchlist with core Indian bluechips
        wcur = conn.execute(
            "INSERT INTO watchlists (user_id, name, created_at) VALUES (?, 'Core NIFTY Watchlist', ?)",
            (uid, now),
        )
        wid = int(wcur.lastrowid)
        conn.execute(
            "UPDATE user_preferences SET default_watchlist_id = ? WHERE user_id = ?",
            (wid, uid),
        )
        for sym, cname in [
            ("RELIANCE.NS", "Reliance Industries Ltd"),
            ("TCS.NS", "Tata Consultancy Services Ltd"),
            ("HDFCBANK.NS", "HDFC Bank Ltd"),
            ("INFY.NS", "Infosys Ltd"),
        ]:
            conn.execute(
                "INSERT INTO watchlist_stocks (watchlist_id, symbol, company_name, added_at) VALUES (?, ?, ?, ?)",
                (wid, sym, cname, now),
            )
        # Default paper trading account (₹10,00,000 virtual capital)
        conn.execute(
            """
            INSERT INTO paper_accounts (user_id, initial_capital, cash_balance, slippage_bps, brokerage_pct, updated_at)
            VALUES (?, 1000000.0, 1000000.0, 5.0, 0.03, ?)
            """,
            (uid, now),
        )

        row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
        return dict(row)


def get_user_by_email(email: str, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def verify_user_by_token(token: str, db_path: Path | str | None = None) -> dict[str, Any] | None:
    now = _now_iso()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE verification_token = ? AND email != ?",
            (token, LEGACY_SYSTEM_EMAIL),
        ).fetchone()
        if not row:
            return None
        conn.execute(
            "UPDATE users SET is_verified = 1, verification_token = NULL, updated_at = ? WHERE id = ?",
            (now, row["id"]),
        )
        updated = conn.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()
        return dict(updated)


def update_user_profile(
    user_id: int,
    full_name: str | None = None,
    profile_image: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    now = _now_iso()
    with get_connection(db_path) as conn:
        if full_name is not None:
            conn.execute(
                "UPDATE users SET full_name = ?, updated_at = ? WHERE id = ?",
                (full_name.strip(), now, user_id),
            )
        if profile_image is not None:
            conn.execute(
                "UPDATE users SET profile_image = ?, updated_at = ? WHERE id = ?",
                (profile_image.strip(), now, user_id),
            )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def update_user_password(user_id: int, new_hash: str, db_path: Path | str | None = None) -> None:
    now = _now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
            (new_hash, now, user_id),
        )


def delete_user_account(user_id: int, db_path: Path | str | None = None) -> None:
    if user_id == LEGACY_SYSTEM_USER_ID:
        raise ValueError("Cannot delete internal system workspace.")
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))


def create_session(
    user_id: int,
    token_hash: str,
    expires_at: str,
    remember_me: bool = False,
    user_agent: str = "",
    ip_address: str = "",
    db_path: Path | str | None = None,
) -> int:
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO user_sessions (
                user_id, token_hash, user_agent, ip_address, remember_me, expires_at, revoked, created_at, last_seen_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (user_id, token_hash, user_agent[:250], ip_address[:64], 1 if remember_me else 0, expires_at, now, now),
        )
        conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (_now_iso(), user_id))
        return int(cur.lastrowid)


def get_session_with_user(token_hash: str, db_path: Path | str | None = None) -> dict[str, Any] | None:
    now_utc = _utc_now_iso()
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT s.id AS session_id, s.user_id, s.expires_at, s.revoked, s.remember_me,
                   s.user_agent, s.ip_address, s.created_at AS session_created_at,
                   u.full_name, u.email, u.role, u.is_verified, u.is_active, u.subscription_plan,
                   u.profile_image, u.created_at AS user_created_at, u.last_login_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ? AND s.revoked = 0 AND s.expires_at > ? AND u.is_active = 1
            """,
            (token_hash, now_utc),
        ).fetchone()
        if not row:
            return None
        conn.execute("UPDATE user_sessions SET last_seen_at = ? WHERE id = ?", (now_utc, row["session_id"]))
        return dict(row)


def list_user_sessions(user_id: int, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    now_utc = _utc_now_iso()
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, user_agent, ip_address, remember_me, expires_at, created_at, last_seen_at
            FROM user_sessions
            WHERE user_id = ? AND revoked = 0 AND expires_at > ?
            ORDER BY last_seen_at DESC
            """,
            (user_id, now_utc),
        ).fetchall()
        return [dict(r) for r in rows]


def revoke_session(token_hash: str, db_path: Path | str | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute("UPDATE user_sessions SET revoked = 1 WHERE token_hash = ?", (token_hash,))


def revoke_other_sessions(user_id: int, current_token_hash: str, db_path: Path | str | None = None) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE user_sessions SET revoked = 1 WHERE user_id = ? AND token_hash != ?",
            (user_id, current_token_hash),
        )
        return cur.rowcount


def revoke_all_user_sessions(user_id: int, db_path: Path | str | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute("UPDATE user_sessions SET revoked = 1 WHERE user_id = ?", (user_id,))


def record_login_attempt(email: str, ip_address: str, success: bool, db_path: Path | str | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO login_attempts (email, ip_address, success, attempted_at) VALUES (?, ?, ?, ?)",
            (email.strip().lower(), ip_address[:64], 1 if success else 0, _utc_now_iso()),
        )


def count_recent_failed_logins(email: str, window_since_utc: str, db_path: Path | str | None = None) -> int:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM login_attempts
            WHERE email = ? AND success = 0 AND attempted_at >= ?
            """,
            (email.strip().lower(), window_since_utc),
        ).fetchone()
        return int(row["cnt"]) if row else 0


def create_password_reset_token(
    user_id: int, token_hash: str, expires_at_utc: str, db_path: Path | str | None = None
) -> None:
    with get_connection(db_path) as conn:
        # Invalidate previous unused tokens for this user
        conn.execute("UPDATE password_reset_tokens SET used = 1 WHERE user_id = ? AND used = 0", (user_id,))
        conn.execute(
            "INSERT INTO password_reset_tokens (user_id, token_hash, expires_at, used, created_at) VALUES (?, ?, ?, 0, ?)",
            (user_id, token_hash, expires_at_utc, _utc_now_iso()),
        )


def consume_password_reset_token(token_hash: str, new_password_hash: str, db_path: Path | str | None = None) -> int | None:
    now_utc = _utc_now_iso()
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM password_reset_tokens
            WHERE token_hash = ? AND used = 0 AND expires_at > ?
            """,
            (token_hash, now_utc),
        ).fetchone()
        if not row:
            return None
        uid = int(row["user_id"])
        conn.execute("UPDATE password_reset_tokens SET used = 1 WHERE id = ?", (row["id"],))
        conn.execute("UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?", (new_password_hash, _now_iso(), uid))
        conn.execute("UPDATE user_sessions SET revoked = 1 WHERE user_id = ?", (uid,))
        return uid


def get_user_preferences(user_id: int, db_path: Path | str | None = None) -> dict[str, Any]:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM user_preferences WHERE user_id = ?", (user_id,)).fetchone()
        if row:
            d = dict(row)
            d["demo_mode"] = bool(d.get("demo_mode", 0))
            return d
        now = _now_iso()
        conn.execute("INSERT OR IGNORE INTO user_preferences (user_id, updated_at) VALUES (?, ?)", (user_id, now))
        row = conn.execute("SELECT * FROM user_preferences WHERE user_id = ?", (user_id,)).fetchone()
        d = dict(row)
        d["demo_mode"] = bool(d.get("demo_mode", 0))
        return d


def update_user_preferences(user_id: int, updates: dict[str, Any], db_path: Path | str | None = None) -> dict[str, Any]:
    allowed = {
        "default_market",
        "preferred_timeframe",
        "preferred_language",
        "default_watchlist_id",
        "dashboard_layout",
        "theme",
        "ai_language",
        "ai_detail_level",
        "ai_research_timeframe",
        "default_capital",
        "default_risk_pct",
        "demo_mode",
    }
    clean = {k: v for k, v in updates.items() if k in allowed and v is not None}
    if "demo_mode" in clean:
        clean["demo_mode"] = 1 if clean["demo_mode"] else 0
    if not clean:
        return get_user_preferences(user_id, db_path=db_path)

    get_user_preferences(user_id, db_path=db_path)
    clean["updated_at"] = _now_iso()
    assignments = ", ".join(f"{k} = ?" for k in clean.keys())
    values = list(clean.values()) + [user_id]
    with get_connection(db_path) as conn:
        conn.execute(f"UPDATE user_preferences SET {assignments} WHERE user_id = ?", values)
    return get_user_preferences(user_id, db_path=db_path)


def get_user_subscription(user_id: int, db_path: Path | str | None = None) -> dict[str, Any]:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM subscriptions WHERE user_id = ?", (user_id,)).fetchone()
        if row:
            return dict(row)
        now = _now_iso()
        cfg = SUBSCRIPTION_PLANS["free"]
        conn.execute(
            """
            INSERT OR IGNORE INTO subscriptions (user_id, plan_code, status, ai_daily_limit, max_watchlists, max_alerts, started_at, updated_at)
            VALUES (?, 'free', 'active', ?, ?, ?, ?, ?)
            """,
            (user_id, int(cfg["ai_daily_limit"]), int(cfg["max_watchlists"]), int(cfg["max_alerts"]), now, now),
        )
        return dict(conn.execute("SELECT * FROM subscriptions WHERE user_id = ?", (user_id,)).fetchone())


# ---------------------------------------------------------------------------
# Watchlists CRUD (User Isolated)
# ---------------------------------------------------------------------------

def get_user_watchlists(user_id: int, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        wls = conn.execute(
            "SELECT * FROM watchlists WHERE user_id = ? ORDER BY id ASC", (user_id,)
        ).fetchall()
        out: list[dict[str, Any]] = []
        for w in wls:
            stocks = conn.execute(
                "SELECT id, symbol, company_name, added_at FROM watchlist_stocks WHERE watchlist_id = ? ORDER BY id ASC",
                (w["id"],),
            ).fetchall()
            out.append({**dict(w), "stocks": [dict(s) for s in stocks]})
        return out


def create_watchlist(user_id: int, name: str, db_path: Path | str | None = None) -> dict[str, Any]:
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO watchlists (user_id, name, created_at) VALUES (?, ?, ?)",
            (user_id, name.strip(), now),
        )
        wid = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM watchlists WHERE id = ?", (wid,)).fetchone()
        return {**dict(row), "stocks": []}


def add_stock_to_watchlist(
    user_id: int, watchlist_id: int, symbol: str, company_name: str, db_path: Path | str | None = None
) -> None:
    now = _now_iso()
    with get_connection(db_path) as conn:
        own = conn.execute(
            "SELECT id FROM watchlists WHERE id = ? AND user_id = ?", (watchlist_id, user_id)
        ).fetchone()
        if not own:
            raise PermissionError("Watchlist not found or access denied.")
        conn.execute(
            """
            INSERT OR IGNORE INTO watchlist_stocks (watchlist_id, symbol, company_name, added_at)
            VALUES (?, ?, ?, ?)
            """,
            (watchlist_id, symbol.strip().upper(), company_name, now),
        )


def remove_stock_from_watchlist(
    user_id: int, watchlist_id: int, symbol: str, db_path: Path | str | None = None
) -> None:
    with get_connection(db_path) as conn:
        own = conn.execute(
            "SELECT id FROM watchlists WHERE id = ? AND user_id = ?", (watchlist_id, user_id)
        ).fetchone()
        if not own:
            raise PermissionError("Watchlist not found or access denied.")
        conn.execute(
            "DELETE FROM watchlist_stocks WHERE watchlist_id = ? AND symbol = ?",
            (watchlist_id, symbol.strip().upper()),
        )


def delete_watchlist(user_id: int, watchlist_id: int, db_path: Path | str | None = None) -> None:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM watchlists WHERE id = ? AND user_id = ?", (watchlist_id, user_id))
        if cur.rowcount == 0:
            raise PermissionError("Watchlist not found or access denied.")


# ---------------------------------------------------------------------------
# Portfolio CRUD (User Isolated; user_id=1 default for legacy tests)
# ---------------------------------------------------------------------------

def upsert_portfolio_buy(
    symbol: str,
    company_name: str,
    quantity: float,
    price: float,
    exchange: str = "NSE",
    fees: float = 0.0,
    tx_date: str | None = None,
    notes: str = "",
    db_path: Path | str | None = None,
    user_id: int = LEGACY_SYSTEM_USER_ID,
) -> None:
    """Record a BUY transaction and update weighted average holding in SQLite."""
    if quantity <= 0 or price <= 0:
        raise ValueError("Quantity and purchase price must be positive.")

    now = _now_iso()
    effective_date = tx_date or datetime.now().strftime("%Y-%m-%d")
    symbol = symbol.strip().upper()

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM portfolio_holdings WHERE user_id = ? AND symbol = ?", (user_id, symbol)
        ).fetchone()

        if existing:
            old_qty = float(existing["quantity"])
            old_avg = float(existing["avg_buy_price"])
            new_qty = old_qty + quantity
            new_avg = ((old_qty * old_avg) + (quantity * price)) / new_qty
            conn.execute(
                """
                UPDATE portfolio_holdings
                SET company_name = ?, exchange = ?, quantity = ?, avg_buy_price = ?, updated_at = ?
                WHERE user_id = ? AND symbol = ?
                """,
                (company_name, exchange, new_qty, round(new_avg, 4), now, user_id, symbol),
            )
        else:
            conn.execute(
                """
                INSERT INTO portfolio_holdings (user_id, symbol, company_name, exchange, quantity, avg_buy_price, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, symbol, company_name, exchange, quantity, price, now, now),
            )

        conn.execute(
            """
            INSERT INTO portfolio_transactions (user_id, symbol, company_name, tx_type, quantity, price, fees, tx_date, notes, created_at)
            VALUES (?, ?, ?, 'BUY', ?, ?, ?, ?, ?, ?)
            """,
            (user_id, symbol, company_name, quantity, price, fees, effective_date, notes, now),
        )


def update_portfolio_holding(
    symbol: str,
    quantity: float,
    avg_buy_price: float,
    user_id: int = LEGACY_SYSTEM_USER_ID,
    db_path: Path | str | None = None,
) -> None:
    if quantity <= 0 or avg_buy_price <= 0:
        raise ValueError("Quantity and average price must be positive.")
    now = _now_iso()
    sym = symbol.strip().upper()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE portfolio_holdings SET quantity = ?, avg_buy_price = ?, updated_at = ? WHERE user_id = ? AND symbol = ?",
            (quantity, avg_buy_price, now, user_id, sym),
        )
        if cur.rowcount == 0:
            raise ValueError(f"Holding {sym} not found.")


def record_portfolio_sell(
    symbol: str,
    quantity: float,
    price: float,
    fees: float = 0.0,
    tx_date: str | None = None,
    notes: str = "",
    db_path: Path | str | None = None,
    user_id: int = LEGACY_SYSTEM_USER_ID,
) -> None:
    """Record a SELL transaction and reduce/delete the holding."""
    if quantity <= 0 or price <= 0:
        raise ValueError("Quantity and sell price must be positive.")

    now = _now_iso()
    effective_date = tx_date or datetime.now().strftime("%Y-%m-%d")
    symbol = symbol.strip().upper()

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM portfolio_holdings WHERE user_id = ? AND symbol = ?", (user_id, symbol)
        ).fetchone()
        if not existing:
            raise ValueError(f"No existing holding found for {symbol}.")

        old_qty = float(existing["quantity"])
        if quantity > old_qty + 1e-9:
            raise ValueError(f"Cannot sell {quantity} shares; only {old_qty} held.")

        remaining = old_qty - quantity
        company_name = existing["company_name"]
        if remaining <= 1e-9:
            conn.execute("DELETE FROM portfolio_holdings WHERE user_id = ? AND symbol = ?", (user_id, symbol))
        else:
            conn.execute(
                "UPDATE portfolio_holdings SET quantity = ?, updated_at = ? WHERE user_id = ? AND symbol = ?",
                (remaining, now, user_id, symbol),
            )

        conn.execute(
            """
            INSERT INTO portfolio_transactions (user_id, symbol, company_name, tx_type, quantity, price, fees, tx_date, notes, created_at)
            VALUES (?, ?, ?, 'SELL', ?, ?, ?, ?, ?, ?)
            """,
            (user_id, symbol, company_name, quantity, price, fees, effective_date, notes, now),
        )


def delete_portfolio_holding(
    symbol: str, db_path: Path | str | None = None, user_id: int = LEGACY_SYSTEM_USER_ID
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM portfolio_holdings WHERE user_id = ? AND symbol = ?",
            (user_id, symbol.strip().upper()),
        )


def get_portfolio_holdings(
    db_path: Path | str | None = None, user_id: int = LEGACY_SYSTEM_USER_ID
) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM portfolio_holdings WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_portfolio_transactions(
    db_path: Path | str | None = None, user_id: int = LEGACY_SYSTEM_USER_ID
) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM portfolio_transactions WHERE user_id = ? ORDER BY tx_date DESC, id DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Trading Journal CRUD (User Isolated)
# ---------------------------------------------------------------------------

def add_journal_entry(
    symbol: str,
    company_name: str,
    side: str,
    entry_price: float,
    exit_price: float | None,
    quantity: float,
    stop_loss: float | None,
    target_price: float | None,
    trade_date: str,
    exit_date: str | None = None,
    strategy: str = "",
    notes: str = "",
    db_path: Path | str | None = None,
    user_id: int = LEGACY_SYSTEM_USER_ID,
    emotions: str = "",
    mistakes: str = "",
) -> int:
    if entry_price <= 0 or quantity <= 0:
        raise ValueError("Entry price and quantity must be positive.")

    side = side.upper()
    if side not in ("LONG", "SHORT"):
        raise ValueError("Side must be LONG or SHORT.")

    status = "CLOSED" if (exit_price is not None and exit_price > 0) else "OPEN"
    pnl = None
    pnl_pct = None
    if status == "CLOSED" and exit_price is not None:
        if side == "LONG":
            pnl = (exit_price - entry_price) * quantity
            pnl_pct = ((exit_price - entry_price) / entry_price) * 100.0
        else:
            pnl = (entry_price - exit_price) * quantity
            pnl_pct = ((entry_price - exit_price) / entry_price) * 100.0

    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO trading_journal (
                user_id, symbol, company_name, side, entry_price, exit_price, quantity,
                stop_loss, target_price, pnl, pnl_pct, status, trade_date,
                exit_date, strategy, emotions, mistakes, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                symbol.strip().upper(),
                company_name,
                side,
                entry_price,
                exit_price if status == "CLOSED" else None,
                quantity,
                stop_loss,
                target_price,
                round(pnl, 2) if pnl is not None else None,
                round(pnl_pct, 2) if pnl_pct is not None else None,
                status,
                trade_date,
                exit_date if status == "CLOSED" else None,
                strategy,
                emotions,
                mistakes,
                notes,
                now,
            ),
        )
        return int(cur.lastrowid)


def get_journal_entries(
    db_path: Path | str | None = None, user_id: int = LEGACY_SYSTEM_USER_ID
) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM trading_journal WHERE user_id = ? ORDER BY trade_date DESC, id DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def delete_journal_entry(
    entry_id: int, db_path: Path | str | None = None, user_id: int = LEGACY_SYSTEM_USER_ID
) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM trading_journal WHERE id = ? AND user_id = ?", (entry_id, user_id))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Price & Technical Alerts + Notifications CRUD (User Isolated)
# ---------------------------------------------------------------------------

def add_alert(
    symbol: str,
    company_name: str,
    condition_type: str,
    threshold_value: float,
    notes: str = "",
    db_path: Path | str | None = None,
    user_id: int = LEGACY_SYSTEM_USER_ID,
) -> int:
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO price_alerts (
                user_id, symbol, company_name, condition_type, threshold_value,
                is_active, triggered, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, 1, 0, ?, ?)
            """,
            (user_id, symbol.strip().upper(), company_name, condition_type, threshold_value, notes, now),
        )
        return int(cur.lastrowid)


def get_alerts(
    active_only: bool = False,
    db_path: Path | str | None = None,
    user_id: int | None = LEGACY_SYSTEM_USER_ID,
) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        if user_id is None:
            if active_only:
                rows = conn.execute("SELECT * FROM price_alerts WHERE is_active = 1 ORDER BY id DESC").fetchall()
            else:
                rows = conn.execute("SELECT * FROM price_alerts ORDER BY id DESC").fetchall()
        else:
            if active_only:
                rows = conn.execute(
                    "SELECT * FROM price_alerts WHERE user_id = ? AND is_active = 1 ORDER BY id DESC",
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM price_alerts WHERE user_id = ? ORDER BY id DESC",
                    (user_id,),
                ).fetchall()
        return [dict(r) for r in rows]


def update_alert_status(
    alert_id: int,
    last_observed_value: float | None,
    triggered: bool,
    db_path: Path | str | None = None,
) -> None:
    now = _now_iso()
    with get_connection(db_path) as conn:
        if triggered:
            conn.execute(
                """
                UPDATE price_alerts
                SET triggered = 1, is_active = 0, last_checked_at = ?,
                    last_observed_value = ?, triggered_at = ?
                WHERE id = ?
                """,
                (now, last_observed_value, now, alert_id),
            )
        else:
            conn.execute(
                """
                UPDATE price_alerts
                SET last_checked_at = ?, last_observed_value = ?
                WHERE id = ?
                """,
                (now, last_observed_value, alert_id),
            )


def toggle_alert_active(
    alert_id: int, is_active: bool, user_id: int = LEGACY_SYSTEM_USER_ID, db_path: Path | str | None = None
) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE price_alerts SET is_active = ? WHERE id = ? AND user_id = ?",
            (1 if is_active else 0, alert_id, user_id),
        )
        return cur.rowcount > 0


def reset_alert(
    alert_id: int, db_path: Path | str | None = None, user_id: int = LEGACY_SYSTEM_USER_ID
) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE price_alerts
            SET is_active = 1, triggered = 0, triggered_at = NULL
            WHERE id = ? AND user_id = ?
            """,
            (alert_id, user_id),
        )
        return cur.rowcount > 0


def delete_alert(
    alert_id: int, db_path: Path | str | None = None, user_id: int = LEGACY_SYSTEM_USER_ID
) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM price_alerts WHERE id = ? AND user_id = ?", (alert_id, user_id))
        return cur.rowcount > 0


def create_notification(
    user_id: int,
    title: str,
    message: str,
    category: str = "alert",
    link_page: str = "alerts",
    db_path: Path | str | None = None,
) -> int:
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO notifications (user_id, title, message, category, is_read, link_page, created_at)
            VALUES (?, ?, ?, ?, 0, ?, ?)
            """,
            (user_id, title, message, category, link_page, now),
        )
        return int(cur.lastrowid)


def get_notifications(user_id: int, limit: int = 30, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM notifications WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def mark_notifications_read(user_id: int, notification_id: int | None = None, db_path: Path | str | None = None) -> None:
    with get_connection(db_path) as conn:
        if notification_id is not None:
            conn.execute("UPDATE notifications SET is_read = 1 WHERE id = ? AND user_id = ?", (notification_id, user_id))
        else:
            conn.execute("UPDATE notifications SET is_read = 1 WHERE user_id = ?", (user_id,))


# ---------------------------------------------------------------------------
# AI Conversations & Messages + Legacy Chat History
# ---------------------------------------------------------------------------

def append_chat_message(
    role: str, content: str, session_id: str = "default", db_path: Path | str | None = None, user_id: int = LEGACY_SYSTEM_USER_ID
) -> None:
    now = _now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO chat_history (user_id, session_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, session_id, role, content, now),
        )


def get_chat_history(
    session_id: str = "default", limit: int = 50, db_path: Path | str | None = None, user_id: int = LEGACY_SYSTEM_USER_ID
) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT role, content, created_at FROM chat_history
            WHERE user_id = ? AND session_id = ?
            ORDER BY id DESC LIMIT ?
            """,
            (user_id, session_id, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]


def clear_chat_history(
    session_id: str = "default", db_path: Path | str | None = None, user_id: int = LEGACY_SYSTEM_USER_ID
) -> None:
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM chat_history WHERE user_id = ? AND session_id = ?", (user_id, session_id))


def create_ai_conversation(
    user_id: int, title: str = "New Copilot Session", mode: str = "chat", db_path: Path | str | None = None
) -> dict[str, Any]:
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO ai_conversations (user_id, title, mode, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, title.strip() or "New Copilot Session", mode, now, now),
        )
        cid = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM ai_conversations WHERE id = ?", (cid,)).fetchone()
        return dict(row)


def list_ai_conversations(user_id: int, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM ai_conversations WHERE user_id = ? ORDER BY updated_at DESC, id DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_ai_conversation(user_id: int, conversation_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM ai_conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        return dict(row) if row else None


def rename_ai_conversation(
    user_id: int, conversation_id: int, title: str, db_path: Path | str | None = None
) -> dict[str, Any] | None:
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE ai_conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
            (title.strip(), now, conversation_id, user_id),
        )
        if cur.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM ai_conversations WHERE id = ?", (conversation_id,)).fetchone()
        return dict(row)


def delete_ai_conversation(user_id: int, conversation_id: int, db_path: Path | str | None = None) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM ai_conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
        return cur.rowcount > 0


def append_ai_message(
    user_id: int,
    conversation_id: int,
    role: str,
    content: str,
    tool_calls: list[Any] | None = None,
    agent_trace: list[Any] | None = None,
    sources: list[str] | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    now = _now_iso()
    with get_connection(db_path) as conn:
        conv = conn.execute(
            "SELECT id FROM ai_conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if not conv:
            raise PermissionError("Conversation not found or access denied.")
        cur = conn.execute(
            """
            INSERT INTO ai_messages (
                conversation_id, user_id, role, content, tool_calls_json, agent_trace_json, sources_json, is_saved, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                conversation_id,
                user_id,
                role,
                content,
                json.dumps(tool_calls or []),
                json.dumps(agent_trace or []),
                json.dumps(sources or []),
                now,
            ),
        )
        conn.execute("UPDATE ai_conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        row = conn.execute("SELECT * FROM ai_messages WHERE id = ?", (cur.lastrowid,)).fetchone()
        return _hydrate_ai_message(dict(row))


def _hydrate_ai_message(row: dict[str, Any]) -> dict[str, Any]:
    row["tool_calls"] = json.loads(row.pop("tool_calls_json", "[]") or "[]")
    row["agent_trace"] = json.loads(row.pop("agent_trace_json", "[]") or "[]")
    row["sources"] = json.loads(row.pop("sources_json", "[]") or "[]")
    row["is_saved"] = bool(row.get("is_saved", 0))
    return row


def get_ai_messages(
    user_id: int, conversation_id: int, limit: int = 100, db_path: Path | str | None = None
) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        conv = conn.execute(
            "SELECT id FROM ai_conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if not conv:
            raise PermissionError("Conversation not found or access denied.")
        rows = conn.execute(
            """
            SELECT * FROM ai_messages
            WHERE conversation_id = ? AND user_id = ?
            ORDER BY id ASC LIMIT ?
            """,
            (conversation_id, user_id, limit),
        ).fetchall()
        return [_hydrate_ai_message(dict(r)) for r in rows]


def toggle_saved_ai_message(user_id: int, message_id: int, saved: bool, db_path: Path | str | None = None) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE ai_messages SET is_saved = ? WHERE id = ? AND user_id = ?",
            (1 if saved else 0, message_id, user_id),
        )
        return cur.rowcount > 0


def clear_ai_conversation_messages(user_id: int, conversation_id: int, db_path: Path | str | None = None) -> None:
    with get_connection(db_path) as conn:
        conv = conn.execute(
            "SELECT id FROM ai_conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if not conv:
            raise PermissionError("Conversation not found or access denied.")
        conn.execute("DELETE FROM ai_messages WHERE conversation_id = ? AND user_id = ?", (conversation_id, user_id))


def get_last_user_message_and_trim_tail(
    user_id: int, conversation_id: int, db_path: Path | str | None = None
) -> str | None:
    """Return the latest user message content and remove any trailing assistant messages after it."""
    with get_connection(db_path) as conn:
        conv = conn.execute(
            "SELECT id FROM ai_conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if not conv:
            raise PermissionError("Conversation not found or access denied.")
        last_user = conn.execute(
            """
            SELECT id, content FROM ai_messages
            WHERE conversation_id = ? AND user_id = ? AND role = 'user'
            ORDER BY id DESC LIMIT 1
            """,
            (conversation_id, user_id),
        ).fetchone()
        if not last_user:
            return None
        conn.execute(
            "DELETE FROM ai_messages WHERE conversation_id = ? AND user_id = ? AND id > ?",
            (conversation_id, user_id, int(last_user["id"])),
        )
        return str(last_user["content"])



# ---------------------------------------------------------------------------
# Saved Analyses, Saved Screeners, Backtest Results, Logs, Contact
# ---------------------------------------------------------------------------

def save_analysis(
    user_id: int,
    symbol: str,
    company_name: str,
    timeframe: str,
    title: str,
    summary: str,
    data: dict[str, Any],
    db_path: Path | str | None = None,
) -> int:
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO saved_analyses (user_id, symbol, company_name, timeframe, title, summary, data_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, symbol.strip().upper(), company_name, timeframe, title, summary, json.dumps(data), now),
        )
        return int(cur.lastrowid)


def get_saved_analyses(user_id: int, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM saved_analyses WHERE user_id = ? ORDER BY id DESC", (user_id,)
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["data"] = json.loads(d.pop("data_json", "{}") or "{}")
            out.append(d)
        return out


def delete_saved_analysis(user_id: int, analysis_id: int, db_path: Path | str | None = None) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM saved_analyses WHERE id = ? AND user_id = ?", (analysis_id, user_id))
        return cur.rowcount > 0


def save_screener(
    user_id: int, name: str, filters: dict[str, Any], nl_query: str = "", db_path: Path | str | None = None
) -> int:
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO saved_screeners (user_id, name, filters_json, nl_query, created_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, name.strip(), json.dumps(filters), nl_query, now),
        )
        return int(cur.lastrowid)


def get_saved_screeners(user_id: int, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM saved_screeners WHERE user_id = ? ORDER BY id DESC", (user_id,)
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["filters"] = json.loads(d.pop("filters_json", "{}") or "{}")
            out.append(d)
        return out


def delete_saved_screener(user_id: int, screener_id: int, db_path: Path | str | None = None) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM saved_screeners WHERE id = ? AND user_id = ?", (screener_id, user_id))
        return cur.rowcount > 0


def save_backtest_result(
    user_id: int,
    symbol: str,
    strategy_name: str,
    start_date: str,
    end_date: str,
    initial_capital: float,
    final_capital: float,
    return_pct: float,
    sharpe_ratio: float | None,
    max_drawdown_pct: float,
    win_rate_pct: float,
    result_summary: dict[str, Any],
    db_path: Path | str | None = None,
) -> int:
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO backtest_results (
                user_id, symbol, strategy_name, start_date, end_date,
                initial_capital, final_capital, return_pct, sharpe_ratio,
                max_drawdown_pct, win_rate_pct, result_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id, symbol, strategy_name, start_date, end_date,
                initial_capital, final_capital, return_pct, sharpe_ratio,
                max_drawdown_pct, win_rate_pct, json.dumps(result_summary), now,
            ),
        )
        return int(cur.lastrowid)


def get_backtest_results(user_id: int, limit: int = 20, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM backtest_results WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = json.loads(d.pop("result_json", "{}") or "{}")
            out.append(d)
        return out


def log_api_usage(
    endpoint: str,
    user_id: int | None = None,
    provider: str = "internal",
    tokens_used: int = 0,
    latency_ms: int = 0,
    status_code: int = 200,
    error_detail: str = "",
    db_path: Path | str | None = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO api_usage_logs (user_id, endpoint, provider, tokens_used, latency_ms, status_code, error_detail, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, endpoint, provider, tokens_used, latency_ms, status_code, error_detail[:500], _utc_now_iso()),
        )


def log_audit_event(
    action: str,
    resource: str,
    user_id: int | None = None,
    details: str = "",
    ip_address: str = "",
    db_path: Path | str | None = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO audit_logs (user_id, action, resource, details, ip_address, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, action, resource, details[:500], ip_address[:64], _utc_now_iso()),
        )


def save_contact_message(
    name: str, email: str, subject: str, message: str, db_path: Path | str | None = None
) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO contact_messages (name, email, subject, message, created_at) VALUES (?, ?, ?, ?, ?)",
            (name.strip(), email.strip(), subject.strip(), message.strip(), _now_iso()),
        )
        return int(cur.lastrowid)


# ---------------------------------------------------------------------------
# Admin Queries
# ---------------------------------------------------------------------------

def admin_list_users(search: str = "", db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        q = f"%{search.strip().lower()}%"
        if search.strip():
            rows = conn.execute(
                """
                SELECT id, full_name, email, role, is_verified, is_active, subscription_plan, last_login_at, created_at
                FROM users
                WHERE email != ? AND (LOWER(email) LIKE ? OR LOWER(full_name) LIKE ?)
                ORDER BY id DESC
                """,
                (LEGACY_SYSTEM_EMAIL, q, q),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, full_name, email, role, is_verified, is_active, subscription_plan, last_login_at, created_at
                FROM users WHERE email != ? ORDER BY id DESC
                """,
                (LEGACY_SYSTEM_EMAIL,),
            ).fetchall()
        return [dict(r) for r in rows]


def admin_update_user_status(user_id: int, is_active: bool, db_path: Path | str | None = None) -> None:
    if user_id == LEGACY_SYSTEM_USER_ID:
        raise ValueError("Cannot modify internal workspace.")
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE users SET is_active = ?, updated_at = ? WHERE id = ?",
            (1 if is_active else 0, _now_iso(), user_id),
        )
        if not is_active:
            conn.execute("UPDATE user_sessions SET revoked = 1 WHERE user_id = ?", (user_id,))


def admin_update_user_role(user_id: int, role: str, db_path: Path | str | None = None) -> None:
    if role not in ("user", "analyst", "admin"):
        raise ValueError("Invalid role.")
    if user_id == LEGACY_SYSTEM_USER_ID:
        raise ValueError("Cannot modify internal workspace.")
    with get_connection(db_path) as conn:
        conn.execute("UPDATE users SET role = ?, updated_at = ? WHERE id = ?", (role, _now_iso(), user_id))


def admin_update_user_plan(user_id: int, plan_code: str, db_path: Path | str | None = None) -> None:
    if plan_code not in SUBSCRIPTION_PLANS:
        raise ValueError("Invalid subscription plan.")
    cfg = SUBSCRIPTION_PLANS[plan_code]
    now = _now_iso()
    with get_connection(db_path) as conn:
        conn.execute("UPDATE users SET subscription_plan = ?, updated_at = ? WHERE id = ?", (plan_code, now, user_id))
        conn.execute(
            """
            INSERT INTO subscriptions (user_id, plan_code, status, ai_daily_limit, max_watchlists, max_alerts, started_at, updated_at)
            VALUES (?, ?, 'active', ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                plan_code = excluded.plan_code,
                ai_daily_limit = excluded.ai_daily_limit,
                max_watchlists = excluded.max_watchlists,
                max_alerts = excluded.max_alerts,
                updated_at = excluded.updated_at
            """,
            (user_id, plan_code, int(cfg["ai_daily_limit"]), int(cfg["max_watchlists"]), int(cfg["max_alerts"]), now, now),
        )


def admin_get_metrics(db_path: Path | str | None = None) -> dict[str, Any]:
    with get_connection(db_path) as conn:
        total_users = conn.execute(
            "SELECT COUNT(*) FROM users WHERE email != ?", (LEGACY_SYSTEM_EMAIL,)
        ).fetchone()[0]
        active_users = conn.execute(
            "SELECT COUNT(*) FROM users WHERE email != ? AND is_active = 1", (LEGACY_SYSTEM_EMAIL,)
        ).fetchone()[0]
        verified_users = conn.execute(
            "SELECT COUNT(*) FROM users WHERE email != ? AND is_verified = 1", (LEGACY_SYSTEM_EMAIL,)
        ).fetchone()[0]
        active_sessions = conn.execute(
            "SELECT COUNT(*) FROM user_sessions WHERE revoked = 0 AND expires_at > ?", (_utc_now_iso(),)
        ).fetchone()[0]
        ai_requests = conn.execute(
            "SELECT COUNT(*) FROM api_usage_logs WHERE endpoint LIKE '%assistant%' OR endpoint LIKE '%copilot%' OR provider = 'openai'"
        ).fetchone()[0]
        ai_tokens = conn.execute("SELECT COALESCE(SUM(tokens_used), 0) FROM api_usage_logs").fetchone()[0]
        error_count = conn.execute("SELECT COUNT(*) FROM api_usage_logs WHERE status_code >= 400").fetchone()[0]
        recent_errors = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM api_usage_logs WHERE status_code >= 400 ORDER BY id DESC LIMIT 20"
            ).fetchall()
        ]
        recent_audit = [
            dict(r)
            for r in conn.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT 25").fetchall()
        ]
        plan_breakdown = [
            dict(r)
            for r in conn.execute(
                "SELECT subscription_plan AS plan, COUNT(*) AS count FROM users WHERE email != ? GROUP BY subscription_plan",
                (LEGACY_SYSTEM_EMAIL,),
            ).fetchall()
        ]
        return {
            "total_users": int(total_users),
            "active_users": int(active_users),
            "verified_users": int(verified_users),
            "active_sessions": int(active_sessions),
            "ai_requests": int(ai_requests),
            "ai_tokens": int(ai_tokens),
            "error_count": int(error_count),
            "recent_errors": recent_errors,
            "recent_audit": recent_audit,
            "plan_breakdown": plan_breakdown,
        }
