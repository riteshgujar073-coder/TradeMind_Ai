"""
Tests for Authentication, User Isolation, and TradeMind AI Copilot Tool Calling.
Run with: python -m pytest -v
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import api_server
import copilot_engine
import database as db


@pytest.fixture()
def isolated_client(tmp_path, monkeypatch):
    test_db = tmp_path / "auth_copilot_test.db"
    monkeypatch.setattr(db, "DATABASE_PATH", test_db)
    monkeypatch.setattr("config.DATABASE_PATH", test_db)
    db.init_db(test_db)
    # Clear any env AI keys during deterministic tests unless explicitly patched
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    api_server._SESSION_KEYS["gemini"] = ""
    api_server._SESSION_KEYS["openai"] = ""
    return TestClient(api_server.app), test_db


def test_registration_login_logout_and_password_reset(isolated_client):
    client, _ = isolated_client

    # Duplicate / weak password checks
    bad_pw = client.post(
        "/api/auth/register",
        json={
            "full_name": "Test User",
            "email": "alice@example.com",
            "password": "weak",
            "confirm_password": "weak",
            "accept_terms": True,
        },
    )
    assert bad_pw.status_code == 400

    # Successful registration sets cookie & authenticates user
    reg = client.post(
        "/api/auth/register",
        json={
            "full_name": "Alice Trader",
            "email": "alice@example.com",
            "password": "Password@123",
            "confirm_password": "Password@123",
            "accept_terms": True,
        },
    )
    assert reg.status_code == 200
    assert reg.json()["user"]["email"] == "alice@example.com"

    # Duplicate email rejected
    dup = client.post(
        "/api/auth/register",
        json={
            "full_name": "Alice Duplicate",
            "email": "alice@example.com",
            "password": "Password@123",
            "confirm_password": "Password@123",
            "accept_terms": True,
        },
    )
    assert dup.status_code == 400
    assert "already exists" in dup.json()["detail"].lower()

    # /api/auth/me works while logged in
    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["user"]["full_name"] == "Alice Trader"

    # Logout clears session
    out = client.post("/api/auth/logout")
    assert out.status_code == 200
    assert client.get("/api/auth/me").status_code == 401

    # Login with Remember Me
    login = client.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "Password@123", "remember_me": True},
    )
    assert login.status_code == 200
    assert login.json()["remember_me"] is True
    assert client.get("/api/auth/me").status_code == 200

    # Forgot & Reset Password
    forgot = client.post("/api/auth/forgot-password", json={"email": "alice@example.com"})
    assert forgot.status_code == 200
    tok = forgot.json()["dev_reset_token"]
    assert tok

    reset = client.post(
        "/api/auth/reset-password",
        json={"token": tok, "new_password": "NewPassword@456", "confirm_password": "NewPassword@456"},
    )
    assert reset.status_code == 200

    # Old password fails, new password succeeds
    assert (
        client.post("/api/auth/login", json={"email": "alice@example.com", "password": "Password@123"}).status_code
        == 401
    )
    assert (
        client.post("/api/auth/login", json={"email": "alice@example.com", "password": "NewPassword@456"}).status_code
        == 200
    )


def test_user_isolated_copilot_conversations_and_crud(isolated_client):
    client_a, _ = isolated_client
    client_b = TestClient(api_server.app)

    # Register Alice & Bob in separate TestClients (isolated cookies)
    r_a = client_a.post(
        "/api/auth/register",
        json={
            "full_name": "Alice User",
            "email": "alice2@example.com",
            "password": "Password@123",
            "confirm_password": "Password@123",
            "accept_terms": True,
        },
    )
    assert r_a.status_code == 200

    r_b = client_b.post(
        "/api/auth/register",
        json={
            "full_name": "Bob User",
            "email": "bob@example.com",
            "password": "Password@123",
            "confirm_password": "Password@123",
            "accept_terms": True,
        },
    )
    assert r_b.status_code == 200

    # Alice creates a conversation and sends a message (no API key -> returns transparent setup message)
    conv_res = client_a.post("/api/copilot/conversations", json={"title": "New Chat", "mode": "chat"})
    assert conv_res.status_code == 200
    conv_id = conv_res.json()["conversation"]["id"]

    chat_res = client_a.post(
        f"/api/copilot/conversations/{conv_id}/chat?demo_mode=true",
        json={"message": "Analyze Reliance Industries"},
    )
    assert chat_res.status_code == 200
    assert chat_res.json()["ok"] is False
    assert chat_res.json()["error_code"] == "missing_api_key"
    assert len(chat_res.json()["messages"]) == 2
    assert chat_res.json()["conversation"]["title"].startswith("Analyze Reliance")

    # Bob CANNOT see, read, rename, clear, or delete Alice's conversation
    bob_list = client_b.get("/api/copilot/conversations")
    assert bob_list.status_code == 200
    assert all(c["id"] != conv_id for c in bob_list.json()["conversations"])
    assert client_b.get(f"/api/copilot/conversations/{conv_id}/messages").status_code in (403, 404)
    assert client_b.patch(f"/api/copilot/conversations/{conv_id}", json={"title": "Hacked"}).status_code in (403, 404)
    assert client_b.delete(f"/api/copilot/conversations/{conv_id}").status_code in (403, 404)
    assert client_b.delete(f"/api/copilot/conversations/{conv_id}/messages").status_code in (403, 404)
    assert (
        client_b.post(f"/api/copilot/conversations/{conv_id}/chat", json={"message": "Hi"}).status_code in (403, 404)
    )

    # Alice renames, regenerates, clears, and deletes her own conversation
    ren = client_a.patch(f"/api/copilot/conversations/{conv_id}", json={"title": "Reliance Research"})
    assert ren.status_code == 200
    assert ren.json()["conversation"]["title"] == "Reliance Research"

    regen = client_a.post(f"/api/copilot/conversations/{conv_id}/regenerate?demo_mode=true")
    assert regen.status_code == 200
    assert len(regen.json()["messages"]) == 2

    clr = client_a.delete(f"/api/copilot/conversations/{conv_id}/messages")
    assert clr.status_code == 200
    assert clr.json()["messages"] == []

    dlt = client_a.delete(f"/api/copilot/conversations/{conv_id}")
    assert dlt.status_code == 200


def test_copilot_all_12_backend_tools_and_gemini_tool_calling():
    # Verify all 12 backend tool functions execute cleanly
    assert copilot_engine.tool_get_stock_quote("RELIANCE.NS", demo_mode=True)["latest_price"] is not None
    assert len(copilot_engine.tool_search_stock("TCS")["matches"]) > 0
    assert copilot_engine.tool_get_historical_data("TCS.NS", "6 Months", demo_mode=True)["bars_count"] > 0
    assert copilot_engine.tool_calculate_indicators("INFY.NS", "6 Months", demo_mode=True)["rsi_14"] is not None
    assert copilot_engine.tool_analyze_stock("HDFCBANK.NS", "6 Months", demo_mode=True)["setup"] in {
        "BUY SETUP", "SELL SETUP", "HOLD", "WAIT"
    }
    assert copilot_engine.tool_get_fundamental_data("RELIANCE.NS", demo_mode=True)["symbol"] == "RELIANCE.NS"
    comp = copilot_engine.tool_compare_stocks(["TCS.NS", "INFY.NS"], "6 Months", demo_mode=True)
    assert len(comp["comparison"]) == 2
    assert "NIFTY 50" in copilot_engine.tool_get_market_indices(demo_mode=True)["indices"]
    scr = copilot_engine.tool_screen_stocks(["Price above EMA 50"], demo_mode=True)
    assert scr["scanned_count"] > 0
    pos = copilot_engine.tool_calculate_position_size(50000, 1.0, 1000, 950, 1100, "LONG")
    assert pos["recommended_quantity"] == 10
    rr = copilot_engine.tool_calculate_risk_reward(1000, 950, 1100, "LONG")
    assert rr["rr_numeric"] == 2.0

    # Verify Gemini functionCall -> functionResponse -> final answer loop
    first_resp = MagicMock()
    first_resp.status_code = 200
    first_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"functionCall": {"name": "get_stock_quote", "args": {"symbol": "RELIANCE.NS"}}}],
                }
            }
        ]
    }
    second_resp = MagicMock()
    second_resp.status_code = 200
    second_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "Reliance Industries analysis complete based on verified tool data."}],
                }
            }
        ]
    }

    with patch("copilot_engine.requests.post", side_effect=[first_resp, second_resp]) as mock_post:
        res = copilot_engine.run_copilot_chat(
            user_query="Analyze Reliance",
            chat_history=[],
            demo_mode=True,
            gemini_key_override="AIzaTestFakeKeyForUnitTest123",
        )
        assert res["ok"] is True
        assert res["provider"] == "gemini"
        assert len(res["tool_calls"]) == 1
        assert res["tool_calls"][0]["tool"] == "get_stock_quote"
        assert mock_post.call_count == 2
