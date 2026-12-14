"""
Authentication, Authorization, Password Hashing, and Session Security for TradeMind AI.
- Uses memory-hard scrypt password hashing (RFC 7914) via Python stdlib OpenSSL.
- Uses cryptographically random session tokens stored as SHA-256 hashes in SQLite.
- Enforces login brute-force rate limiting, role-based access control (RBAC),
  email verification, and single-use expiring password reset tokens.
- Never allows public registration as admin.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from fastapi import Cookie, Depends, Header, HTTPException, Request, Response, status

import database as db
from config import (
    AUTH_COOKIE_NAME,
    LOGIN_RATE_LIMIT_MAX_ATTEMPTS,
    LOGIN_RATE_LIMIT_WINDOW_MINUTES,
    PASSWORD_RESET_TTL_MINUTES,
    REMEMBER_ME_DAYS,
    SESSION_TTL_HOURS,
    get_api_status_summary,
)

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def validate_email(email: str) -> str:
    clean = (email or "").strip().lower()
    if not clean or len(clean) > 254 or not EMAIL_REGEX.match(clean):
        raise ValueError("Please enter a valid email address.")
    return clean


def validate_password_strength(password: str) -> None:
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    if len(password) > 128:
        raise ValueError("Password must be at most 128 characters long.")
    if not re.search(r"[A-Z]", password):
        raise ValueError("Password must contain at least one uppercase letter.")
    if not re.search(r"[a-z]", password):
        raise ValueError("Password must contain at least one lowercase letter.")
    if not re.search(r"\d", password):
        raise ValueError("Password must contain at least one number.")
    if not re.search(r"[^A-Za-z0-9]", password):
        raise ValueError("Password must contain at least one special character (e.g. !@#$%).")


def hash_password(password: str) -> str:
    """Hash password using memory-hard scrypt (N=16384, r=8, p=1)."""
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return "scrypt$16384$8$1$" + base64.b64encode(salt).decode("ascii") + "$" + base64.b64encode(dk).decode("ascii")


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against stored scrypt hash."""
    if not stored_hash or not stored_hash.startswith("scrypt$"):
        return False
    try:
        _, n_s, r_s, p_s, salt_b64, dk_b64 = stored_hash.split("$", 5)
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(dk_b64.encode("ascii"))
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_s),
            r=int(r_s),
            p=int(p_s),
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _send_email_optional(to_email: str, subject: str, body_text: str) -> bool:
    """Send transactional email via SMTP if configured; returns True if sent."""
    if not get_api_status_summary().get("smtp_configured"):
        return False
    host = os.getenv("SMTP_HOST", "").strip()
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASS", "").strip()
    sender = os.getenv("SMTP_FROM", user).strip()
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = to_email
        msg.set_content(body_text)
        with smtplib.SMTP(host, port, timeout=10) as smtp:
            smtp.starttls()
            if password:
                smtp.login(user, password)
            smtp.send_message(msg)
        return True
    except Exception:
        return False


def sanitize_user(user: dict[str, Any]) -> dict[str, Any]:
    """Return safe public user projection without password hash or tokens."""
    return {
        "id": int(user["id"]) if "id" in user else int(user["user_id"]),
        "full_name": user["full_name"],
        "email": user["email"],
        "role": user["role"],
        "is_verified": bool(user.get("is_verified", 0)),
        "is_active": bool(user.get("is_active", 1)),
        "subscription_plan": user.get("subscription_plan", "free"),
        "profile_image": user.get("profile_image", "") or "",
        "last_login_at": user.get("last_login_at"),
        "created_at": user.get("created_at") or user.get("user_created_at"),
    }


def register_user(
    full_name: str,
    email: str,
    password: str,
    confirm_password: str,
    accept_terms: bool,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    if not accept_terms:
        raise ValueError("You must accept the Terms and Conditions and Risk Disclaimer to register.")
    name_clean = (full_name or "").strip()
    if len(name_clean) < 2 or len(name_clean) > 100:
        raise ValueError("Full name must be between 2 and 100 characters.")
    email_clean = validate_email(email)
    if password != confirm_password:
        raise ValueError("Password and Confirm Password do not match.")
    validate_password_strength(password)

    existing = db.get_user_by_email(email_clean, db_path=db_path)
    if existing:
        raise ValueError("An account with this email address already exists.")

    pw_hash = hash_password(password)
    ver_token = secrets.token_urlsafe(24)

    # Never allow public registration as admin — always 'user'
    user = db.create_user(
        full_name=name_clean,
        email=email_clean,
        password_hash=pw_hash,
        role="user",
        is_verified=False,
        verification_token=ver_token,
        subscription_plan="free",
        db_path=db_path,
    )

    smtp_sent = _send_email_optional(
        email_clean,
        "Verify your TradeMind AI Account",
        f"Welcome to TradeMind AI, {name_clean}!\n\nYour email verification token is:\n{ver_token}\n",
    )
    db.log_audit_event("REGISTER", "user", user_id=int(user["id"]), details=f"Registered {email_clean}", db_path=db_path)
    return {
        "user": sanitize_user(user),
        "verification_sent": smtp_sent,
        # Exposed only when SMTP is not configured so local/dev verification flows can be tested end-to-end
        "dev_verification_token": None if smtp_sent else ver_token,
    }


def authenticate_user(
    email: str,
    password: str,
    remember_me: bool = False,
    user_agent: str = "",
    ip_address: str = "",
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    email_clean = validate_email(email)
    since_dt = datetime.now(timezone.utc) - timedelta(minutes=LOGIN_RATE_LIMIT_WINDOW_MINUTES)
    since_str = since_dt.strftime("%Y-%m-%d %H:%M:%S")
    recent_fails = db.count_recent_failed_logins(email_clean, since_str, db_path=db_path)
    if recent_fails >= LOGIN_RATE_LIMIT_MAX_ATTEMPTS:
        raise PermissionError(
            f"Too many failed login attempts. Please wait {LOGIN_RATE_LIMIT_WINDOW_MINUTES} minutes or reset your password."
        )

    user = db.get_user_by_email(email_clean, db_path=db_path)
    if not user or email_clean == db.LEGACY_SYSTEM_EMAIL:
        db.record_login_attempt(email_clean, ip_address, success=False, db_path=db_path)
        raise ValueError("Invalid email or password.")

    if not bool(user.get("is_active", 1)):
        raise PermissionError("This account has been suspended by an administrator.")

    if not verify_password(password, user["password_hash"]):
        db.record_login_attempt(email_clean, ip_address, success=False, db_path=db_path)
        raise ValueError("Invalid email or password.")

    db.record_login_attempt(email_clean, ip_address, success=True, db_path=db_path)
    raw_token = secrets.token_urlsafe(32)
    token_hash = hash_token(raw_token)
    ttl = timedelta(days=REMEMBER_ME_DAYS) if remember_me else timedelta(hours=SESSION_TTL_HOURS)
    expires_at = (datetime.now(timezone.utc) + ttl).strftime("%Y-%m-%d %H:%M:%S")

    db.create_session(
        user_id=int(user["id"]),
        token_hash=token_hash,
        expires_at=expires_at,
        remember_me=remember_me,
        user_agent=user_agent,
        ip_address=ip_address,
        db_path=db_path,
    )
    db.log_audit_event("LOGIN", "session", user_id=int(user["id"]), ip_address=ip_address, db_path=db_path)
    return {
        "user": sanitize_user(user),
        "token": raw_token,
        "expires_at": expires_at,
        "remember_me": remember_me,
    }


def authenticate_or_register_google_user(
    email: str,
    full_name: str,
    picture_url: str = "",
    user_agent: str = "",
    ip_address: str = "",
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Authenticate an existing Google user or securely provision a verified user account."""
    email_clean = validate_email(email)
    if email_clean == db.LEGACY_SYSTEM_EMAIL:
        raise ValueError("Reserved internal email cannot be used.")

    user = db.get_user_by_email(email_clean, db_path=db_path)
    if user:
        if not bool(user.get("is_active", 1)):
            raise PermissionError("This account has been suspended.")
        if picture_url and not user.get("profile_image"):
            db.update_user_profile(int(user["id"]), profile_image=picture_url, db_path=db_path)
            user = db.get_user_by_email(email_clean, db_path=db_path) or user
    else:
        random_pw_hash = hash_password(secrets.token_urlsafe(32) + "!A1a")
        user = db.create_user(
            full_name=(full_name or email_clean.split("@")[0]).strip()[:100],
            email=email_clean,
            password_hash=random_pw_hash,
            role="user",
            is_verified=True,
            verification_token=None,
            subscription_plan="free",
            db_path=db_path,
        )
        if picture_url:
            db.update_user_profile(int(user["id"]), profile_image=picture_url, db_path=db_path)
            user = db.get_user_by_email(email_clean, db_path=db_path) or user
        db.log_audit_event("REGISTER_GOOGLE", "user", user_id=int(user["id"]), details=f"Google OAuth {email_clean}", db_path=db_path)

    raw_token = secrets.token_urlsafe(32)
    token_hash = hash_token(raw_token)
    expires_at = (datetime.now(timezone.utc) + timedelta(days=REMEMBER_ME_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    db.create_session(
        user_id=int(user["id"]),
        token_hash=token_hash,
        expires_at=expires_at,
        remember_me=True,
        user_agent=user_agent,
        ip_address=ip_address,
        db_path=db_path,
    )
    db.log_audit_event("LOGIN_GOOGLE", "session", user_id=int(user["id"]), ip_address=ip_address, db_path=db_path)
    return {
        "user": sanitize_user(user),
        "token": raw_token,
        "expires_at": expires_at,
        "remember_me": True,
    }


def request_password_reset(email: str, db_path: Path | str | None = None) -> dict[str, Any]:
    email_clean = validate_email(email)
    user = db.get_user_by_email(email_clean, db_path=db_path)
    dev_token = None
    smtp_sent = False
    if user and email_clean != db.LEGACY_SYSTEM_EMAIL and bool(user.get("is_active", 1)):
        raw_token = secrets.token_urlsafe(24)
        expires_at = (
            datetime.now(timezone.utc) + timedelta(minutes=PASSWORD_RESET_TTL_MINUTES)
        ).strftime("%Y-%m-%d %H:%M:%S")
        db.create_password_reset_token(int(user["id"]), hash_token(raw_token), expires_at, db_path=db_path)
        smtp_sent = _send_email_optional(
            email_clean,
            "TradeMind AI Password Reset",
            f"Use this single-use password reset token (valid {PASSWORD_RESET_TTL_MINUTES} minutes):\n{raw_token}\n",
        )
        if not smtp_sent:
            dev_token = raw_token
        db.log_audit_event("PASSWORD_RESET_REQUEST", "user", user_id=int(user["id"]), db_path=db_path)

    return {
        "message": "If an active account exists for this email, password reset instructions have been issued.",
        "email_sent": smtp_sent,
        "dev_reset_token": dev_token,
    }


def complete_password_reset(token: str, new_password: str, confirm_password: str, db_path: Path | str | None = None) -> None:
    if new_password != confirm_password:
        raise ValueError("Password and Confirm Password do not match.")
    validate_password_strength(new_password)
    uid = db.consume_password_reset_token(hash_token(token.strip()), hash_password(new_password), db_path=db_path)
    if uid is None:
        raise ValueError("Invalid or expired password reset token.")
    db.log_audit_event("PASSWORD_RESET_COMPLETE", "user", user_id=uid, db_path=db_path)


def bootstrap_admin_from_env(db_path: Path | str | None = None) -> None:
    """Create or promote an admin user strictly from environment variables (never public registration)."""
    admin_email = os.getenv("TRADEMIND_ADMIN_EMAIL", "").strip().lower()
    admin_pass = os.getenv("TRADEMIND_ADMIN_PASSWORD", "").strip()
    admin_name = os.getenv("TRADEMIND_ADMIN_NAME", "TradeMind Administrator").strip()
    if not admin_email or not admin_pass:
        return
    existing = db.get_user_by_email(admin_email, db_path=db_path)
    if existing:
        if existing["role"] != "admin":
            db.admin_update_user_role(int(existing["id"]), "admin", db_path=db_path)
        return
    db.create_user(
        full_name=admin_name,
        email=admin_email,
        password_hash=hash_password(admin_pass),
        role="admin",
        is_verified=True,
        verification_token=None,
        subscription_plan="premium",
        db_path=db_path,
    )


def set_session_cookie(response: Response, raw_token: str, remember_me: bool) -> None:
    max_age = (REMEMBER_ME_DAYS * 86400) if remember_me else (SESSION_TTL_HOURS * 3600)
    is_secure = os.getenv("TRADEMIND_COOKIE_SECURE", "false").lower() == "true"
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=is_secure,
        max_age=max_age,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")


def _extract_raw_token(
    authorization: str | None = Header(default=None),
    cookie_token: str | None = Cookie(default=None, alias=AUTH_COOKIE_NAME),
) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        tok = authorization[7:].strip()
        if tok:
            return tok
    if cookie_token:
        return cookie_token.strip()
    return None


def get_optional_user(
    authorization: str | None = Header(default=None),
    cookie_token: str | None = Cookie(default=None, alias=AUTH_COOKIE_NAME),
) -> dict[str, Any] | None:
    raw = _extract_raw_token(authorization, cookie_token)
    if not raw:
        return None
    sess = db.get_session_with_user(hash_token(raw))
    if not sess:
        return None
    return {
        **sanitize_user(sess),
        "session_id": int(sess["session_id"]),
        "token_hash": hash_token(raw),
    }


def get_current_user(
    request: Request,
    authorization: str | None = Header(default=None),
    cookie_token: str | None = Cookie(default=None, alias=AUTH_COOKIE_NAME),
) -> dict[str, Any]:
    raw = _extract_raw_token(authorization, cookie_token)
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
        )
    sess = db.get_session_with_user(hash_token(raw))
    if not sess:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired or invalid. Please sign in again.",
        )
    return {
        **sanitize_user(sess),
        "session_id": int(sess["session_id"]),
        "token_hash": hash_token(raw),
    }


def require_admin(current_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    if current_user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator privileges required.",
        )
    return current_user
