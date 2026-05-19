import secrets
from typing import Optional

from fastapi import Cookie, Depends, Header, HTTPException, Response

from app.config import settings
from app.models import UserPublic
from app.services.db import connect, create_session, delete_session, hash_password, verify_password, get_user_by_token, utc_now


SESSION_COOKIE = "voice_meeting_session"


def normalize_username(username: str) -> str:
    return username.strip().lower()


def public_user(row) -> UserPublic:
    return UserPublic(id=row["id"], username=row["username"], role=row["role"])


def register_user(username: str, password: str, invite_code: str = "") -> UserPublic:
    if not settings.registration_enabled:
        raise HTTPException(status_code=403, detail="当前未开放注册，请联系管理员创建账号。")
    if settings.registration_invite_code and invite_code != settings.registration_invite_code:
        raise HTTPException(status_code=403, detail="邀请码不正确。")

    normalized = normalize_username(username)
    if len(normalized) < 2 or len(normalized) > 40:
        raise HTTPException(status_code=400, detail="用户名长度需为 2-40 个字符。")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="密码至少需要 6 位。")

    with connect() as db:
        try:
            db.execute(
                "INSERT INTO users (id, username, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                (secrets.token_hex(16), normalized, hash_password(password), "user", utc_now()),
            )
        except Exception as exc:
            if "UNIQUE" in str(exc).upper():
                raise HTTPException(status_code=409, detail="该用户名已存在。") from exc
            raise
        row = db.execute("SELECT id, username, role FROM users WHERE username = ?", (normalized,)).fetchone()
    return public_user(row)


def authenticate(username: str, password: str) -> Optional[UserPublic]:
    normalized = normalize_username(username)
    with connect() as db:
        row = db.execute(
            "SELECT id, username, password_hash, role FROM users WHERE username = ?",
            (normalized,),
        ).fetchone()
    if not row or not verify_password(password, row["password_hash"]):
        return None
    return public_user(row)


def issue_login(response: Response, user: UserPublic) -> str:
    token = create_session(user.id)
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=settings.auth_session_days * 24 * 60 * 60,
        httponly=True,
        samesite="lax",
    )
    return token


def clear_login(response: Response, token: str) -> None:
    delete_session(token)
    response.delete_cookie(SESSION_COOKIE)


def get_token(
    authorization: Optional[str] = Header(default=None),
    session_cookie: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE),
) -> str:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    if session_cookie:
        return session_cookie
    raise HTTPException(status_code=401, detail="请先登录。")


def require_user(token: str = Depends(get_token)) -> UserPublic:
    row = get_user_by_token(token)
    if not row:
        raise HTTPException(status_code=401, detail="登录已过期，请重新登录。")
    return public_user(row)
