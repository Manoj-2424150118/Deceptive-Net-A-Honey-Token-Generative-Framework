"""
Deceptive-Net – Auth Module
============================
JWT-based Role-Based Access Control (RBAC).
Roles: admin | analyst | viewer

Dependencies: PyJWT, bcrypt
"""

import hashlib
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
import jwt
from jwt import InvalidTokenError as JWTError
import bcrypt
from pydantic import BaseModel

# ── config ────────────────────────────────────────────────────────────────────
SECRET_KEY  = os.getenv("JWT_SECRET_KEY", "deceptive-net-dev-secret-change-in-production")
ALGORITHM   = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

# Password hashing uses bcrypt directly. passlib 1.7.4 (unmaintained) is
# incompatible with bcrypt >= 4.1: its internal hash self-test trips
# bcrypt's 72-byte limit and signup returned 500, which forced a
# bcrypt<4.1 pin. Direct bcrypt removes that ceiling; existing $2b$
# hashes produced via passlib verify unchanged with checkpw.
_BCRYPT_MAX_BYTES = 72


def _password_bytes(password: str) -> bytes:
    """Bytes fed to bcrypt for a NEW hash.

    bcrypt only uses the first 72 bytes of its input and bcrypt >= 4.1
    rejects longer inputs outright, so passwords over the limit are
    pre-hashed with SHA-256 (hex digest: 64 ASCII bytes) instead of
    being silently truncated to a 72-byte prefix.
    """
    raw = password.encode("utf-8")
    if len(raw) > _BCRYPT_MAX_BYTES:
        return hashlib.sha256(raw).hexdigest().encode("ascii")
    return raw


def hash_password(password: str) -> str:
    return bcrypt.hashpw(_password_bytes(password), bcrypt.gensalt()).decode("ascii")


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


# ── static user database (in production: use a proper DB) ─────────────────────
# Demo accounts are a security risk if they ship enabled: their passwords are
# documented publicly in this repo. They are therefore seeded ONLY when the
# environment variable DECEPTIVE_NET_ENABLE_DEMO_USERS is explicitly set to a
# truthy value ("1", "true", "yes", "on"). Default is OFF (fail closed):
# USERS_DB starts empty and accounts must be created via register_new_user.
# The bundled docker-compose.yml enables the flag for the local demo only —
# NEVER enable it in a real deployment.
DEMO_USERS_ENABLED = os.getenv(
    "DECEPTIVE_NET_ENABLE_DEMO_USERS", ""
).strip().lower() in ("1", "true", "yes", "on")


def _seed_demo_users() -> dict:
    """Well-known demo accounts (admin/analyst/viewer). Local demos only."""
    return {
        "admin": {
            "username": "admin",
            "hashed_password": hash_password("admin123"),
            "role": "admin",
            "full_name": "System Administrator",
        },
        "analyst": {
            "username": "analyst",
            "hashed_password": hash_password("analyst123"),
            "role": "analyst",
            "full_name": "Fraud Analyst",
        },
        "viewer": {
            "username": "viewer",
            "hashed_password": hash_password("viewer123"),
            "role": "viewer",
            "full_name": "Read-Only Viewer",
        },
    }


USERS_DB = _seed_demo_users() if DEMO_USERS_ENABLED else {}


# ── models ────────────────────────────────────────────────────────────────────
class TokenData(BaseModel):
    username: Optional[str] = None
    role: Optional[str] = None


class UserInDB(BaseModel):
    username: str
    role: str
    full_name: str


# ── helpers ───────────────────────────────────────────────────────────────────
# A well-formed bcrypt hash: $2a$/$2b$/$2y$, two-digit cost, then the
# 53-char salt+digest in bcrypt's base64 alphabet (60 chars total).
_BCRYPT_HASH_RE = re.compile(r"^\$2[aby]\$\d{2}\$[./A-Za-z0-9]{53}$")


def verify_password(plain: str, hashed: str) -> bool:
    # Validate the stored hash's shape before handing it to bcrypt:
    # some bcrypt builds raise (or, on 4.2.x, panic) on malformed input
    # instead of returning False, and a corrupted row must fail closed.
    if not isinstance(hashed, str) or not _BCRYPT_HASH_RE.match(hashed):
        return False
    stored = hashed.encode("ascii")
    raw = plain.encode("utf-8")
    candidates = [_password_bytes(plain)]
    if len(raw) > _BCRYPT_MAX_BYTES:
        # Legacy passlib/bcrypt<4.1 hashes of long passwords were made
        # from the truncated 72-byte prefix; accept that form too so
        # existing accounts keep working after the migration.
        candidates.append(raw[:_BCRYPT_MAX_BYTES])
    for candidate in candidates:
        try:
            if bcrypt.checkpw(candidate, stored):
                return True
        except ValueError:
            return False  # malformed stored hash: fail closed, no 500
    return False


def authenticate_user(username: str, password: str) -> Optional[dict]:
    user = USERS_DB.get(username)
    if not user or not verify_password(password, user["hashed_password"]):
        return None
    return user


def register_new_user(username: str, password: str, full_name: str, role: str = "viewer") -> Optional[dict]:
    if username in USERS_DB:
        return None
    USERS_DB[username] = {
        "username": username,
        "hashed_password": hash_password(password),
        "role": role,
        "full_name": full_name,
    }
    return USERS_DB[username]


def reset_user_password(username: str, new_password: str) -> bool:
    if username not in USERS_DB:
        return False
    USERS_DB[username]["hashed_password"] = hash_password(new_password)
    return True


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(token: str = Depends(oauth2_scheme)) -> UserInDB:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload  = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        role     = payload.get("role")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username, role=role)
    except JWTError:
        raise credentials_exception

    user = USERS_DB.get(token_data.username)
    if user is None:
        raise credentials_exception
    return UserInDB(**{k: user[k] for k in ("username", "role", "full_name")})


def require_role(*roles):
    """Dependency factory — enforces minimum role access."""
    async def role_checker(current_user: UserInDB = Depends(get_current_user)):
        if current_user.role not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. Required roles: {roles}",
            )
        return current_user
    return role_checker


# ── role shorthands ───────────────────────────────────────────────────────────
require_admin   = require_role("admin")
require_analyst = require_role("admin", "analyst")
require_viewer  = require_role("admin", "analyst", "viewer")
