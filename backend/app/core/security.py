import os
import hmac
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Optional
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from app.models.user import ROLE_ADMIN

SECRET_KEY = os.getenv("JWT_SECRET_KEY", "vision_assist_super_secret_jwt_key_change_in_production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24  # 24 hours

security = HTTPBearer()


def verify_password(plain_password: str, hashed_password_with_salt: str) -> bool:
    """
    Verifies a plain password against the stored 'salt:hash' string format.
    Matches the _hash_password helper in precheck_db.py.
    """
    try:
        salt, stored_hash = hashed_password_with_salt.split(":")
        salted_pass = plain_password.encode("utf-8") + salt.encode("utf-8")
        calculated_hash = hashlib.sha256(salted_pass).hexdigest()
        return hmac.compare_digest(calculated_hash, stored_hash)
    except ValueError:
        return False


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Generates a signed JWT access token."""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)

    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    """
    Decodes the JWT bearer token from the authorization header
    and returns the authenticated user payload.
    """
    token = credentials.credentials
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: int = payload.get("user_id")
        username: str = payload.get("sub")
        if user_id is None or username is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Could not validate credentials.",
            )
        return {"id": user_id, "username": username, "role": payload.get("role")}
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
        )


def require_admin(current_user: dict = Depends(get_current_user)) -> dict:
    """Enforces that the authenticated caller has admin privileges (role=2)."""
    if current_user.get("role") != ROLE_ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges (role=2) required.",
        )
    return current_user


def decode_token_optional(token: Optional[str]) -> Optional[dict]:
    """
    JWT decode for WebSockets, where browsers can't send an Authorization
    header and the token arrives as a query param. Returns the same shape as
    get_current_user(), or None if the token is missing/invalid/expired.
    """
    if not token or token in ("null", "undefined"):
        return None
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        return None
    if payload.get("user_id") is None or payload.get("sub") is None:
        return None
    return {"id": payload["user_id"], "username": payload.get("sub"), "role": payload.get("role")}


def hash_password(plain_password: str) -> str:
    """
    Hashes a plain password into 'salt:hash' format matching verify_password().
    """
    salt = os.urandom(16).hex()
    salted_pass = plain_password.encode("utf-8") + salt.encode("utf-8")
    digest = hashlib.sha256(salted_pass).hexdigest()
    return f"{salt}:{digest}"