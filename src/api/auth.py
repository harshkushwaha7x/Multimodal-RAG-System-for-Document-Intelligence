"""
Authentication Module for RAG API.
Implements JWT-based authentication with rate limiting.
"""

import os
import time
import secrets
import hashlib
import hmac
from fastapi import HTTPException
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict
from dataclasses import dataclass, replace

from ..utils import get_logger

logger = get_logger(__name__)


@dataclass
class User:
    """User model."""

    user_id: str
    username: str
    email: str
    api_key: str
    created_at: datetime
    is_active: bool = True
    role: str = "user"  # user, admin
    tenant_id: Optional[str] = None

    def __post_init__(self):
        if not self.tenant_id:
            self.tenant_id = self.user_id


class JWTAuth:
    """
    JWT-based authentication handler.
    """

    def __init__(
        self,
        secret_key: Optional[str] = None,
        algorithm: str = "HS256",
        access_token_expire_minutes: int = 30,
    ):
        """
        Initialize JWT authentication.

        Args:
            secret_key: Secret key for JWT signing
            algorithm: JWT algorithm
            access_token_expire_minutes: Token expiration time
        """
        configured_secret = secret_key or os.getenv("JWT_SECRET_KEY")
        if (
            os.getenv("ENVIRONMENT", "development").lower() == "production"
            and not configured_secret
        ):
            raise RuntimeError("JWT_SECRET_KEY must be set in production")
        self.secret_key = configured_secret or secrets.token_hex(32)
        self.algorithm = algorithm
        self.access_token_expire_minutes = access_token_expire_minutes

        # In-memory user store (replace with database in production)
        self.users: Dict[str, User] = {}
        self.api_keys: Dict[str, str] = {}  # sha256(api_key) -> user_id

        # Create default admin user
        self._create_default_admin()

    def _create_default_admin(self):
        """Create a default admin user."""
        admin_key = os.getenv("ADMIN_API_KEY")
        if not admin_key and os.getenv("ENVIRONMENT", "development").lower() == "production":
            raise RuntimeError("ADMIN_API_KEY must be set in production")
        admin_key = admin_key or secrets.token_urlsafe(32)
        admin = User(
            user_id="admin",
            username="admin",
            email="admin@localhost",
            api_key=admin_key,
            created_at=datetime.now(timezone.utc),
            role="admin",
        )
        # Keep only the hash in the long-lived user registry.  The plaintext
        # key is available only during provisioning via the returned object.
        self.users["admin"] = replace(admin, api_key="")
        self.api_keys[self._hash_api_key(admin_key)] = "admin"
        logger.info("Default admin user created")

    def create_access_token(self, user_id: str, expires_delta: Optional[timedelta] = None) -> str:
        """
        Create a JWT access token.

        Args:
            user_id: User identifier
            expires_delta: Token expiration time

        Returns:
            JWT token string
        """
        try:
            import jwt
        except ImportError:
            logger.error("PyJWT not installed. Install with: pip install PyJWT")
            raise

        expire = datetime.now(timezone.utc) + (
            expires_delta or timedelta(minutes=self.access_token_expire_minutes)
        )

        payload = {"sub": user_id, "exp": expire, "iat": datetime.now(timezone.utc)}

        token = jwt.encode(payload, self.secret_key, algorithm=self.algorithm)
        return token

    def verify_token(self, token: str) -> Optional[str]:
        """
        Verify a JWT token and return user_id.

        Args:
            token: JWT token string

        Returns:
            User ID if valid, None otherwise
        """
        try:
            import jwt

            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
            return payload.get("sub")
        except Exception as e:
            logger.debug(f"Token verification failed: {e}")
            return None

    def verify_api_key(self, api_key: str) -> Optional[User]:
        """
        Verify an API key and return the user.

        Args:
            api_key: API key string

        Returns:
            User if valid, None otherwise
        """
        digest = self._hash_api_key(api_key)
        user_id = next(
            (
                candidate
                for stored, candidate in self.api_keys.items()
                if hmac.compare_digest(stored, digest)
            ),
            None,
        )
        if user_id:
            return self.users.get(user_id)
        return None

    def create_user(
        self,
        username: str,
        email: str,
        role: str = "user",
        tenant_id: Optional[str] = None,
    ) -> User:
        """
        Create a new user with API key.

        Args:
            username: Username
            email: Email address
            role: User role
            tenant_id: Optional tenant scope (defaults to user_id)

        Returns:
            Created user
        """
        user_id = secrets.token_hex(8)
        api_key = secrets.token_urlsafe(32)

        user = User(
            user_id=user_id,
            username=username,
            email=email,
            api_key=api_key,
            created_at=datetime.now(timezone.utc),
            role=role,
            tenant_id=tenant_id or user_id,
        )

        # Do not retain the plaintext key in the long-lived registry.  The
        # returned object is the one-time provisioning result for the caller.
        self.users[user_id] = replace(user, api_key="")
        self.api_keys[self._hash_api_key(api_key)] = user_id

        logger.info(f"Created user: {username}")
        return user

    @staticmethod
    def _hash_api_key(api_key: str) -> str:
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


class RateLimiter:
    """
    Simple in-memory rate limiter.
    Uses sliding window algorithm.
    """

    def __init__(self, requests_per_minute: int = 60, requests_per_hour: int = 1000):
        """
        Initialize rate limiter.

        Args:
            requests_per_minute: Max requests per minute
            requests_per_hour: Max requests per hour
        """
        self.requests_per_minute = requests_per_minute
        self.requests_per_hour = requests_per_hour

        # Track requests: user_id -> list of timestamps
        self.requests: Dict[str, list] = {}

    def is_allowed(self, user_id: str) -> bool:
        """
        Check if a request is allowed for the user.

        Args:
            user_id: User identifier

        Returns:
            True if allowed, False if rate limited
        """
        now = time.time()

        if user_id not in self.requests:
            self.requests[user_id] = []

        # Clean old requests
        minute_ago = now - 60
        hour_ago = now - 3600

        self.requests[user_id] = [ts for ts in self.requests[user_id] if ts > hour_ago]

        # Check limits
        recent_minute = sum(1 for ts in self.requests[user_id] if ts > minute_ago)
        recent_hour = len(self.requests[user_id])

        if recent_minute >= self.requests_per_minute:
            logger.warning(f"Rate limit exceeded (minute) for {user_id}")
            return False

        if recent_hour >= self.requests_per_hour:
            logger.warning(f"Rate limit exceeded (hour) for {user_id}")
            return False

        # Record request
        self.requests[user_id].append(now)
        return True

    def get_remaining(self, user_id: str) -> Dict[str, int]:
        """
        Get remaining requests for a user.

        Args:
            user_id: User identifier

        Returns:
            Dict with remaining requests
        """
        now = time.time()
        minute_ago = now - 60
        hour_ago = now - 3600

        requests = self.requests.get(user_id, [])
        recent_minute = sum(1 for ts in requests if ts > minute_ago)
        recent_hour = sum(1 for ts in requests if ts > hour_ago)

        return {
            "minute_remaining": max(0, self.requests_per_minute - recent_minute),
            "hour_remaining": max(0, self.requests_per_hour - recent_hour),
        }


class RedisRateLimiter:
    """
    Shared Redis-backed sliding-window rate limiter with automatic in-memory fallback.
    """

    def __init__(
        self,
        requests_per_minute: int = 60,
        requests_per_hour: int = 1000,
        host: Optional[str] = None,
        port: Optional[int] = None,
        password: Optional[str] = None,
        prefix: str = "rag:ratelimit:",
        redis_client=None,
    ):
        self.requests_per_minute = requests_per_minute
        self.requests_per_hour = requests_per_hour
        self.prefix = prefix
        self._fallback = RateLimiter(
            requests_per_minute=requests_per_minute, requests_per_hour=requests_per_hour
        )
        self._redis = redis_client

        if self._redis is None:
            redis_host = host or os.getenv("REDIS_HOST", "")
            if redis_host:
                try:
                    import redis

                    client = redis.Redis(
                        host=redis_host,
                        port=int(port or os.getenv("REDIS_PORT", "6379")),
                        password=password or os.getenv("REDIS_PASSWORD") or None,
                        socket_connect_timeout=1,
                        socket_timeout=1,
                    )
                    client.ping()
                    self._redis = client
                    logger.info(f"Redis rate limiter connected: {redis_host}")
                except Exception as exc:
                    logger.warning(
                        f"Redis rate limiter unavailable, using in-memory fallback: {exc}"
                    )
                    self._redis = None

    def is_allowed(self, user_id: str) -> bool:
        if self._redis is None:
            return self._fallback.is_allowed(user_id)

        now = time.time()
        key = f"{self.prefix}{user_id}"
        minute_ago = now - 60
        hour_ago = now - 3600
        member = f"{now}:{secrets.token_hex(4)}"

        try:
            pipe = self._redis.pipeline()
            pipe.zremrangebyscore(key, 0, hour_ago)
            pipe.zcount(key, minute_ago, "+inf")
            pipe.zcard(key)
            _, recent_minute, recent_hour = pipe.execute()

            if int(recent_minute) >= self.requests_per_minute:
                logger.warning(f"Rate limit exceeded (minute) for {user_id}")
                return False
            if int(recent_hour) >= self.requests_per_hour:
                logger.warning(f"Rate limit exceeded (hour) for {user_id}")
                return False

            pipe = self._redis.pipeline()
            pipe.zadd(key, {member: now})
            pipe.expire(key, 3600)
            pipe.execute()
            return True
        except Exception as exc:
            logger.warning(f"Redis rate limit check failed, falling back: {exc}")
            return self._fallback.is_allowed(user_id)


# Global instances
_auth: Optional[JWTAuth] = None
_rate_limiter: Optional[RateLimiter | RedisRateLimiter] = None


def get_auth() -> JWTAuth:
    """Get global auth instance."""
    global _auth
    if _auth is None:
        _auth = JWTAuth()
    return _auth


def get_rate_limiter():
    """Get global rate limiter (shared Redis when configured, else in-memory)."""
    global _rate_limiter
    if _rate_limiter is None:
        if os.getenv("REDIS_HOST"):
            _rate_limiter = RedisRateLimiter()
        else:
            _rate_limiter = RateLimiter()
    return _rate_limiter


def authentication_required() -> bool:
    """Return whether this process must authenticate API requests."""
    return (
        os.getenv("AUTH_ENABLED", "false").lower() in {"1", "true", "yes"}
        or os.getenv("ENVIRONMENT", "development").lower() == "production"
    )


def require_auth(authorization=None, x_api_key: Optional[str] = None) -> User:
    """Authenticate API-key or Bearer JWT requests when enabled."""
    if not authentication_required():
        return User("development", "development", "", "", datetime.now(timezone.utc))
    auth = get_auth()
    if x_api_key:
        user = auth.verify_api_key(x_api_key)
        if user:
            return user
    token = getattr(authorization, "credentials", None) if authorization else None
    user_id = auth.verify_token(token) if token else None
    user = auth.users.get(user_id) if user_id else None
    if user and user.is_active:
        return user
    raise HTTPException(status_code=401, detail="Authentication required")
