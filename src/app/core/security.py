"""JWT authentication, configured entirely from env (see ``AuthConfig``).

The username taken from the verified token is the only identity the service
trusts; it is never read from a body, query string or unsigned header.
Rejections are logged by reason only — never with the username or token.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import jwt
from fastapi import Depends
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from .errors import Forbidden, Unauthenticated
from .settings import AuthConfig, settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UserContext:
    """The authenticated caller. Frozen so a handler cannot widen its own access."""

    username: str
    tenant_id: str
    claims: dict[str, Any]


def auth_config() -> AuthConfig:
    return settings.auth_config()


@lru_cache(maxsize=4)
def _jwk_client(url: str, lifespan: int) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(url, cache_jwk_set=True, lifespan=max(lifespan, 1))


def decode_token(token: str, cfg: AuthConfig | None = None) -> dict[str, Any]:
    """Verify signature, issuer, expiry, audience, tenant and required claims.

    Blocking (the JWKS fetch is synchronous) — call via ``asyncio.to_thread``.
    """
    cfg = cfg or auth_config()
    try:
        key = _jwk_client(cfg.jwks_url, cfg.jwks_cache_seconds).get_signing_key_from_jwt(token).key
        claims: dict[str, Any] = jwt.decode(
            token,
            key,
            algorithms=list(cfg.algorithms),
            issuer=cfg.issuer,
            audience=cfg.audience,
            leeway=cfg.leeway_seconds,
            options={"verify_aud": cfg.audience is not None},
        )
    except jwt.ExpiredSignatureError as exc:
        logger.info("Rejected token: expired")
        raise Unauthenticated("The access token has expired.") from exc
    except jwt.InvalidIssuerError as exc:
        logger.info("Rejected token: invalid issuer")
        raise Unauthenticated(f"Invalid token issuer. Expected: {cfg.issuer}") from exc
    except jwt.InvalidAudienceError as exc:
        logger.info("Rejected token: invalid audience")
        raise Unauthenticated("The access token was not issued for this service.") from exc
    except jwt.PyJWTError as exc:
        logger.info("Rejected token: %s", type(exc).__name__)
        raise Unauthenticated("The access token could not be validated.") from exc

    for claim, expected in cfg.required_claims.items():
        if claims.get(claim) != expected:
            logger.info("Rejected token: required claim %s mismatch", claim)
            raise Unauthenticated(
                f"Token claim '{claim}' must be '{expected}'; received "
                f"'{claims.get(claim)}'. Only access tokens are accepted."
            )

    if cfg.tenant_claim and cfg.allowed_tenants:
        tenant = claims.get(cfg.tenant_claim)
        if tenant not in cfg.allowed_tenants:
            logger.info("Rejected token: tenant not allowed")
            raise Forbidden(
                f"Access denied. This service accepts tokens from "
                f"{sorted(cfg.allowed_tenants)} only; the supplied token belongs "
                f"to '{tenant}'."
            )
    return claims


def user_from_claims(claims: dict[str, Any], cfg: AuthConfig | None = None) -> UserContext:
    cfg = cfg or auth_config()
    username = next((claims[c] for c in cfg.username_claims if claims.get(c)), None)
    if not username:
        logger.info("Rejected token: no username claim")
        raise Unauthenticated("The access token does not contain a username claim.")
    tenant = (claims.get(cfg.tenant_claim) if cfg.tenant_claim else None) or cfg.issuer
    return UserContext(username=str(username), tenant_id=str(tenant), claims=claims)


def _schemes(cfg: AuthConfig) -> list[APIKeyHeader | HTTPBearer]:
    schemes: list[APIKeyHeader | HTTPBearer] = []
    for header in cfg.headers:
        if header.lower() == "authorization":
            schemes.append(HTTPBearer(auto_error=False, scheme_name="BearerAuth"))
        else:
            schemes.append(APIKeyHeader(name=header, auto_error=False, scheme_name=header))
    return schemes


def _build_dependency(cfg: AuthConfig):
    accepted = ", ".join(
        "Authorization: Bearer <token>" if h.lower() == "authorization" else h
        for h in cfg.headers
    )

    async def current_user(**credentials: Any) -> UserContext:
        token = None
        for index in range(len(cfg.headers)):
            value = credentials.get(f"c{index}")
            if isinstance(value, HTTPAuthorizationCredentials):
                value = value.credentials
            if value:
                token = value.strip()
                break
        if not token:
            raise Unauthenticated(f"No access token supplied. Send it in: {accepted}.")
        claims = await asyncio.to_thread(decode_token, token, cfg)
        return user_from_claims(claims, cfg)

    current_user.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [
            inspect.Parameter(
                f"c{i}", inspect.Parameter.KEYWORD_ONLY, default=Depends(scheme)
            )
            for i, scheme in enumerate(_schemes(cfg))
        ]
    )
    return current_user


get_current_user = _build_dependency(auth_config())
