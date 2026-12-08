"""Vendor-neutral JWT authentication, configured entirely from env.

Flow per request (run in a worker thread, never on the event loop):

1. Take the token from the first configured header that is present.
2. Read ``iss`` from the *unverified* token and look it up in the configured
   allowlist. Unknown issuers are rejected before any network call: keys are
   only ever fetched from configured URLs, never from a URL in the token.
3. Verify the signature with that issuer's cached JWKS; check exp, nbf, iss
   and (if configured) aud.
4. Check required claims. A tenant mismatch is 403; anything else is 401 with
   a generic message (the reason is logged, without user data).

Signing keys are cached per issuer in each worker process (``JwksCache``).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

import jwt
from fastapi import Depends, Request
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from .auth_config import AuthConfig, IssuerConfig
from .errors import Forbidden, Unauthenticated
from .settings import settings

logger = logging.getLogger(__name__)

GENERIC_401 = "The access token could not be validated."
_MAX_DOCUMENT_BYTES = 1_000_000

Fetch = Callable[[str, float], dict[str, Any]]


class AuthStartupError(RuntimeError):
    """Configuration that cannot work (e.g. discovery failed). Stops startup."""


@dataclass(frozen=True)
class UserContext:
    """The authenticated caller. Frozen; token and claims are kept out of repr/logs."""

    username: str
    issuer: str
    tenant: str | None = None
    claims: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    token: str = field(default="", repr=False, compare=False)


def fetch_json(url: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "icicle-ai-vector-service"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - configured URLs only
        return json.loads(response.read(_MAX_DOCUMENT_BYTES))


class JwksCache:
    """Signing keys for one issuer.

    - Fetched lazily, then reused for ``ttl`` seconds.
    - An unknown ``kid`` (key rotation) triggers one refetch, at most once per
      ``min_refresh`` seconds, so forged kids cannot flood the identity provider.
    - If a refresh fails, the previous keys keep serving until it succeeds.
    """

    def __init__(
        self,
        url: str,
        *,
        ttl: float,
        min_refresh: float,
        timeout: float,
        fetch: Fetch = fetch_json,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.url = url
        self._ttl, self._min_refresh, self._timeout = ttl, min_refresh, timeout
        self._fetch, self._clock = fetch, clock
        self._keys: dict[str | None, jwt.PyJWK] = {}
        self._fetched_at: float | None = None
        self._lock = threading.Lock()

    def _refresh(self) -> None:
        try:
            keyset = jwt.PyJWKSet.from_dict(self._fetch(self.url, self._timeout))
            self._keys = {key.key_id: key for key in keyset.keys}
        except Exception as exc:
            logger.warning("JWKS refresh failed (%s); keeping %d cached key(s)", type(exc).__name__, len(self._keys))
            if not self._keys:
                raise
        finally:
            self._fetched_at = self._clock()

    def _find(self, kid: str | None) -> jwt.PyJWK | None:
        if kid is None:
            return next(iter(self._keys.values())) if len(self._keys) == 1 else None
        return self._keys.get(kid)

    def get(self, kid: str | None) -> jwt.PyJWK:
        with self._lock:
            if self._fetched_at is None or self._clock() - self._fetched_at >= self._ttl:
                self._refresh()
            key = self._find(kid)
            if key is None and self._clock() - (self._fetched_at or 0) >= self._min_refresh:
                self._refresh()
                key = self._find(kid)
            if key is None:
                raise LookupError("signing key not found")
            return key


class Authenticator:
    """Holds one ``JwksCache`` per configured issuer. Built once per process at startup."""

    def __init__(self, cfg: AuthConfig, fetch: Fetch | None = None) -> None:
        self.cfg = cfg
        self._fetch = fetch or fetch_json
        self._issuers: dict[str, tuple[IssuerConfig, JwksCache]] = {}

    def _discover(self, issuer: str) -> str:
        url = issuer.rstrip("/") + "/.well-known/openid-configuration"
        try:
            document = self._fetch(url, self.cfg.http_timeout_seconds)
        except Exception as exc:
            raise AuthStartupError(
                f"OIDC discovery failed for issuer {issuer!r} at {url} ({type(exc).__name__}). "
                "Check the issuer URL, or set its jwks_url explicitly."
            ) from exc
        if document.get("issuer") != issuer:
            raise AuthStartupError(
                f"OIDC discovery at {url} returned issuer {document.get('issuer')!r}, but "
                f"{issuer!r} is configured. They must match exactly."
            )
        jwks_uri = document.get("jwks_uri")
        if not isinstance(jwks_uri, str) or not jwks_uri:
            raise AuthStartupError(f"OIDC discovery at {url} has no jwks_uri.")
        return jwks_uri

    def start_sync(self) -> None:
        for item in self.cfg.issuers:
            jwks_url = item.jwks_url or self._discover(item.issuer)
            self._issuers[item.issuer] = (
                item,
                JwksCache(
                    jwks_url,
                    ttl=self.cfg.jwks_cache_seconds,
                    min_refresh=self.cfg.jwks_min_refresh_seconds,
                    timeout=self.cfg.http_timeout_seconds,
                    fetch=self._fetch,
                ),
            )
        logger.info("Authentication: preset=%s, %d issuer(s)", self.cfg.preset, len(self._issuers))

    async def start(self) -> None:
        await asyncio.to_thread(self.start_sync)

    def _reject(self, reason: str) -> Unauthenticated:
        logger.info("Rejected token: %s", reason)
        return Unauthenticated(GENERIC_401)

    def verify(self, token: str) -> UserContext:
        cfg = self.cfg
        try:
            header = jwt.get_unverified_header(token)
            unverified = jwt.decode(token, options={"verify_signature": False})
        except jwt.PyJWTError:
            raise self._reject("malformed") from None

        issuer = unverified.get("iss")
        entry = self._issuers.get(issuer) if isinstance(issuer, str) else None
        if entry is None:
            raise self._reject("issuer not configured")
        issuer_cfg, keys = entry
        if header.get("alg") not in cfg.algorithms:
            raise self._reject("algorithm not allowed")
        try:
            key = keys.get(header.get("kid"))
        except Exception:
            raise self._reject("signing key unavailable") from None

        audience = issuer_cfg.audience or cfg.audience
        try:
            claims: dict[str, Any] = jwt.decode(
                token,
                key.key,
                algorithms=list(cfg.algorithms),
                issuer=issuer,
                audience=audience,
                leeway=cfg.leeway_seconds,
                options={"verify_aud": audience is not None, "require": ["exp", "iss"]},
            )
        except jwt.ExpiredSignatureError:
            raise self._reject("expired") from None
        except jwt.InvalidAudienceError:
            raise self._reject("audience mismatch") from None
        except jwt.PyJWTError as exc:
            raise self._reject(type(exc).__name__) from None

        self._check_required(claims)
        username = next((claims[c] for c in cfg.username_claims if claims.get(c)), None)
        if not username:
            raise self._reject("no username claim")
        tenant = claims.get(cfg.tenant_claim) if cfg.tenant_claim else None
        return UserContext(
            username=str(username),
            issuer=issuer,
            tenant=str(tenant) if tenant is not None else None,
            claims=claims,
            token=token,
        )

    def _check_required(self, claims: dict[str, Any]) -> None:
        for claim, expected in self.cfg.required_claims.items():
            actual = claims.get(claim)
            if isinstance(actual, bool):
                actual = "true" if actual else "false"
            elif isinstance(actual, (int, float)):
                actual = str(actual)
            ok = actual in expected if isinstance(expected, tuple) else actual == expected
            if ok:
                continue
            if claim == self.cfg.tenant_claim:
                logger.info("Rejected token: tenant not accepted")
                raise Forbidden("Access denied: tokens from this tenant are not accepted by this service.")
            raise self._reject(f"required claim {claim}")


def _schemes(cfg: AuthConfig) -> list[APIKeyHeader | HTTPBearer]:
    return [
        HTTPBearer(auto_error=False, scheme_name="BearerAuth")
        if header.lower() == "authorization"
        else APIKeyHeader(name=header, auto_error=False, scheme_name=header)
        for header in cfg.headers
    ]


def build_dependency(cfg: AuthConfig):
    """The FastAPI dependency; its signature declares the OpenAPI security schemes."""
    if not cfg.enabled:
        anonymous = UserContext(username=cfg.anonymous_user, issuer="none")

        async def no_auth() -> UserContext:
            return anonymous

        return no_auth

    accepted = ", ".join(
        "Authorization: Bearer <token>" if h.lower() == "authorization" else h for h in cfg.headers
    )

    async def current_user(request: Request, **credentials: Any) -> UserContext:
        token = None
        for index in range(len(cfg.headers)):
            value = credentials.get(f"c{index}")
            if isinstance(value, HTTPAuthorizationCredentials):
                value = value.credentials  # "Bearer " already stripped
            if value and value.strip():
                token = value.strip()
                break
        if token is None:
            raise Unauthenticated(f"No access token supplied. Send it in: {accepted}.")
        authenticator: Authenticator = request.app.state.authenticator
        return await asyncio.to_thread(authenticator.verify, token)

    current_user.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter("request", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=Request)]
        + [
            inspect.Parameter(f"c{i}", inspect.Parameter.KEYWORD_ONLY, default=Depends(scheme))
            for i, scheme in enumerate(_schemes(cfg))
        ]
    )
    return current_user


get_current_user = build_dependency(settings.auth_config())
