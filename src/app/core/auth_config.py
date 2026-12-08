"""Resolve the AUTH_* / TAPIS_* environment into one validated ``AuthConfig``.

Presets only supply defaults; every explicit ``AUTH_*`` value overrides them.
The mode is never inferred from other variables: ``AUTH_PRESET`` decides.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Preset = Literal["none", "oidc", "tapis"]

# Asymmetric only. "none" and HS* (shared-secret) are never accepted: with a
# public JWKS, HS* would let anyone sign with the public key as the secret.
SAFE_ALGORITHMS = frozenset(
    {"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA"}
)
TENANT_PLACEHOLDER = "{tenant}"


class IssuerSpec(BaseModel):
    """One entry of ``AUTH_ISSUERS``."""

    model_config = ConfigDict(extra="forbid")

    issuer: str = Field(min_length=1)
    jwks_url: str | None = None
    audience: str | None = None


@dataclass(frozen=True)
class IssuerConfig:
    issuer: str
    jwks_url: str | None = None  # None -> OIDC discovery at startup
    audience: str | None = None


@dataclass(frozen=True)
class AuthConfig:
    preset: Preset
    issuers: tuple[IssuerConfig, ...] = ()
    headers: tuple[str, ...] = ()
    algorithms: tuple[str, ...] = ("RS256",)
    audience: str | None = None
    username_claims: tuple[str, ...] = ("sub",)
    tenant_claim: str | None = None
    required_claims: dict[str, str | tuple[str, ...]] = field(default_factory=dict)
    leeway_seconds: int = 30
    jwks_cache_seconds: int = 300
    jwks_min_refresh_seconds: int = 30
    http_timeout_seconds: float = 5.0
    anonymous_user: str = "anonymous"

    @property
    def enabled(self) -> bool:
        return self.preset != "none"


def split_list(value: str | None) -> list[str]:
    """Comma-separated (``a, b``) or JSON array (``["a","b"]``)."""
    if value is None or not value.strip():
        return []
    text = value.strip()
    if text.startswith("["):
        return [str(v).strip() for v in json.loads(text) if str(v).strip()]
    return [part.strip() for part in text.split(",") if part.strip()]


def _tapis_issuers(issuer: str | None, jwks_url: str | None, tenants: list[str]) -> list[IssuerConfig]:
    if not issuer:
        return []
    templated = TENANT_PLACEHOLDER in issuer or TENANT_PLACEHOLDER in (jwks_url or "")
    if not templated:
        return [IssuerConfig(issuer, jwks_url)]
    if TENANT_PLACEHOLDER not in issuer:
        raise ValueError("TAPIS_JWKS_URL uses {tenant} but TAPIS_ISSUER does not.")
    if not tenants:
        raise ValueError("TAPIS_ISSUER uses {tenant} but TAPIS_TENANT_ID lists no tenants.")
    return [
        IssuerConfig(
            issuer.replace(TENANT_PLACEHOLDER, t),
            jwks_url.replace(TENANT_PLACEHOLDER, t) if jwks_url else None,
        )
        for t in tenants
    ]


def _required_claims(raw: dict[str, Any]) -> dict[str, str | tuple[str, ...]]:
    out: dict[str, str | tuple[str, ...]] = {}
    for claim, expected in raw.items():
        if isinstance(expected, list):
            if not expected:
                raise ValueError(f"AUTH_REQUIRED_CLAIMS[{claim!r}] must not be an empty list.")
            out[claim] = tuple(str(v) for v in expected)
        else:
            out[claim] = str(expected)
    return out


def resolve_auth(s: Any) -> AuthConfig:
    """Build the effective config from a Settings-like object; raise ValueError on misconfiguration."""
    preset: Preset = s.auth_preset
    base = dict(
        leeway_seconds=s.auth_leeway_seconds,
        jwks_cache_seconds=s.auth_jwks_cache_seconds,
        jwks_min_refresh_seconds=s.auth_jwks_min_refresh_seconds,
        http_timeout_seconds=s.auth_http_timeout_seconds,
        anonymous_user=s.auth_anonymous_user,
    )

    if preset == "none":
        configured = [
            name
            for name, value in (
                ("AUTH_ISSUER", s.auth_issuer),
                ("AUTH_JWKS_URL", s.auth_jwks_url),
                ("AUTH_ISSUERS", s.auth_issuers),
                ("TAPIS_ISSUER", s.tapis_issuer),
                ("TAPIS_JWKS_URL", s.tapis_jwks_url),
            )
            if value
        ]
        if configured:
            # Fail closed: issuer settings without a preset almost always mean a
            # forgotten AUTH_PRESET, which would otherwise expose the service.
            raise ValueError(
                f"AUTH_PRESET is 'none' (authentication disabled) but {', '.join(configured)} "
                "is set. Set AUTH_PRESET=tapis or AUTH_PRESET=oidc to enable authentication, "
                "or remove the issuer settings to run without it."
            )
        return AuthConfig(preset="none", **base)

    tenants = split_list(s.tapis_tenant_id)
    if preset == "tapis":
        defaults = dict(
            headers=("X-Tapis-Token",),
            username_claims=("tapis/username", "sub"),
            tenant_claim="tapis/tenant_id",
            required_claims={"tapis/token_type": "access", **({"tapis/tenant_id": tuple(tenants)} if tenants else {})},
        )
    else:
        defaults = dict(
            headers=("Authorization",),
            username_claims=("preferred_username", "sub"),
            tenant_claim=None,
            required_claims={},
        )

    explicit = [IssuerConfig(i.issuer, i.jwks_url, i.audience) for i in s.auth_issuers]
    if s.auth_issuer:
        explicit.append(IssuerConfig(s.auth_issuer, s.auth_jwks_url))
    elif s.auth_jwks_url:
        raise ValueError("AUTH_JWKS_URL is set without AUTH_ISSUER.")
    issuers = explicit or (
        _tapis_issuers(s.tapis_issuer, s.tapis_jwks_url, tenants) if preset == "tapis" else []
    )
    if not issuers:
        hint = "TAPIS_ISSUER (or AUTH_ISSUER / AUTH_ISSUERS)" if preset == "tapis" else "AUTH_ISSUER or AUTH_ISSUERS"
        raise ValueError(f"AUTH_PRESET={preset} needs at least one issuer: set {hint}.")
    seen: set[str] = set()
    for item in issuers:
        if item.issuer in seen:
            raise ValueError(f"Issuer {item.issuer!r} is configured more than once.")
        seen.add(item.issuer)

    if preset == "tapis" and s.auth_required_claims is None and not tenants:
        raise ValueError(
            "AUTH_PRESET=tapis needs TAPIS_TENANT_ID (comma list); otherwise tokens from "
            "any tenant would be accepted."
        )

    algorithms = tuple(split_list(s.auth_algorithms) or ["RS256"])
    unsafe = [a for a in algorithms if a not in SAFE_ALGORITHMS]
    if unsafe:
        raise ValueError(
            f"AUTH_ALGORITHMS contains {unsafe}; only asymmetric algorithms are allowed "
            f"({', '.join(sorted(SAFE_ALGORITHMS))})."
        )

    headers = tuple(split_list(s.auth_headers)) or defaults["headers"]
    username = tuple(split_list(s.auth_username_claim)) or defaults["username_claims"]
    required = (
        _required_claims(s.auth_required_claims)
        if s.auth_required_claims is not None
        else defaults["required_claims"]
    )
    return AuthConfig(
        preset=preset,
        issuers=tuple(issuers),
        headers=headers,
        algorithms=algorithms,
        audience=s.auth_audience,
        username_claims=username,
        tenant_claim=s.auth_tenant_claim or defaults["tenant_claim"],
        required_claims=required,
        **base,
    )
