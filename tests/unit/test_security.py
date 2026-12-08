"""Token validation with real RS256 tokens signed by a local key.

The JWKS client is replaced by one that returns the local public key, so the
whole decode path (signature, issuer, expiry, audience, tenant, claims) runs.
"""

import time
from dataclasses import replace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from src.app.core import security
from src.app.core.errors import Forbidden, Unauthenticated
from src.app.core.settings import Settings, settings

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
ISSUER = settings.auth_issuer


@pytest.fixture(autouse=True)
def local_jwks(monkeypatch):
    class _Key:
        key = KEY.public_key()

    class _Client:
        def get_signing_key_from_jwt(self, token):
            return _Key()

    monkeypatch.setattr(security, "_jwk_client", lambda url, lifespan: _Client())


def mint(key=KEY, **claims) -> str:
    body = {
        "iss": ISSUER,
        "exp": int(time.time()) + 300,
        "tapis/username": "alice",
        "tapis/tenant_id": "icicleai",
        "tapis/token_type": "access",
        "sub": "alice@icicleai",
    }
    body.update(claims)
    return jwt.encode({k: v for k, v in body.items() if v is not None}, key, algorithm="RS256")


def tapis():
    return settings.auth_config()


class TestTapisPreset:
    def test_valid_token(self):
        user = security.user_from_claims(security.decode_token(mint(), tapis()), tapis())
        assert (user.username, user.tenant_id) == ("alice", "icicleai")

    def test_falls_back_to_sub(self):
        claims = security.decode_token(mint(**{"tapis/username": None}), tapis())
        assert security.user_from_claims(claims, tapis()).username == "alice@icicleai"

    def test_no_identity_is_refused(self):
        claims = security.decode_token(mint(**{"tapis/username": None, "sub": None}), tapis())
        with pytest.raises(Unauthenticated):
            security.user_from_claims(claims, tapis())

    def test_expired(self):
        with pytest.raises(Unauthenticated, match="expired"):
            security.decode_token(mint(exp=int(time.time()) - 3600), tapis())

    def test_leeway_accepts_slight_clock_skew(self):
        security.decode_token(mint(exp=int(time.time()) - 5), tapis())

    def test_wrong_issuer(self):
        with pytest.raises(Unauthenticated, match="issuer"):
            security.decode_token(mint(iss="https://evil"), tapis())

    def test_bad_signature(self):
        other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        with pytest.raises(Unauthenticated, match="could not be validated"):
            security.decode_token(mint(key=other), tapis())

    def test_refresh_token_refused(self):
        with pytest.raises(Unauthenticated, match="access tokens"):
            security.decode_token(mint(**{"tapis/token_type": "refresh"}), tapis())

    def test_other_tenant_forbidden(self):
        with pytest.raises(Forbidden, match="some-other-tenant"):
            security.decode_token(mint(**{"tapis/tenant_id": "some-other-tenant"}), tapis())

    def test_user_context_is_frozen(self):
        user = security.user_from_claims(security.decode_token(mint(), tapis()), tapis())
        with pytest.raises(Exception):
            user.username = "bob"


class TestOidcPreset:
    def cfg(self, **overrides):
        base = Settings(auth_preset="oidc", auth_issuer=ISSUER, auth_jwks_url="https://x/j").auth_config()
        return replace(base, **overrides)

    def test_defaults(self):
        cfg = self.cfg()
        assert cfg.headers == ("Authorization",)
        assert cfg.username_claims == ("sub",)
        assert cfg.tenant_claim is None and cfg.required_claims == {}

    def test_tenant_defaults_to_issuer(self):
        cfg = self.cfg()
        user = security.user_from_claims(security.decode_token(mint(), cfg), cfg)
        assert user.username == "alice@icicleai" and user.tenant_id == ISSUER

    def test_audience_is_enforced_when_configured(self):
        cfg = self.cfg(audience="vector-service")
        security.decode_token(mint(aud="vector-service"), cfg)
        with pytest.raises(Unauthenticated, match="not issued for this service"):
            security.decode_token(mint(aud="other"), cfg)


class TestSettingsResolution:
    def test_legacy_tapis_names_still_work(self, monkeypatch):
        monkeypatch.setenv("TAPIS_ISSUER", "https://legacy/issuer")
        monkeypatch.setenv("TAPIS_JWKS_URL", "https://legacy/jwks")
        monkeypatch.setenv("TAPIS_TENANT_ID", "legacy-tenant")
        cfg = Settings().auth_config()
        assert cfg.issuer == "https://legacy/issuer"
        assert cfg.allowed_tenants == {"legacy-tenant"}

    def test_explicit_auth_names_win(self, monkeypatch):
        monkeypatch.setenv("AUTH_ISSUER", "https://new/issuer")
        monkeypatch.setenv("AUTH_ALLOWED_TENANTS", '["a","b"]')
        monkeypatch.setenv("AUTH_HEADERS", '["X-Api-Token"]')
        cfg = Settings().auth_config()
        assert cfg.issuer == "https://new/issuer"
        assert cfg.allowed_tenants == {"a", "b"}
        assert cfg.headers == ("X-Api-Token",)


class TestHttp:
    """Without the test override, routes demand a token; headers are honoured in order."""

    @pytest.fixture
    async def http(self, services):
        from contextlib import asynccontextmanager

        from httpx import ASGITransport, AsyncClient

        from src.app.api.deps import get_services
        from src.app.main import app

        app.dependency_overrides = {get_services: lambda: services}
        original = app.router.lifespan_context

        @asynccontextmanager
        async def _noop(_app):
            yield

        app.router.lifespan_context = _noop
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield client
        app.dependency_overrides.clear()
        app.router.lifespan_context = original

    async def test_missing_token_is_401_naming_the_headers(self, http):
        response = await http.get("/v2/collections")
        assert response.status_code == 401
        body = response.json()
        assert body["code"] == "unauthenticated"
        assert "X-Tapis-Token" in body["detail"] and "Bearer" in body["detail"]

    async def test_v1_also_requires_a_token(self, http):
        assert (await http.get("/v1/collections")).status_code == 401
        assert (await http.get("/healthz")).status_code == 200
        assert (await http.get("/v2/capabilities")).status_code == 200

    async def test_custom_header(self, http):
        response = await http.get("/v2/collections", headers={"X-Tapis-Token": mint()})
        assert response.status_code == 200

    async def test_bearer_header(self, http):
        response = await http.get("/v2/collections", headers={"Authorization": f"Bearer {mint()}"})
        assert response.status_code == 200

    async def test_invalid_token_is_401(self, http):
        response = await http.get("/v2/collections", headers={"X-Tapis-Token": "not-a-jwt"})
        assert response.status_code == 401

    async def test_openapi_declares_both_schemes(self, http):
        schemes = (await http.get("/openapi.json")).json()["components"]["securitySchemes"]
        assert schemes["X-Tapis-Token"]["in"] == "header"
        assert schemes["BearerAuth"]["scheme"] == "bearer"
