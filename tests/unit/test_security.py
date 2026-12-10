"""JWT authentication, fully offline.

Locally generated RSA keys sign real tokens; a fake identity provider serves
JWKS and discovery documents and records every fetch, so "no HTTP call" is a
checked fact rather than an assumption.
"""

import json
import os
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from src.app.api import problems
from src.app.core.errors import Forbidden, Unauthenticated
from src.app.core.security import (
    AuthStartupError,
    Authenticator,
    JwksCache,
    UserContext,
    build_dependency,
)
from src.app.core.settings import RETIRED_ENV, Settings

A = "https://idp-a.example.org"
B = "https://idp-b.example.org"
KEY_A = rsa.generate_private_key(public_exponent=65537, key_size=2048)
KEY_B = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def jwk(key, kid):
    data = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    return {**data, "kid": kid, "use": "sig", "alg": "RS256"}


class FakeIdP:
    """Serves documents by URL and records every fetch."""

    def __init__(self, documents=None):
        self.documents = dict(documents or {})
        self.calls: list[str] = []

    def __call__(self, url, timeout):
        self.calls.append(url)
        if url not in self.documents:
            raise ConnectionError(url)
        return self.documents[url]


def mint(key=KEY_A, kid="a1", iss=A, alg="RS256", **claims):
    body = {"iss": iss, "sub": "alice", "exp": int(time.time()) + 300, **claims}
    return jwt.encode({k: v for k, v in body.items() if v is not None}, key, algorithm=alg, headers={"kid": kid})


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("AUTH_") or name in RETIRED_ENV:
            monkeypatch.delenv(name)


def config(**env):
    return Settings(_env_file=None, qdrant_url="http://q", **env).auth_config()


def authenticator(cfg, idp):
    auth = Authenticator(cfg, fetch=idp)
    auth.start_sync()
    return auth


def two_issuer_idp():
    return FakeIdP({f"{A}/jwks": {"keys": [jwk(KEY_A, "a1")]}, f"{B}/jwks": {"keys": [jwk(KEY_B, "b1")]}})


TWO_ISSUERS = [{"issuer": A, "jwks_url": f"{A}/jwks"}, {"issuer": B, "jwks_url": f"{B}/jwks"}]


class TestPresetsAndOverrides:
    def test_none_is_the_default(self):
        cfg = config()
        assert cfg.preset == "none" and not cfg.enabled

    def test_oidc_defaults(self):
        cfg = config(auth_preset="oidc", auth_issuer=A)
        assert cfg.headers == ("Authorization",)
        assert cfg.username_claims == ("preferred_username", "sub")
        assert cfg.required_claims == {} and cfg.tenant_claim is None
        assert cfg.issuers[0].jwks_url is None  # discovered at startup

    def test_tapis_defaults(self):
        cfg = config(auth_preset="tapis", auth_issuer=A, auth_jwks_url=f"{A}/jwks", auth_tenants="icicleai, tacc")
        assert cfg.headers == ("X-Tapis-Token",)
        assert cfg.tenant_claim == "tapis/tenant_id"
        assert cfg.required_claims == {"tapis/token_type": "access", "tapis/tenant_id": ("icicleai", "tacc")}
        assert [(i.issuer, i.jwks_url) for i in cfg.issuers] == [(A, f"{A}/jwks")]

    def test_tenant_placeholder_expands_to_one_issuer_per_tenant(self):
        cfg = config(
            auth_preset="tapis",
            auth_issuer="https://{tenant}.idp.example.org/v3/tokens",
            auth_jwks_url="https://{tenant}.idp.example.org/v3/jwks",
            auth_tenants="icicleai,tacc",
        )
        assert [(i.issuer, i.jwks_url) for i in cfg.issuers] == [
            ("https://icicleai.idp.example.org/v3/tokens", "https://icicleai.idp.example.org/v3/jwks"),
            ("https://tacc.idp.example.org/v3/tokens", "https://tacc.idp.example.org/v3/jwks"),
        ]

    def test_explicit_values_override_the_preset(self):
        cfg = config(
            auth_preset="tapis",
            auth_tenants="icicleai",
            auth_issuer=A,
            auth_jwks_url=f"{A}/jwks",
            auth_headers="X-Api-Token, Authorization",
            auth_username_claim="email,sub",
            auth_tenant_claim="org",
            auth_required_claims={"org": ["x", "y"], "scope": "vectors"},
            auth_algorithms="RS256,ES256",
            auth_audience="vector-service",
        )
        assert [i.issuer for i in cfg.issuers] == [A]
        assert cfg.headers == ("X-Api-Token", "Authorization")
        assert cfg.username_claims == ("email", "sub")
        assert cfg.tenant_claim == "org"
        assert cfg.required_claims == {"org": ("x", "y"), "scope": "vectors"}  # explicit map wins over AUTH_TENANTS
        assert cfg.algorithms == ("RS256", "ES256") and cfg.audience == "vector-service"

    def test_single_and_list_issuers_merge(self):
        cfg = config(auth_preset="oidc", auth_issuers=[{"issuer": B, "audience": "b"}], auth_issuer=A)
        assert [(i.issuer, i.audience) for i in cfg.issuers] == [(B, "b"), (A, None)]

    def test_issuer_list_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("AUTH_PRESET", "oidc")
        monkeypatch.setenv("AUTH_ISSUERS", json.dumps(TWO_ISSUERS))
        assert [i.issuer for i in Settings(_env_file=None, qdrant_url="http://q").auth_config().issuers] == [A, B]

    def test_headers_accept_a_json_list_too(self):
        assert config(auth_preset="oidc", auth_issuer=A, auth_headers='["X-T"]').headers == ("X-T",)

    @pytest.mark.parametrize(
        "env,message",
        [
            ({"auth_preset": "oidc"}, "needs at least one issuer"),
            ({"auth_preset": "tapis", "auth_tenants": "x"}, "needs at least one issuer"),
            ({"auth_preset": "tapis", "auth_issuer": A}, "needs AUTH_TENANTS"),
            ({"auth_preset": "oidc", "auth_issuer": A, "auth_tenants": "x"}, "set AUTH_TENANT_CLAIM"),
            ({"auth_preset": "oidc", "auth_issuer": A, "auth_jwks_url": "https://{tenant}/k"}, "AUTH_ISSUER does not"),
            ({"auth_preset": "oidc", "auth_jwks_url": "https://j"}, "without AUTH_ISSUER"),
            ({"auth_preset": "oidc", "auth_issuer": A, "auth_algorithms": "none"}, "only asymmetric"),
            ({"auth_preset": "oidc", "auth_issuer": A, "auth_algorithms": "RS256,HS256"}, "only asymmetric"),
            ({"auth_preset": "oidc", "auth_issuer": A, "auth_issuers": [{"issuer": A}]}, "more than once"),
            ({"auth_preset": "oidc", "auth_issuer": "https://{tenant}/t"}, "lists no tenants"),
            ({"auth_preset": "oidc", "auth_issuer": A, "auth_issuers": [{"issuer": B, "typo": 1}]}, "Extra inputs"),
        ],
    )
    def test_misconfiguration_fails_at_startup(self, env, message):
        with pytest.raises(ValidationError, match=message):
            config(**env)

    @pytest.mark.parametrize("var", ["auth_issuer", "auth_jwks_url", "auth_tenants"])
    def test_none_with_issuer_settings_fails_closed(self, var):
        with pytest.raises(ValidationError, match="authentication disabled"):
            config(**{var: A})


    def test_tenants_work_with_any_tenant_claim(self):
        cfg = config(auth_preset="oidc", auth_issuer=A, auth_tenant_claim="tid", auth_tenants="t1,t2",
                     auth_required_claims={"scope": "vectors"})
        assert cfg.required_claims == {"scope": "vectors", "tid": ("t1", "t2")}

    @pytest.mark.parametrize("old", sorted(RETIRED_ENV))
    def test_retired_variables_fail_startup(self, monkeypatch, old):
        monkeypatch.setenv(old, "x")
        with pytest.raises(ValidationError, match=f"{old} -> {RETIRED_ENV[old]}"):
            config()


class TestStartup:
    def test_discovery_supplies_the_jwks_url(self):
        idp = FakeIdP({
            f"{A}/.well-known/openid-configuration": {"issuer": A, "jwks_uri": f"{A}/certs"},
            f"{A}/certs": {"keys": [jwk(KEY_A, "a1")]},
        })
        auth = authenticator(config(auth_preset="oidc", auth_issuer=A), idp)
        assert auth.verify(mint()).username == "alice"
        assert idp.calls == [f"{A}/.well-known/openid-configuration", f"{A}/certs"]

    def test_discovery_issuer_mismatch_fails_startup(self):
        idp = FakeIdP({f"{A}/.well-known/openid-configuration": {"issuer": "https://evil", "jwks_uri": "x"}})
        with pytest.raises(AuthStartupError, match="must match exactly"):
            authenticator(config(auth_preset="oidc", auth_issuer=A), idp)

    def test_unreachable_discovery_fails_startup(self):
        with pytest.raises(AuthStartupError, match="discovery failed"):
            authenticator(config(auth_preset="oidc", auth_issuer=A), FakeIdP())

    def test_explicit_jwks_url_skips_discovery_and_fetches_lazily(self):
        idp = two_issuer_idp()
        authenticator(config(auth_preset="oidc", auth_issuers=TWO_ISSUERS), idp)
        assert idp.calls == []


class TestVerification:
    @pytest.fixture
    def auth(self):
        self.idp = two_issuer_idp()
        return authenticator(config(auth_preset="oidc", auth_issuers=TWO_ISSUERS), self.idp)

    def test_two_issuers_each_with_its_own_key(self, auth):
        a = auth.verify(mint(KEY_A, "a1", A))
        b = auth.verify(mint(KEY_B, "b1", B, preferred_username="bob"))
        assert (a.username, a.issuer) == ("alice", A)
        assert (b.username, b.issuer) == ("bob", B)

    def test_a_key_from_the_other_issuer_is_rejected(self, auth):
        with pytest.raises(Unauthenticated):
            auth.verify(mint(KEY_B, "a1", A))

    def test_unknown_issuer_is_rejected_without_any_http_call(self, auth):
        with pytest.raises(Unauthenticated, match="could not be validated"):
            auth.verify(mint(iss="https://attacker.example", jku="https://attacker.example/jwks"))
        assert self.idp.calls == []

    def test_expired(self, auth):
        with pytest.raises(Unauthenticated, match="could not be validated"):
            auth.verify(mint(exp=int(time.time()) - 3600))

    def test_not_yet_valid(self, auth):
        with pytest.raises(Unauthenticated):
            auth.verify(mint(nbf=int(time.time()) + 3600))

    def test_missing_exp(self, auth):
        with pytest.raises(Unauthenticated):
            auth.verify(mint(exp=None))

    def test_hs256_is_never_accepted(self, auth):
        """Shared-secret tokens are refused even if the kid and issuer look right."""
        token = jwt.encode({"iss": A, "sub": "x", "exp": int(time.time()) + 60}, "a" * 32,
                           algorithm="HS256", headers={"kid": "a1"})
        with pytest.raises(Unauthenticated):
            auth.verify(token)

    def test_garbage(self, auth):
        with pytest.raises(Unauthenticated):
            auth.verify("not-a-jwt")

    def test_context_hides_token_and_claims(self, auth):
        token = mint()
        user = auth.verify(token)
        assert user.token == token and user.claims["sub"] == "alice"
        assert token not in repr(user) and "claims" not in repr(user)
        with pytest.raises(Exception):
            user.username = "bob"


class TestAudienceAndClaims:
    def test_audience_checked_only_when_configured(self):
        idp = FakeIdP({f"{A}/jwks": {"keys": [jwk(KEY_A, "a1")]}})
        open_ = authenticator(config(auth_preset="oidc", auth_issuer=A, auth_jwks_url=f"{A}/jwks"), idp)
        open_.verify(mint(aud="anything"))
        strict = authenticator(
            config(auth_preset="oidc", auth_issuer=A, auth_jwks_url=f"{A}/jwks", auth_audience="vec"), idp
        )
        strict.verify(mint(aud="vec"))
        with pytest.raises(Unauthenticated):
            strict.verify(mint(aud="other"))

    def test_per_issuer_audience_wins(self):
        idp = FakeIdP({f"{A}/jwks": {"keys": [jwk(KEY_A, "a1")]}})
        cfg = config(auth_preset="oidc", auth_audience="global",
                     auth_issuers=[{"issuer": A, "jwks_url": f"{A}/jwks", "audience": "mine"}])
        auth = authenticator(cfg, idp)
        auth.verify(mint(aud="mine"))
        with pytest.raises(Unauthenticated):
            auth.verify(mint(aud="global"))

    @pytest.fixture
    def tapis(self):
        idp = FakeIdP({f"{A}/jwks": {"keys": [jwk(KEY_A, "a1")]}})
        cfg = config(auth_preset="tapis", auth_issuer=A, auth_jwks_url=f"{A}/jwks", auth_tenants="icicleai,tacc")
        return authenticator(cfg, idp)

    def tapis_token(self, **claims):
        return mint(**{"tapis/username": "alice", "tapis/tenant_id": "icicleai", "tapis/token_type": "access", **claims})

    def test_tapis_token_accepted(self, tapis):
        user = tapis.verify(self.tapis_token())
        assert (user.username, user.tenant) == ("alice", "icicleai")

    def test_any_listed_tenant_is_accepted(self, tapis):
        assert tapis.verify(self.tapis_token(**{"tapis/tenant_id": "tacc"})).tenant == "tacc"

    def test_wrong_tenant_is_403(self, tapis):
        with pytest.raises(Forbidden, match="tenant"):
            tapis.verify(self.tapis_token(**{"tapis/tenant_id": "elsewhere"}))

    def test_other_required_claim_is_generic_401(self, tapis):
        with pytest.raises(Unauthenticated, match="could not be validated"):
            tapis.verify(self.tapis_token(**{"tapis/token_type": "refresh"}))

    def test_no_username_claim(self, tapis):
        with pytest.raises(Unauthenticated):
            tapis.verify(self.tapis_token(**{"tapis/username": None, "sub": None}))


class TestJwksCache:
    def make(self, idp, now):
        return JwksCache(f"{A}/jwks", ttl=300, min_refresh=30, timeout=1, fetch=idp, clock=lambda: now[0])

    def test_reuses_keys_within_ttl_and_refreshes_after(self):
        idp, now = FakeIdP({f"{A}/jwks": {"keys": [jwk(KEY_A, "a1")]}}), [0.0]
        cache = self.make(idp, now)
        cache.get("a1")
        cache.get("a1")
        assert len(idp.calls) == 1
        now[0] = 301
        cache.get("a1")
        assert len(idp.calls) == 2

    def test_unknown_kid_refetches_once_per_interval(self):
        idp, now = FakeIdP({f"{A}/jwks": {"keys": [jwk(KEY_A, "a1")]}}), [0.0]
        cache = self.make(idp, now)
        cache.get("a1")
        now[0] = 31
        idp.documents[f"{A}/jwks"] = {"keys": [jwk(KEY_A, "a1"), jwk(KEY_B, "rotated")]}
        assert cache.get("rotated").key_id == "rotated"  # rotation picked up
        for _ in range(5):  # forged kids cannot force more fetches
            with pytest.raises(LookupError):
                cache.get("forged")
        assert len(idp.calls) == 2

    def test_keeps_serving_cached_keys_when_the_idp_is_down(self):
        idp, now = FakeIdP({f"{A}/jwks": {"keys": [jwk(KEY_A, "a1")]}}), [0.0]
        cache = self.make(idp, now)
        cache.get("a1")
        idp.documents.clear()
        now[0] = 400
        assert cache.get("a1").key_id == "a1"

    def test_token_without_kid_uses_the_only_key(self):
        idp = FakeIdP({f"{A}/jwks": {"keys": [jwk(KEY_A, "a1")]}})
        assert self.make(idp, [0.0]).get(None).key_id == "a1"


class TestHttp:
    """Header order, Bearer stripping and none mode through a real FastAPI app."""

    async def call(self, cfg, auth, headers):
        app = FastAPI()
        problems.install(app)
        app.state.authenticator = auth
        dependency = build_dependency(cfg)

        @app.get("/me")
        async def me(user: UserContext = Depends(dependency)):
            return {"username": user.username, "issuer": user.issuer}

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
            return await client.get("/me", headers=headers)

    @pytest.fixture
    def setup(self):
        idp = two_issuer_idp()
        cfg = config(auth_preset="oidc", auth_issuers=TWO_ISSUERS, auth_headers="X-Tapis-Token,Authorization")
        return cfg, authenticator(cfg, idp)

    async def test_bearer_is_stripped(self, setup):
        cfg, auth = setup
        response = await self.call(cfg, auth, {"Authorization": f"Bearer {mint()}"})
        assert response.json() == {"username": "alice", "issuer": A}

    async def test_first_configured_header_wins(self, setup):
        cfg, auth = setup
        response = await self.call(
            cfg, auth, {"X-Tapis-Token": mint(KEY_B, "b1", B), "Authorization": "Bearer garbage"}
        )
        assert response.json()["issuer"] == B

    async def test_missing_token_lists_the_headers(self, setup):
        cfg, auth = setup
        response = await self.call(cfg, auth, {})
        assert response.status_code == 401
        assert "X-Tapis-Token" in response.json()["detail"] and "Bearer" in response.json()["detail"]

    async def test_non_bearer_authorization_is_ignored(self, setup):
        cfg, auth = setup
        assert (await self.call(cfg, auth, {"Authorization": f"Basic {mint()}"})).status_code == 401

    async def test_wrong_tenant_is_403_over_http(self):
        idp = FakeIdP({f"{A}/jwks": {"keys": [jwk(KEY_A, "a1")]}})
        cfg = config(auth_preset="tapis", auth_issuer=A, auth_jwks_url=f"{A}/jwks", auth_tenants="icicleai")
        token = mint(**{"tapis/username": "a", "tapis/tenant_id": "other", "tapis/token_type": "access"})
        response = await self.call(cfg, authenticator(cfg, idp), {"X-Tapis-Token": token})
        assert response.status_code == 403 and response.json()["code"] == "forbidden"

    async def test_none_mode_needs_no_token(self):
        cfg = config()
        response = await self.call(cfg, None, {})
        assert response.json() == {"username": "anonymous", "issuer": "none"}

    async def test_none_mode_anonymous_name_is_configurable(self):
        cfg = config(auth_anonymous_user="lab")
        assert (await self.call(cfg, None, {})).json()["username"] == "lab"


class TestServiceApp:
    """The real app (tapis preset in the test env) still demands tokens."""

    async def test_routes_require_a_token_and_probes_do_not(self, services):
        from contextlib import asynccontextmanager

        from src.app.api.deps import get_services
        from src.app.main import app

        app.dependency_overrides = {get_services: lambda: services}
        original = app.router.lifespan_context

        @asynccontextmanager
        async def _noop(_app):
            yield

        app.router.lifespan_context = _noop
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
                assert (await client.get("/v2/collections")).status_code == 401
                assert (await client.get("/v1/collections")).status_code == 401
                assert (await client.get("/healthz")).status_code == 200
                caps = (await client.get("/v2/capabilities")).json()
                assert caps["auth"] == {"preset": "tapis", "headers": ["X-Tapis-Token"]}
                schemes = (await client.get("/openapi.json")).json()["components"]["securitySchemes"]
                assert schemes == {"X-Tapis-Token": {"type": "apiKey", "in": "header", "name": "X-Tapis-Token"}}
        finally:
            app.dependency_overrides.clear()
            app.router.lifespan_context = original
