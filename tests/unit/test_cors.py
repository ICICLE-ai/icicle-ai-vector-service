"""Browser preflight: which headers and origins CORS lets through, per configuration."""

import os

import pytest
from httpx import ASGITransport, AsyncClient

from src.app.core.settings import Settings
from src.app.main import create_app

TAPIS = dict(auth_preset="tapis", auth_issuer="https://iss", auth_jwks_url="https://iss/jwks", auth_tenants="t1")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith("AUTH_"):
            monkeypatch.delenv(name)


async def preflight(origin="https://portal.example.org", headers="x-tapis-token", **cfg):
    app = create_app(Settings(_env_file=None, qdrant_url="http://q", **cfg))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        return await client.options("/v2/collections", headers={
            "Origin": origin, "Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": headers})


async def test_default_origins_allow_any_site():
    r = await preflight(**TAPIS)
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "https://portal.example.org"


async def test_preset_header_is_allowed_and_others_are_not():
    assert (await preflight(headers="x-tapis-token", **TAPIS)).status_code == 200
    assert (await preflight(headers="authorization", **TAPIS)).status_code == 400


async def test_auth_headers_widens_cors():
    r = await preflight(headers="authorization", auth_headers="X-Tapis-Token,Authorization", **TAPIS)
    assert r.status_code == 200


async def test_listed_origins_only():
    cfg = dict(allowed_origins="https://portal.example.org", **TAPIS)
    assert (await preflight(**cfg)).status_code == 200
    assert (await preflight(origin="https://evil.example", **cfg)).status_code == 400


async def test_no_auth_needs_no_auth_header():
    assert (await preflight(headers="content-type")).status_code == 200
