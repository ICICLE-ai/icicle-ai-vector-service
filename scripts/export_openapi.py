#!/usr/bin/env python3
"""Generate ``openapi.json`` from the app.

The spec is built from a fixed baseline (Tapis preset, no shared
collections), ignoring any local ``.env``, so it is identical on every machine.
Security schemes come from ``AUTH_HEADERS`` via the auth dependency.

    python scripts/export_openapi.py           # write openapi.json
    python scripts/export_openapi.py --check   # fail if it is out of date (CI)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "openapi.json"

SERVERS = [
    {"url": "https://icicleaivecserver.pods.icicleai.tapis.io", "description": "Production (ICICLE AI Tapis pod)"},
    {"url": "http://localhost:8000", "description": "Local development"},
]

_BASELINE = {
    "QDRANT_URL": "http://localhost:6333",
    "AUTH_PRESET": "tapis",
    "TAPIS_ISSUER": "https://icicleai.tapis.io/v3/tokens",
    "TAPIS_JWKS_URL": "https://issuer.example.org/jwks.json",
    "TAPIS_TENANT_ID": "icicleai",
}
_OVERRIDABLE = ("AUTH_", "TAPIS_", "SHARED_", "RERANK_", "MAX_", "SPARSE_")


def build() -> dict:
    for key in list(os.environ):
        if key.startswith(_OVERRIDABLE):
            del os.environ[key]
    os.environ.update(_BASELINE)
    sys.path.insert(0, str(ROOT))
    os.chdir(tempfile.gettempdir())  # Settings reads ./.env; there is none here.
    from src.app.main import app

    spec = app.openapi()
    spec["servers"] = SERVERS
    return spec


def main() -> int:
    rendered = json.dumps(build(), indent=2, ensure_ascii=False) + "\n"
    if "--check" in sys.argv:
        if not SPEC_PATH.exists() or SPEC_PATH.read_text() != rendered:
            print("openapi.json is out of date. Run: python scripts/export_openapi.py")
            return 1
        print("openapi.json is up to date")
        return 0
    SPEC_PATH.write_text(rendered)
    spec = json.loads(rendered)
    print(f"Wrote openapi.json (v{spec['info']['version']}, {len(spec['paths'])} paths)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
