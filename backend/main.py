"""FastAPI ASGI entrypoint for TradeMind AI (`uvicorn backend.main:app`)."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from api_server import app  # noqa: E402, F401
