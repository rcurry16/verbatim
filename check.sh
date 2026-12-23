#!/bin/sh
# Lints, type checks and tests the live transcription code.
set -eu
cd "$(dirname "$0")"
# DTZ is off because sessions are named and dated in the Mac's own time, so dates have no time zone on purpose
uvx ruff check --extend-ignore DTZ --line-length 120 --target-version py311 live.py live_session.py tidy.py claude.py model_server.py transcribe.py models.py setup_check.py tests
uvx --with numpy --with starlette --with uvicorn --with pytest --with anthropic==2.18.0 mypy --ignore-missing-imports live.py live_session.py tidy.py claude.py model_server.py transcribe.py models.py setup_check.py
# PYTHONPATH lets the tests import the code, which is one folder up
PYTHONPATH=. uvx --with numpy --with starlette --with uvicorn --with httpx2 --with anthropic==2.18.0 pytest -q tests --ignore tests/test_page.py
