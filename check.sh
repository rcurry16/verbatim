#!/bin/sh
# Lints, type checks and tests the live transcription code.
set -eu
cd "$(dirname "$0")"
uvx ruff check --line-length 120 --target-version py311 live.py live_session.py tidy.py claude.py model_server.py transcribe.py test_live.py test_tidy.py test_page.py
uvx --with numpy --with starlette --with uvicorn --with pytest --with anthropic==2.18.0 mypy --ignore-missing-imports live.py live_session.py tidy.py claude.py model_server.py transcribe.py
uvx --with numpy --with starlette --with uvicorn --with httpx2 --with anthropic==2.18.0 pytest -q test_live.py test_tidy.py
