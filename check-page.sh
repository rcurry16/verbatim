#!/bin/sh
# Runs the browser tests of live.html. They need Playwright's browser, so they are kept out of check.sh.
# One-off install: uvx --from playwright==1.66.0 playwright install chromium-headless-shell
set -eu
cd "$(dirname "$0")"
# PYTHONPATH lets the tests import the code, which is one folder up
PYTHONPATH=. uvx --with numpy --with starlette --with uvicorn --with websockets --with httpx2 --with playwright==1.66.0 pytest -q tests/test_page.py "$@"
