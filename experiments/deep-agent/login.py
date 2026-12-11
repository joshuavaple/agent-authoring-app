"""Log in once by hand and save the browser session to auth.json.

Usage:
    uv run python login.py https://housesigma.com
Log in in the window that opens (2FA/CAPTCHA included), then press Enter here.
agent.py reuses the saved session automatically.
"""

import json
import os
import sys

from playwright.sync_api import sync_playwright

from agent import AUTH_FILE, USER_AGENT

url = sys.argv[1] if len(sys.argv) > 1 else input("Login page URL: ").strip()

with sync_playwright() as p:
    browser = p.chromium.launch(
        headless=False,
        # WSLg workarounds: windows can render but ignore mouse input otherwise
        args=[
            "--ozone-platform=x11",
            "--disable-gpu",
            "--disable-blink-features=AutomationControlled",  # hide navigator.webdriver
        ],
        ignore_default_args=["--enable-automation"],
    )
    context = browser.new_context(user_agent=USER_AGENT)
    page = context.new_page()
    page.goto(url)
    input("Log in in the browser window, then press Enter here to save the session... ")
    state = context.storage_state()
    # session cookies are credentials: create the file owner-only (0600)
    fd = os.open(AUTH_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(state, f)
    os.chmod(AUTH_FILE, 0o600)  # in case the file already existed
    browser.close()

print(f"Saved session to {AUTH_FILE}")
