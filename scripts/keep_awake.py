"""
Open the live site in a real (headless) browser so Streamlit Community Cloud
counts it as a visit. A plain HTTP request is not enough: Streamlit only counts
a browser session. If the app is already asleep, press the wake-up button.

Run by .github/workflows/keep-awake.yml. Usage: python scripts/keep_awake.py [URL]
"""

import sys

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "https://thepatternhistory.streamlit.app/"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=90_000)
    page.wait_for_timeout(8_000)
    wake = page.get_by_role("button", name="get this app back up")
    if wake.count():
        print("App was asleep: pressing the wake-up button.")
        wake.first.click()
        page.wait_for_timeout(90_000)  # give it time to boot
    else:
        print("App is awake.")
        page.wait_for_timeout(20_000)  # stay long enough to count as a session
    browser.close()
