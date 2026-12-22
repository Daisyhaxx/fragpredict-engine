"""web/og.html -> web/og.png (bağlantı önizleme görseli). python web/make_og.py"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="msedge")
    page = b.new_page(viewport={"width": 1200, "height": 630})
    page.goto((HERE / "og.html").as_uri())
    page.screenshot(path=str(HERE / "og.png"))
    b.close()
