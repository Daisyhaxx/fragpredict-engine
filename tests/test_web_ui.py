"""Ana sayfa (web/index.html) yeni tasarım ve API sözleşmesi testleri.

    python tests/test_web_ui.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["SUPABASE_URL"] = ""
os.environ["SUPABASE_KEY"] = ""

FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("OK    " if cond else "FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def test_js_syntax() -> None:
    node = shutil.which("node")
    if not node:
        print("SKIP  node bulunamadı, JS sözdizimi denetimi atlandı")
        return
    for name in ("index.html", "docs.html"):
        html = (ROOT / "web" / name).read_text(encoding="utf-8")
        scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
            f.write("\n".join(f"(async function(){{\n{s}\n}});" for s in scripts))
        r = subprocess.run([node, "--check", f.name], capture_output=True, text=True)
        os.unlink(f.name)
        check(r.returncode == 0, f"web/{name}: {len(scripts)} betik sözdizimi" + ("" if r.returncode == 0 else "\n" + r.stderr[:600]))


def test_api_and_html_contract() -> None:
    from fastapi.testclient import TestClient
    import api.main as api_main

    with TestClient(api_main.app) as client:
        r_home = client.get("/")
        check(r_home.status_code == 200, "GET / -> 200")
        html = r_home.text
        for required_id in ("team1", "team2", "submit", "result", "model-info", "error", "res-empty", "manual-bar"):
            check(f'id="{required_id}"' in html, f"web/index.html #{required_id} içeriyor")

        r_model = client.get("/api/v1/model")
        check(r_model.status_code == 200, "GET /api/v1/model -> 200")
        mdata = r_model.json()
        check(bool(mdata.get("model_version")), f"/api/v1/model model_version döndürüyor ({mdata.get('model_version')})")

        for path, kind in (("/robots.txt", "text/plain"), ("/sitemap.xml", "application/xml"), ("/og.png", "image/png")):
            r = client.get(path)
            check(r.status_code == 200 and r.headers["content-type"].startswith(kind), f"GET {path} -> 200 {kind}")
        check('property="og:image"' in html, "ana sayfada önizleme etiketleri var")
        check(client.get("/track-record/home.json").status_code == 200, "GET /track-record/home.json -> 200")

        r_tr_json = client.get("/track-record.json")
        check(r_tr_json.status_code == 200 and isinstance(r_tr_json.json(), list), "GET /track-record.json -> 200 liste")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def seed_records(db: Path) -> bool:
    """2 yaklaşan, 1 bugün başlamış, 1 bayat bekleyen ve 3 sonuçlu kayıt. marketing/ yoksa False."""
    if importlib.util.find_spec("marketing") is None:
        return False
    from datetime import timedelta
    from marketing.track_record import store
    con, real, now = store.connect(db), store.utc_now, store.utc_now()
    try:
        for hours, a, b, p, score in ((5, "Team Vitality", "Natus Vincere", .62, None), (30, "MOUZ", "<b>Kötü</b> Takım", .5, None),
                                      (-1, "G2 Esports", "FaZe Clan", .4, None), (-60, "Eski", "Bayat", .4, None),
                                      (-50, "1w Team", "FURIA Esports", .24, (0, 2)), (-51, "Aurora", "Falcons", .7, (1, 2)),
                                      (-52, "Heroic", "BIG", .5, (2, 1))):
            store.utc_now = lambda h=hours: now + timedelta(hours=h - 10)
            payload = {"series_overall": {"team1_win_probability": p}, "model_version": "pg-28",
                       "lineup": [{"map": m, "role": "pick", "team1_win_probability": p} for m in ("Mirage", "Nuke", "Inferno")]}
            i = store.add_prediction(con, event="Test Kupası", tier="tier1", best_of=3, team1=a, team2=b,
                                     match_time=now + timedelta(hours=hours), result=payload, data_as_of="2026-12-19")
            store.utc_now = lambda: now
            if score:
                store.set_result(con, i, *score)
    finally:
        store.utc_now = real
        con.close()
    return True


def check_home(browser, base: str, seeded: bool) -> None:
    for lang, width in (("tr", 1280), ("en", 390)):
        page = browser.new_context(viewport={"width": width, "height": 900}, locale=lang, timezone_id="Europe/Istanbul").new_page()
        page.goto(base + "/", wait_until="networkidle")
        if seeded:
            up = page.locator("#up-list .match")
            check(up.count() == 3, f"{lang}/{width}: başlamış + yaklaşan 3 maç var, bayat kayıt yok ({up.count()})")
            check({"tr": "Başladı", "en": "Started"}[lang] in up.first.inner_text(), f"{lang}: başlamış maç işaretli")
            check({"tr": "%62", "en": "62%"}[lang] in up.nth(1).inner_text() and "Mirage, Nuke, Inferno" in up.nth(1).inner_text(),
                  f"{lang}: olasılık ve olası haritalar görünür")
            check("<b>Kötü</b>" in up.nth(2).inner_text(), f"{lang}: takım adı HTML olarak çalışmaz")
            check((up.first.get_attribute("href") or "").startswith("/track-record/"), f"{lang}: kart maçın sayfasına gider")
            marks = page.locator("#rec-list .mark").all_inner_texts()
            check(marks == ["✓", "✕", "–"], f"{lang}: sonuçlar en yeniden eskiye ve doğru işaretli {marks}")
            check(page.locator("#rec-list .res").first.inner_text().find("1win") >= 0, f"{lang}: görünen takım adı kullanıldı")
        nav = page.locator(".site-head .nav a").first
        check(nav.is_visible(), f"{lang}/{width}: üst menü görünür")
        gap = page.evaluate("document.querySelector('.home-hero .eyebrow').getBoundingClientRect().top - document.querySelector('.site-head').getBoundingClientRect().bottom")
        check(gap >= 16, f"{width}: başlık üst çubuğa yapışmıyor ({gap:.0f}px)")
        over = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        check(over <= 0, f"{width}: yatay taşma yok")
        page.context.close()


def test_browser_flows() -> None:
    if importlib.util.find_spec("playwright") is None:
        print("SKIP  playwright kurulu değil, tarayıcı testi atlandı")
        return
    from playwright.sync_api import sync_playwright

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    tmp = Path(tempfile.mkdtemp(prefix="web_ui_"))
    seeded = seed_records(tmp / "x.db")
    env = dict(os.environ, SUPABASE_URL="", SUPABASE_KEY="", PYTHONIOENCODING="utf-8", TRACK_RECORD_DB=str(tmp / "x.db"))
    srv = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as resp:
                    h = json.load(resp)
                break
            except OSError:
                if srv.poll() is not None:
                    check(False, "API sunucusu başlamadı:\n" + srv.stderr.read().decode("utf-8", "replace")[-1200:])
                    return
                time.sleep(0.5)
        else:
            check(False, "API 60 sn içinde açılmadı")
            return

        check(h.get("supabase_connected") is False, "test sırasında Supabase kapalı")
        errors: list[str] = []
        bad_http: list[str] = []

        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(channel="msedge", headless=True)
            except Exception:
                browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.on("console", lambda m: m.type == "error" and errors.append(f"console: {m.text}"))
            page.on("response", lambda r: r.status >= 400 and r.url.startswith(base) and bad_http.append(f"{r.status} {r.url}"))

            # 0) Yaklaşan maçlar, son sonuçlar, telefon düzeni
            check_home(browser, base, seeded)

            # 1) İlk açılış ve boş sonuç durumu
            page.goto(base + "/", wait_until="networkidle")
            check(page.locator("#res-empty").is_visible(), "ilk açılışta boş sonuç kartı görünür")
            check(not page.locator("#result").is_visible(), "ilk açılışta #result gizli")
            info_txt = page.inner_text("#model-info")
            check("pg-28" in info_txt and "NaN" not in info_txt, "model bilgileri eksiksiz yüklendi")

            # 2) Doğrulama hatası: aynı takım
            page.fill("#team1", "Team Vitality")
            page.fill("#team2", "Team Vitality")
            page.click("#submit")
            check(page.locator("#error").is_visible(), "aynı takım doğrulama hatası gösterildi")

            # 3) Bo3 tahmini
            page.fill("#team2", "Natus Vincere")
            page.click("#submit")
            page.wait_for_selector("#result:not([hidden])", timeout=20000)
            check(not page.locator("#error").is_visible(), "geçerli tahminde hata gizlendi")
            check(page.locator("#lineup-rows tr").count() == 3, "Bo3 için 3 harita satırı render edildi")
            check("%" in page.inner_text("#result"), "tahmin yüzdeleri gösterildi")

            # 4) Elle harita seçimi ve sıfırlama
            first_select = page.locator("#lineup-rows select.mapsel").first
            orig_map = first_select.input_value()
            opts = page.locator("#lineup-rows select.mapsel").first.locator("option").all_inner_texts()
            alt_map = next(m for m in opts if m != orig_map)
            first_select.select_option(alt_map)
            page.wait_for_selector("#manual-bar:not([hidden])", timeout=20000)
            check(page.locator("#manual-bar").is_visible(), "elle harita değişiminde uyarı şeridi göründü")
            page.click("#reset")
            page.wait_for_function("document.getElementById('manual-bar').hidden === true", timeout=20000)
            check(not page.locator("#manual-bar").is_visible(), "Model tahminini göster sıfırlaması çalıştı")

            # 5) Bo1 formatına geçiş
            page.locator("input[name='bo'][value='1']").check(force=True)
            page.wait_for_function("document.querySelectorAll('#lineup-rows tr').length === 1", timeout=20000)
            check(page.locator("#lineup-rows tr").count() == 1, "Bo1 geçişinde tek harita satırı gösterildi")

            # 6) EN / TR dil geçişi
            page.click("button[data-lang='en']")
            check("Model's prediction" in page.inner_text("#res-h"), "EN dil geçişi çalıştı")
            page.click("button[data-lang='tr']")
            check("Modelin tahmini" in page.inner_text("#res-h"), "TR dil geçişi çalıştı")

            # 7) Mobil görünüm taşma kontrolü (390x844)
            page.set_viewport_size({"width": 390, "height": 844})
            overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth + 1")
            check(not overflow, "390px mobil görünümde yatay taşma yok")

            # 8) /docs API dokümantasyonu yeni tasarım ve etkileşim testi
            page.set_viewport_size({"width": 1280, "height": 900})
            page.goto(base + "/docs", wait_until="networkidle")
            page.wait_for_selector("#endpoints .endpoint", timeout=10000)
            ep_count = page.locator("#endpoints .endpoint").count()
            check(ep_count >= 5, f"/docs üzerinde uç noktalar çizildi ({ep_count})")
            check(page.locator(".site-head .nav a[aria-current='page']").inner_text().strip() == "API", "/docs üst menüde API aktif")
            page.click("button[data-lang='en']")
            page.wait_for_function("document.getElementById('schema-link').textContent === 'openapi.en.json'", timeout=5000)
            check("Getting started" in page.inner_text("#baslarken"), "/docs EN şema ve dil geçişi çalıştı")
            health_card = page.locator("#get-health")
            health_card.locator("button.send").click()
            health_card.locator(".out:not([hidden]) pre.code:not([hidden])").wait_for(timeout=10000)
            check("200" in health_card.locator(".status").inner_text(), "/docs 'Try it' /health 200 döndü")
            page.set_viewport_size({"width": 390, "height": 844})
            docs_overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth + 1")
            check(not docs_overflow, "/docs 390px mobil görünümde yatay taşma yok")

            browser.close()

        check(not errors, "sayfa/konsol hatası yok" + ("" if not errors else ":\n  " + "\n  ".join(errors[:10])))
        check(not bad_http, "beklenmeyen HTTP >=400 yanıtı yok" + ("" if not bad_http else ":\n  " + "\n  ".join(bad_http[:10])))
    finally:
        srv.terminate()
        srv.wait(timeout=20)


if __name__ == "__main__":
    test_js_syntax()
    test_api_and_html_contract()
    test_browser_flows()
    print(f"\n{'HEPSİ GEÇTİ' if not FAILS else f'{len(FAILS)} HATA'}")
    sys.exit(1 if FAILS else 0)
