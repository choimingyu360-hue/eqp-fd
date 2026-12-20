"""README용 화면 캡처: 데모 DB를 만들고 서버를 띄운 뒤 headless Chrome으로 찍는다.

    python scripts/capture_screens.py
"""
import sys
import threading
from pathlib import Path

from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fdc.demo import DEMO_USERS, build  # noqa: E402
from web.app import create_app  # noqa: E402

OUT = ROOT / "docs" / "images"
DB = "/tmp/fdc_capture.db"


def main():
    build(DB, seed=7, total=1400, verbose=False)
    app = create_app(DB, secret="capture")
    svc = app.config["SVC"]
    srv = make_server("127.0.0.1", 5088, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    leak = svc.q("SELECT wafer_id FROM wafers WHERE label='LEAK' AND level=2 ORDER BY seq LIMIT 1")[0]["wafer_id"]
    rf = svc.q("SELECT wafer_id FROM wafers WHERE label='RF_MATCH' AND level>=1 ORDER BY seq DESC LIMIT 1")[0]["wafer_id"]
    cid = svc.q("SELECT chamber_id FROM wafers WHERE wafer_id=?", leak)[0]["chamber_id"]
    shots = [("/", "screen_dashboard.png", 1400, 900), (f"/chambers/{cid}?n=600", "screen_chamber.png", 1400, 900),
             (f"/wafers/{leak}", "screen_wafer_leak.png", 1400, 1500), (f"/wafers/{rf}", "screen_wafer_rf.png", 1400, 760),
             ("/alarms?status=all", "screen_alarms.png", 1400, 1000), ("/models", "screen_models.png", 1400, 560),
             ("/audit", "screen_audit.png", 1400, 700)]
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        ctx = b.new_context(viewport={"width": 1400, "height": 900})
        pg = ctx.new_page()
        pg.goto("http://127.0.0.1:5088/login")
        u, pw = DEMO_USERS["engineer"]
        pg.fill("input[name=username]", u)
        pg.fill("input[name=password]", pw)
        pg.click("button")
        for path, name, w, h in shots:
            pg.set_viewport_size({"width": w, "height": h})
            pg.goto(f"http://127.0.0.1:5088{path}")
            pg.wait_for_timeout(400)
            pg.screenshot(path=str(OUT / name))
            print("saved", name)
        b.close()
    srv.shutdown()


if __name__ == "__main__":
    main()
