# -*- coding: utf-8 -*-
"""Capture clean full-page UI screenshots of the Flask demo into reports/figures."""
import os
import sys

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:5000"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "figures")

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def find_edge():
    for p in EDGE_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def launch(pw):
    edge = find_edge()
    errors = []
    # 1) bundled chromium if it ever became available
    try:
        return pw.chromium.launch(headless=True), "chromium"
    except Exception as e:
        errors.append("chromium: %s" % e)
    # 2) installed Edge via channel
    try:
        return pw.chromium.launch(channel="msedge", headless=True), "msedge-channel"
    except Exception as e:
        errors.append("msedge-channel: %s" % e)
    # 3) installed Edge via explicit executable path
    if edge:
        try:
            return pw.chromium.launch(executable_path=edge, headless=True), "msedge-exe"
        except Exception as e:
            errors.append("msedge-exe: %s" % e)
    raise RuntimeError("No usable browser:\n" + "\n".join(errors))


PAGES = [
    ("home", "/", "ui_home.png"),
    ("predict", "/predict", "ui_predict.png"),
    ("dashboard", "/dashboard", "ui_dashboard.png"),
    ("history", "/history", "ui_history.png"),
    ("about", "/about", "ui_about.png"),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    results = []
    with sync_playwright() as pw:
        browser, how = launch(pw)
        ctx = browser.new_context(
            viewport={"width": 1440, "height": 900},
            device_scale_factor=2,
            locale="zh-CN",
            user_agent=("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/120.0 Safari/537.36"),
        )
        page = ctx.new_page()

        print("BROWSER=%s" % how)

        for name, path, fname in PAGES:
            resp = page.goto(BASE + path, wait_until="networkidle", timeout=30000)
            status = resp.status if resp else None
            page.wait_for_timeout(400)
            out = os.path.join(OUT, fname)
            page.screenshot(path=out, full_page=True)
            results.append((name, page.url, status, out, os.path.getsize(out)))
            print("CAPTURE %-9s status=%s url=%s -> %s (%d bytes)" %
                  (name, status, page.url, fname, os.path.getsize(out)))

        # result page: fill form and submit
        page.goto(BASE + "/predict", wait_until="networkidle", timeout=30000)
        try:
            page.click("#load-sample", timeout=5000)
            page.wait_for_timeout(400)
            print("SAMPLE-BUTTON clicked")
        except Exception as e:
            print("SAMPLE-BUTTON unavailable: %s" % e)
        # ensure a few fields have sane values regardless
        # HTML5 step constraint (min=0.01, step=0.1) makes the sample's
        # newcrp=2.1 invalid; set a valid value so the form can submit.
        try:
            el = page.query_selector("[data-field='newcrp']")
            if el:
                el.fill("2.01")
        except Exception:
            pass
        fills = {
            "[data-field='age']": "58",
            "[data-field='height_cm']": "168",
            "[data-field='weight_kg']": "68",
            "[data-field='sbp_mean']": "130",
            "[data-field='dbp_mean']": "80",
            "[data-field='waist_cm']": "88",
        }
        for sel, val in fills.items():
            try:
                el = page.query_selector(sel)
                if el and not el.get_attribute("readonly"):
                    el.fill(val)
            except Exception:
                pass
        page.evaluate("() => { const h=document.querySelector('[data-field=\"height_cm\"]'); if(h) h.dispatchEvent(new Event('input',{bubbles:true})); const w=document.querySelector('[data-field=\"weight_kg\"]'); if(w) w.dispatchEvent(new Event('input',{bubbles:true})); }")
        page.wait_for_timeout(300)
        page.click("form#predict-form button[type='submit']", timeout=10000)
        page.wait_for_load_state("networkidle", timeout=30000)
        page.wait_for_timeout(500)
        out = os.path.join(OUT, "ui_result.png")
        page.screenshot(path=out, full_page=True)
        results.append(("result", page.url, None, out, os.path.getsize(out)))
        print("CAPTURE result    url=%s -> ui_result.png (%d bytes)" %
              (page.url, os.path.getsize(out)))

        # optional login page
        try:
            resp = page.goto(BASE + "/login", wait_until="networkidle", timeout=30000)
            if resp and resp.status == 200:
                page.wait_for_timeout(300)
                out = os.path.join(OUT, "ui_login.png")
                page.screenshot(path=out, full_page=True)
                results.append(("login", page.url, resp.status, out, os.path.getsize(out)))
                print("CAPTURE login     status=%s url=%s -> ui_login.png (%d bytes)" %
                      (resp.status, page.url, os.path.getsize(out)))
            else:
                print("LOGIN skipped status=%s" % (resp.status if resp else None))
        except Exception as e:
            print("LOGIN skipped: %s" % e)

        ctx.close()
        browser.close()

    print("\nSUMMARY")
    for name, url, status, out, size in results:
        print("  %-9s %s  %s  %d bytes" % (name, status, out, size))


if __name__ == "__main__":
    main()
