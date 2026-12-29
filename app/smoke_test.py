# -*- coding: utf-8 -*-
"""Smoke test: import app and round-trip key routes via the test_client."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app as appmod  # noqa: E402
import model_service as ms  # noqa: E402


def main():
    client = appmod.app.test_client()
    status = ms.model_status()
    print("MODEL LOADED:", status.get("loaded"), "-", status.get("algo") or status.get("message"))

    checks = [
        ("GET", "/", None),
        ("GET", "/predict", None),
        ("GET", "/dashboard", None),
        ("GET", "/about", None),
        ("GET", "/history", None),
        ("GET", "/api/model-info", None),
        ("GET", "/api/variables", None),
        ("GET", "/api/statistics", None),
        ("GET", "/api/history", None),
    ]
    ok = True
    for method, path, body in checks:
        r = client.open(path, method=method, json=body) if body else client.open(path, method=method)
        flag = "OK " if r.status_code == 200 else "FAIL"
        if r.status_code != 200:
            ok = False
        print("%s %-18s -> %d" % (flag, path, r.status_code))

    # POST /predict with sample values
    sample = ms.sample_input()
    r = client.post("/predict", data={k: str(v) for k, v in sample.items()})
    print("POST /predict        -> %d" % r.status_code)

    # POST /api/predict
    r = client.post("/api/predict", json=sample)
    print("POST /api/predict    -> %d" % r.status_code)
    if r.status_code == 200:
        j = r.get_json()
        print("   prob=%.4f tier=%s top_factors=%d" % (j["prob"], j["tier"], len(j["top_factors"])))
    elif r.status_code == 503:
        print("   model_not_ready:", r.get_json().get("message"))

    print("ALL 200:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
