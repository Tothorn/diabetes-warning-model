# -*- coding: utf-8 -*-
"""Flask demo: 糖尿病预警演示系统

Run:  D:\论文\课程设计\.venv\Scripts\python.exe app\app.py
Then: http://127.0.0.1:5000

The app degrades gracefully when model artifacts are missing: pages still
render, and the prediction view shows a friendly "模型尚未就绪" notice.
"""
import json
import os
import shutil
import sys

from flask import (Flask, abort, flash, jsonify, redirect, render_template,
                   request, send_from_directory, session, url_for)
from werkzeug.security import check_password_hash

# make sibling modules importable when run as a script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import db                                    # noqa: E402
import model_service as ms                   # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
FIGURES_SRC = os.path.join(PROJECT_ROOT, "reports", "figures")
FIGURES_DST = os.path.join(BASE_DIR, "static", "figures")
STATIC_FIG_DIR = os.path.join("figures")

app = Flask(__name__)
app.config["SECRET_KEY"] = "diabetes-demo-local-key"
app.config["JSON_AS_ASCII"] = False

# --------------------------------------------------------------------------- #
# Form specification (drives predict.html and the demo JS)
# --------------------------------------------------------------------------- #
GENDER = [("1", "男"), ("2", "女")]
EDU = [("1", "小学以下"), ("2", "小学"), ("3", "初中"), ("4", "高中/中专"),
       ("5", "大专"), ("6", "本科"), ("7", "硕士"), ("8", "博士")]
MARITAL = [("1", "已婚同住"), ("2", "已婚不同住"), ("3", "分居"), ("4", "离异"),
           ("5", "丧偶"), ("6", "未婚"), ("7", "其他")]
HUKOU = [("1", "农业户口"), ("2", "非农业户口"), ("3", "统一居民户口"),
         ("4", "没有户口"), ("5", "其他")]
BIRTHPLACE = [("1", "本县/市/区"), ("2", "本省其他县"), ("3", "外省"),
              ("4", "国外")]
SMOKE = [("0", "从不吸烟"), ("1", "已戒烟"), ("2", "现在吸烟")]
DRINK = [("0", "从不饮酒"), ("1", "偶尔饮酒"), ("2", "经常饮酒")]
YESNO = [("1", "是"), ("0", "否")]

FLAGS = [("htn", "高血压"), ("dyslipidemia", "血脂异常"), ("cancer", "癌症/恶性肿瘤"),
         ("lung", "慢性肺部疾病"), ("liver", "肝脏疾病"), ("heart", "心脏疾病"),
         ("stroke", "中风"), ("kidney", "肾脏疾病"), ("digestive", "胃/消化系统疾病"),
         ("psych", "情绪/精神问题"), ("memory", "记忆相关疾病"),
         ("arthritis", "关节炎/风湿病"), ("asthma", "哮喘")]

LABS = [("newcho", "总胆固醇", "mg/dl", 40, 600, 1),
        ("newhdl", "高密度脂蛋白", "mg/dl", 5, 150, 1),
        ("newldl", "低密度脂蛋白", "mg/dl", 5, 400, 1),
        ("newtg", "甘油三酯", "mg/dl", 10, 1500, 1),
        ("newua", "尿酸", "mg/dl", 0.5, 20, 0.1),
        ("newcrea", "肌酐", "mg/dl", 0.2, 15, 0.1),
        ("newcrp", "C反应蛋白", "mg/l", 0.01, 100, 0.01),
        ("newbun", "血尿素氮", "mg/dl", 2, 100, 1),
        ("cystatinc", "胱抑素C", "mg/l", 0.3, 8, 0.1),
        ("wbc", "白细胞计数", "10^3/uL", 1, 30, 0.1),
        ("hgb", "血红蛋白", "g/dl", 5, 22, 0.1),
        ("hematocrit", "红细胞压积", "%", 15, 65, 1),
        ("mcv", "平均红细胞体积", "fL", 40, 130, 1),
        ("platelets", "血小板计数", "10^3/uL", 20, 900, 1)]

# Full field registry: name -> dict(type, label, domain, ...)
def _build_form():
    groups = []

    demo = {"title": "人口学特征", "key": "demographic", "fields": [
        {"name": "age", "label": "年龄 (岁)", "type": "number",
         "min": 40, "max": 110, "step": 1, "value": 58, "hint": "40–110"},
        {"name": "gender", "label": "性别", "type": "select",
         "options": GENDER, "value": "1"},
        {"name": "edu", "label": "受教育程度", "type": "select",
         "options": EDU, "value": "3"},
        {"name": "marital", "label": "婚姻状况", "type": "select",
         "options": MARITAL, "value": "1"},
        {"name": "hukou", "label": "户口类型", "type": "select",
         "options": HUKOU, "value": "1"},
        {"name": "birthplace_type", "label": "出生地类型", "type": "select",
         "options": BIRTHPLACE, "value": "1"},
    ]}
    groups.append(demo)

    health_fields = []
    for name, label in FLAGS:
        health_fields.append({"name": name, "label": label, "type": "select",
                              "options": YESNO, "value": "0"})
    health_fields.append({"name": "smoke_status", "label": "吸烟状态",
                          "type": "select", "options": SMOKE, "value": "0"})
    health_fields.append({"name": "drink_status", "label": "饮酒状态",
                          "type": "select", "options": DRINK, "value": "0"})
    health_fields.append({"name": "sleep_hours", "label": "夜间睡眠 (小时)",
                          "type": "number", "min": 1, "max": 16, "step": 0.5,
                          "value": 7, "hint": "1–16"})
    groups.append({"title": "健康行为与其他慢病", "key": "health",
                   "fields": health_fields})

    groups.append({"title": "体格测量", "key": "physical", "fields": [
        {"name": "sbp_mean", "label": "平均收缩压 (mmHg)", "type": "number",
         "min": 60, "max": 300, "step": 1, "value": 130, "hint": "60–300"},
        {"name": "dbp_mean", "label": "平均舒张压 (mmHg)", "type": "number",
         "min": 30, "max": 200, "step": 1, "value": 80, "hint": "30–200"},
        {"name": "height_cm", "label": "身高 (cm)", "type": "number",
         "min": 100, "max": 250, "step": 0.5, "value": 168, "hint": "100–250"},
        {"name": "weight_kg", "label": "体重 (kg)", "type": "number",
         "min": 20, "max": 300, "step": 0.5, "value": 68, "hint": "20–300"},
        {"name": "bmi", "label": "体质指数 BMI (自动计算)", "type": "number",
         "min": 10, "max": 80, "step": 0.1, "value": 24.1, "readonly": True,
         "hint": "由身高体重自动推算"},
        {"name": "waist_cm", "label": "腰围 (cm)", "type": "number",
         "min": 40, "max": 200, "step": 0.5, "value": 88, "hint": "40–200"},
    ]})

    lab_fields = []
    for name, label, unit, lo, hi, step in LABS:
        lab_fields.append({"name": name, "label": "%s (%s)" % (label, unit),
                           "type": "number", "min": lo, "max": hi,
                           "step": step, "value": None, "hint": "%s–%s" % (lo, hi)})
    groups.append({"title": "实验室检查", "key": "lab", "fields": lab_fields})
    return groups


FORM_GROUPS = _build_form()
ALL_FIELDS = {f["name"]: f for g in FORM_GROUPS for f in g["fields"]}
LAB_DEFAULTS = {"newcho": 195, "newhdl": 45, "newldl": 120, "newtg": 165,
                "newua": 5.6, "newcrea": 0.9, "newcrp": 2.01, "newbun": 15,
                "cystatinc": 0.9, "wbc": 6.8, "hgb": 14.2, "hematocrit": 42,
                "mcv": 90, "platelets": 230}
for _n, _v in LAB_DEFAULTS.items():
    ALL_FIELDS[_n]["value"] = _v

TIER_CLASS = {"低风险": "tier-low", "中风险": "tier-mid", "高风险": "tier-high"}


# --------------------------------------------------------------------------- #
# startup helpers
# --------------------------------------------------------------------------- #
def _copy_figures():
    """Copy figure PNGs into app/static/figures/ on startup."""
    os.makedirs(FIGURES_DST, exist_ok=True)
    needed = ["roc_curves.png", "pr_curves.png", "calibration_curves.png",
              "dca_curves.png", "model_comparison.png",
              "confusion_matrix_best.png", "shap_summary.png"]
    copied = []
    if os.path.isdir(FIGURES_SRC):
        for name in needed:
            src = os.path.join(FIGURES_SRC, name)
            if os.path.exists(src):
                try:
                    shutil.copy2(src, os.path.join(FIGURES_DST, name))
                    copied.append(name)
                except Exception:
                    pass
    return copied


def _figure_list():
    """Figure filenames available in static/figures, with CN captions."""
    captions = {
        "roc_curves.png": "ROC 曲线（测试集，特征集C）",
        "pr_curves.png": "精确率-召回率曲线",
        "calibration_curves.png": "校准（可靠性）曲线",
        "dca_curves.png": "决策曲线分析 (DCA)",
        "model_comparison.png": "模型综合对比",
        "confusion_matrix_best.png": "最优模型混淆矩阵",
        "shap_summary.png": "SHAP 特征贡献汇总",
    }
    out = []
    if os.path.isdir(FIGURES_DST):
        for name in captions:
            if os.path.exists(os.path.join(FIGURES_DST, name)):
                out.append({"file": name, "caption": captions[name]})
    return out


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _sample_flow():
    return _read_json(os.path.join(PROJECT_ROOT, "data", "processed",
                                   "sample_flow.json"))


def _leakage_list():
    obj = _read_json(os.path.join(PROJECT_ROOT, "models",
                                  "leakage_list.json"))
    if not obj:
        return []
    if isinstance(obj, dict):
        items = obj.get("excluded_from_features", [])
        if items:
            return items
    if isinstance(obj, list):
        return obj
    return []


def _class_balance():
    """Class balance from analysis_dataset.csv if present, else None."""
    path = os.path.join(PROJECT_ROOT, "data", "processed",
                        "analysis_dataset.csv")
    if not os.path.exists(path):
        return None
    try:
        import pandas as pd
        df = pd.read_csv(path, encoding="utf-8-sig", usecols=["y"])
        n = int(len(df))
        pos = int((df["y"] == 1).sum())
        neg = int((df["y"] == 0).sum())
        return {"n": n, "positive": pos, "negative": neg,
                "prevalence": round(100.0 * pos / n, 2) if n else 0.0}
    except Exception:
        return None


def _metrics_table():
    """Flatten metrics.json into rows for the dashboard table."""
    metrics = ms.load_metrics()
    rows = []
    for set_name in ("A", "B", "C"):
        models = metrics.get(set_name, {})
        if not isinstance(models, dict):
            continue
        for model_name, m in models.items():
            if not isinstance(m, dict):
                continue
            rows.append({
                "set": set_name, "model": model_name,
                "roc_auc": m.get("roc_auc"), "pr_auc": m.get("pr_auc"),
                "brier": m.get("brier"), "threshold": m.get("threshold"),
                "sensitivity": m.get("sensitivity"),
                "specificity": m.get("specificity"),
                "ppv": m.get("ppv"), "npv": m.get("npv"),
                "f1": m.get("f1"),
            })
    return rows


def _per_domain_counts():
    counts = {}
    for v in db.list_variables():
        counts[v["domain"]] = counts.get(v["domain"], 0) + 1
    if not counts:
        # fall back to features.json
        fj = ms.load_features_json()
        for s in ("A", "B", "C"):
            counts["feature_set_" + s] = len(fj.get(s, []) or [])
    return counts


def _collect_inputs(form):
    """Pull all known fields from a submitted form into a typed dict."""
    data = {}
    for name, spec in ALL_FIELDS.items():
        raw = form.get(name)
        if raw is None or raw == "":
            data[name] = None
            continue
        if spec["type"] == "number":
            try:
                data[name] = float(raw)
            except Exception:
                data[name] = None
        else:
            try:
                data[name] = float(raw)
            except Exception:
                data[name] = raw
    return data


# --------------------------------------------------------------------------- #
# context
# --------------------------------------------------------------------------- #
@app.context_processor
def inject_globals():
    return {"project_title": "基于多源数据融合的糖尿病预警模型研究",
            "model_status": ms.model_status()}


@app.template_filter("fmt_num")
def fmt_num(v, nd=3):
    try:
        return ("%%.%df" % nd) % float(v)
    except Exception:
        return "—"


@app.template_filter("fmt_pct")
def fmt_pct(v, nd=1):
    try:
        return ("%%.%df%%" % nd) % (float(v) * 100)
    except Exception:
        return "—"


# --------------------------------------------------------------------------- #
# pages
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    return render_template("index.html", active="index",
                           status=ms.model_status(),
                           metrics_rows=_metrics_table()[:3])


@app.route("/predict", methods=["GET"])
def predict_form():
    return render_template("predict.html", active="predict",
                           groups=FORM_GROUPS, status=ms.model_status(),
                           sample=ms.sample_input())


@app.route("/predict", methods=["POST"])
def predict_submit():
    data = _collect_inputs(request.form)
    try:
        result = ms.predict(data)
    except ms.ModelNotReady as exc:
        flash(str(exc), "warning")
        return render_template("predict.html", active="predict",
                               groups=FORM_GROUPS, status=ms.model_status(),
                               sample=ms.sample_input(),
                               submitted=data), 200

    tier = result["tier"]
    try:
        db.add_prediction(data, result["prob"], tier,
                          result["top_factors"], result["model_version"])
    except Exception:
        pass
    return render_template(
        "result.html", active="predict", prob=result["prob"], tier=tier,
        tier_class=TIER_CLASS.get(tier, ""), top_factors=result["top_factors"],
        model_version=result["model_version"], threshold=result["threshold"],
        set_name=result.get("set_name", ""), inputs=data,
        status=ms.model_status())


@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html", active="dashboard", status=ms.model_status(),
        sample_flow=_sample_flow(), balance=_class_balance(),
        metrics_rows=_metrics_table(), figures=_figure_list(),
        leakage=_leakage_list(), domain_counts=_per_domain_counts(),
        model_versions=db.list_model_versions(),
        variables=db.list_variables())


@app.route("/history")
def history():
    records = db.list_predictions(limit=200)
    parsed = []
    for r in records:
        try:
            inputs = json.loads(r["input_json"] or "{}")
        except Exception:
            inputs = {}
        try:
            factors = json.loads(r["top_factors_json"] or "[]")
        except Exception:
            factors = []
        parsed.append({
            "id": r["id"], "created_at": r["created_at"],
            "prob": r["prob"], "tier": r["tier"],
            "model_version": r["model_version"], "factors": factors[:3],
            "n_fields": len(inputs),
        })
    return render_template("history.html", active="history", records=parsed,
                           total=len(parsed))


@app.route("/history/clear", methods=["POST"])
def history_clear():
    n = db.clear_predictions()
    flash("已清空 %d 条历史记录。" % n, "info")
    return redirect(url_for("history"))


@app.route("/about")
def about():
    return render_template("about.html", active="about", status=ms.model_status())


# --------------------------------------------------------------------------- #
# optional minimal auth (admin)
# --------------------------------------------------------------------------- #
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = db.verify_user(request.form.get("username", ""),
                              request.form.get("password", ""))
        if user:
            session["user"] = user
            flash("登录成功，欢迎 %s。" % user["username"], "success")
            return redirect(url_for("admin"))
        flash("用户名或密码错误。", "danger")
    return render_template("login.html", active="login")


@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("已退出登录。", "info")
    return redirect(url_for("index"))


@app.route("/admin")
def admin():
    if not session.get("user"):
        flash("请先登录。", "warning")
        return redirect(url_for("login"))
    if session["user"].get("role") != "admin":
        abort(403)
    return render_template("admin.html", active="admin",
                           users=db.list_users())


# --------------------------------------------------------------------------- #
# JSON API
# --------------------------------------------------------------------------- #
@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    if isinstance(payload, dict) and isinstance(payload.get("features"), dict):
        payload = payload["features"]
    data = {}
    for name in ALL_FIELDS:
        v = payload.get(name)
        if v is None or v == "":
            data[name] = None
            continue
        try:
            data[name] = float(v)
        except Exception:
            data[name] = v
    try:
        result = ms.predict(data)
    except ms.ModelNotReady as exc:
        return jsonify({"error": "model_not_ready", "message": str(exc)}), 503
    try:
        db.add_prediction(data, result["prob"], result["tier"],
                          result["top_factors"], result["model_version"])
    except Exception:
        pass
    return jsonify({
        "prob": round(result["prob"], 6),
        "tier": result["tier"],
        "top_factors": result["top_factors"],
        "model_version": result["model_version"],
        "threshold": result["threshold"],
    })


@app.route("/api/model-info")
def api_model_info():
    metrics = ms.load_metrics()
    features = ms.load_features_json()
    status = ms.model_status()
    return jsonify({"status": status, "metrics": metrics,
                    "feature_sets": {"A": features.get("A", []),
                                     "B": features.get("B", []),
                                     "C": features.get("C", [])},
                    "categorical": features.get("categorical", [])})


@app.route("/api/statistics")
def api_statistics():
    return jsonify({
        "sample_flow": _sample_flow(),
        "class_balance": _class_balance(),
        "domain_counts": _per_domain_counts(),
        "metrics": _metrics_table(),
    })


@app.route("/api/history")
def api_history():
    return jsonify({"count": len(db.list_predictions()),
                    "records": db.list_predictions(limit=200)})


@app.route("/api/variables")
def api_variables():
    domain = request.args.get("domain")
    return jsonify({"count": len(db.list_variables(domain)),
                    "variables": db.list_variables(domain)})


# --------------------------------------------------------------------------- #
# bootstrap
# --------------------------------------------------------------------------- #
def bootstrap():
    _copy_figures()
    db.init_db(app, seed_demo=True)


bootstrap()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
