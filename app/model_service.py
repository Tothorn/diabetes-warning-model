# -*- coding: utf-8 -*-
"""Lazy model loading + prediction + explanation for the demo.

Loads the joblib artifact produced by src/train.py, builds a one-row frame
with exactly the feature columns the pipeline expects, runs predict_proba and
returns a human-readable top-factor list (SHAP when importable, otherwise
feature_importances_ / coefficients).

The loader is deliberately tolerant of key layouts:
    pipeline | model | estimator        -> the fitted estimator/pipeline
    threshold                            -> decision threshold
    feature_columns | features           -> ordered feature list
    feature_sets | sets                  -> {"A": [...], "B": [...], "C": [...]}
    algo | model | model_name            -> string label
"""
import json
import os
import threading

import numpy as np
import pandas as pd

try:
    import joblib
except Exception:                                     # pragma: no cover
    joblib = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
BEST_PATH = os.path.join(MODELS_DIR, "best_model.joblib")

# Fallback tier cut points (task-specified) if metrics do not define them.
DEFAULT_LOW = 0.05
DEFAULT_HIGH = 0.15

_LOCK = threading.Lock()
_CACHE = {"obj": None, "error": None, "loaded": False}


class ModelNotReady(Exception):
    """Raised when the model artifact is absent or unusable."""


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def load_metrics():
    return _read_json(os.path.join(MODELS_DIR, "metrics.json")) or {}


def load_features_json():
    return _read_json(os.path.join(MODELS_DIR, "features.json")) or {}


def _candidate_paths():
    """best_model.joblib first, else best artifact by metrics.json AUC."""
    if os.path.exists(BEST_PATH):
        return BEST_PATH
    try:
        files = [f for f in os.listdir(MODELS_DIR)
                 if f.endswith(".joblib") and not f.startswith("test_")]
    except Exception:
        files = []
    if not files:
        return None
    metrics = load_metrics()
    best, best_auc = None, -1.0
    for f in files:
        set_name, model_name = _split_artifact_name(f)
        auc = -1.0
        try:
            auc = float(metrics.get(set_name, {}).get(model_name, {})
                        .get("roc_auc", -1.0))
        except Exception:
            auc = -1.0
        # prefer feature set C, then higher AUC
        score = (set_name == "C", auc)
        if best is None or score > best[0]:
            best = (score, os.path.join(MODELS_DIR, f))
    return best[1] if best else None


def _split_artifact_name(fname):
    stem = fname[:-len(".joblib")]
    if "_" in stem:
        s, m = stem.split("_", 1)
        if s in ("A", "B", "C"):
            return s, m
    return "?", stem


def _first_present(d, keys):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return None


def _normalize(blob, path):
    """Return a dict with pipeline/threshold/feature_columns/algo/sets."""
    if not isinstance(blob, dict):
        # a bare estimator/pipeline was dumped
        raise ModelNotReady("模型文件格式无法识别（期望 dict 含 pipeline）。")
    pipeline = _first_present(blob, ("pipeline", "model", "estimator"))
    if pipeline is None:
        raise ModelNotReady("模型文件中未找到 pipeline/model/estimator。")

    threshold = _first_present(blob, ("threshold",))
    feature_columns = _first_present(blob, ("feature_columns", "features",
                                            "feature_names"))
    algo = _first_present(blob, ("algo", "model_name", "model", "name"))
    if isinstance(algo, dict):
        algo = None

    metrics = load_metrics()
    features_json = load_features_json()
    sets = _first_present(blob, ("feature_sets", "sets")) or {}

    set_name, model_name = _split_artifact_name(os.path.basename(path))
    if not isinstance(feature_columns, (list, tuple)):
        feature_columns = (sets.get(set_name)
                           or features_json.get(set_name)
                           or features_json.get("C"))
    if feature_columns is None:
        raise ModelNotReady("无法确定模型所需特征列（feature_columns 缺失）。")
    feature_columns = list(feature_columns)

    if threshold is None:
        threshold = metrics.get(set_name, {}).get(model_name, {}).get(
            "threshold")
    if threshold is None:
        threshold = 0.5
    try:
        threshold = float(threshold)
    except Exception:
        threshold = 0.5

    # derive the model's own metrics block (for tier cut points / display)
    m_metrics = {}
    for s_key in (set_name, "C", "B", "A"):
        for m_key in (model_name,):
            blk = metrics.get(s_key, {}).get(m_key)
            if isinstance(blk, dict) and blk:
                m_metrics = blk
                break
        if m_metrics:
            break

    label = algo or ("%s|%s" % (set_name, model_name))
    return {
        "pipeline": pipeline,
        "threshold": threshold,
        "feature_columns": feature_columns,
        "feature_sets": sets or {k: v for k, v in features_json.items()
                                 if k in ("A", "B", "C")},
        "categorical": (blob.get("categorical")
                        if isinstance(blob.get("categorical"), list)
                        else features_json.get("categorical", [])),
        "numeric": (blob.get("numeric")
                    if isinstance(blob.get("numeric"), list)
                    else features_json.get("numeric", [])),
        "algo": str(label),
        "model_name": str(model_name),
        "set_name": str(set_name),
        "metrics": m_metrics,
        "metadata": blob.get("metadata", {}),
    }


def get_model(force=False):
    """Lazily load and cache the artifact. Raises ModelNotReady on failure."""
    with _LOCK:
        if _CACHE["loaded"] and not force:
            if _CACHE["error"]:
                raise ModelNotReady(_CACHE["error"])
            return _CACHE["obj"]
        _CACHE["loaded"] = True
        _CACHE["obj"] = None
        _CACHE["error"] = None
        if joblib is None:
            _CACHE["error"] = "joblib 未安装，无法加载模型。"
            raise ModelNotReady(_CACHE["error"])
        path = _candidate_paths()
        if not path:
            _CACHE["error"] = ("模型尚未就绪，请先运行 src\\train.py")
            raise ModelNotReady(_CACHE["error"])
        try:
            blob = joblib.load(path)
            obj = _normalize(blob, path)
        except ModelNotReady:
            raise
        except Exception as exc:
            _CACHE["error"] = "模型加载失败：%s" % exc
            raise ModelNotReady(_CACHE["error"])
        obj["artifact_path"] = path
        _CACHE["obj"] = obj
        return obj


def model_status():
    """Non-raising status used by templates/dashboard."""
    try:
        obj = get_model()
        return {"loaded": True, "algo": obj["algo"],
                "name": obj.get("model_name", ""),
                "set_name": obj.get("set_name", ""),
                "threshold": obj["threshold"],
                "n_features": len(obj["feature_columns"]),
                "path": os.path.basename(obj.get("artifact_path", ""))}
    except ModelNotReady as exc:
        return {"loaded": False, "message": str(exc)}
    except Exception as exc:                          # pragma: no cover
        return {"loaded": False, "message": str(exc)}


# --------------------------------------------------------------------------- #
# tier logic
# --------------------------------------------------------------------------- #
def tier_cutpoints():
    """Return (low_cut, high_cut). Reads metrics if a labelled cut exists."""
    low, high = DEFAULT_LOW, DEFAULT_HIGH
    metrics = load_metrics()
    try:
        obj = get_model()
        m = obj.get("metrics") or {}
        # train.py stores a single screening operating threshold; use it as the
        # high cut point, clamped to a sensible screening range.
        if m.get("threshold") is not None:
            t = float(m["threshold"])
            high = max(low + 0.01, min(0.60, t))
    except Exception:
        pass
    return low, high


def tier_for(prob):
    low, high = tier_cutpoints()
    if prob < low:
        return "低风险"
    if prob < high:
        return "中风险"
    return "高风险"


# --------------------------------------------------------------------------- #
# prediction
# --------------------------------------------------------------------------- #
def _build_frame(input_dict, feature_columns):
    """One-row DataFrame with exactly feature_columns, coerced numeric."""
    row = {}
    for col in feature_columns:
        if col in input_dict:
            row[col] = input_dict[col]
        else:
            row[col] = np.nan
    frame = pd.DataFrame([row], columns=list(feature_columns))
    for col in frame.columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def predict(input_dict):
    """Return dict(prob, tier, top_factors, model_version, ...)."""
    obj = get_model()
    cols = obj["feature_columns"]
    X = _build_frame(input_dict, cols)
    pipeline = obj["pipeline"]
    try:
        proba = pipeline.predict_proba(X)
        prob = float(np.asarray(proba)[0, 1])
    except Exception as exc:
        raise ModelNotReady("模型预测失败：%s" % exc)

    top_factors = explain(X, obj)
    return {
        "prob": prob,
        "tier": tier_for(prob),
        "top_factors": top_factors,
        "model_version": obj["algo"],
        "threshold": obj["threshold"],
        "set_name": obj.get("set_name", ""),
        "feature_columns": cols,
    }


# --------------------------------------------------------------------------- #
# explanations
# --------------------------------------------------------------------------- #
def _pipeline_parts(pipeline):
    if hasattr(pipeline, "named_steps"):
        pre = pipeline.named_steps.get("pre")
        clf = pipeline.named_steps.get("clf") or pipeline.steps[-1][1]
        return pre, clf
    return None, pipeline


def _feature_names(pre, cols):
    if pre is not None:
        try:
            names = list(pre.get_feature_names_out())
            return [n.split("__", 1)[-1] for n in names]
        except Exception:
            pass
    return list(cols)


def explain(X, obj):
    """Top contributing factors for a single row.

    Order of preference: SHAP -> tree feature_importances_ -> |coef|.
    Returns a list of {feature, label, value, contribution, direction}.
    """
    pipeline = obj["pipeline"]
    cols = obj["feature_columns"]
    pre, clf = _pipeline_parts(pipeline)
    try:
        Xt = pre.transform(X) if pre is not None else X.values
    except Exception:
        Xt = np.asarray(X, dtype=float)
    Xt = np.asarray(Xt, dtype=float)
    names = _feature_names(pre, cols)
    if Xt.ndim == 1:
        Xt = Xt.reshape(1, -1)

    raw_contrib = None
    method = None

    # 1) SHAP
    try:
        import shap
        if clf.__class__.__name__ in ("RandomForestClassifier",
                                      "HistGradientBoostingClassifier",
                                      "DecisionTreeClassifier",
                                      "GradientBoostingClassifier",
                                      "ExtraTreesClassifier",
                                      "CatBoostClassifier"):
            expl = shap.TreeExplainer(clf)
            sv = expl.shap_values(Xt)
        else:
            expl = shap.LinearExplainer(clf, Xt)
            sv = expl.shap_values(Xt)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, -1]
        raw_contrib = sv[0]
        method = "SHAP"
    except Exception:
        raw_contrib = None

    # 2) tree feature importances (global) as a magnitude proxy
    if raw_contrib is None:
        imp = getattr(clf, "feature_importances_", None)
        if imp is not None and len(imp) == len(names):
            raw_contrib = np.asarray(imp, dtype=float)
            method = "feature_importance"

    # 3) linear coefficients
    if raw_contrib is None:
        coef = getattr(clf, "coef_", None)
        if coef is not None:
            coef = np.asarray(coef).ravel()
            if len(coef) == len(names):
                # scale coefficient by standardized value (Xt already scaled)
                raw_contrib = coef * Xt[0]
                method = "coef*value"

    if raw_contrib is None:
        return []

    raw_contrib = np.nan_to_num(np.asarray(raw_contrib, dtype=float))

    # Aggregation to the *raw* feature level (collapse one-hot columns)
    agg = {}
    for name, contrib in zip(names, raw_contrib):
        base = name
        # strip onehot_"gender_1.0" style suffixes -> raw column
        for c in cols:
            if name == c or name.startswith(c + "_") or name.startswith(c):
                base = c
                break
        agg[base] = agg.get(base, 0.0) + float(contrib)

    # current raw values for display
    row = X.iloc[0].to_dict()
    labels = _label_map()
    items = []
    for feat, contrib in agg.items():
        items.append({
            "feature": feat,
            "label": labels.get(feat, feat),
            "value": _nice(row.get(feat)),
            "contribution": contrib,
            "direction": "↑风险" if contrib >= 0 else "↓风险",
            "method": method,
        })
    items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    # normalize contributions to percentages of total absolute effect
    total = sum(abs(d["contribution"]) for d in items) or 1.0
    for d in items:
        d["weight"] = round(100.0 * abs(d["contribution"]) / total, 1)
        d["contribution"] = round(d["contribution"], 4)
    return items[:8]


def _label_map():
    try:
        import db
        return db.variable_label_map()
    except Exception:
        try:
            from . import db  # type: ignore
            return db.variable_label_map()
        except Exception:
            return {}


def _nice(v):
    try:
        f = float(v)
        if not np.isfinite(f):
            return "缺失"
        if f.is_integer():
            return int(f)
        return round(f, 2)
    except Exception:
        return v


def sample_input():
    """Default sample values for the '载入示例' button (male, 58y, set C)."""
    return {
        "age": 58, "gender": 1, "edu": 3, "marital": 1, "hukou": 1,
        "birthplace_type": 1,
        "htn": 1, "dyslipidemia": 1, "cancer": 0, "lung": 0, "liver": 0,
        "heart": 0, "stroke": 0, "kidney": 0, "digestive": 0, "psych": 0,
        "memory": 0, "arthritis": 0, "asthma": 0,
        "smoke_status": 2, "drink_status": 2, "sleep_hours": 7,
        "sbp_mean": 138, "dbp_mean": 86, "height_cm": 170, "weight_kg": 74,
        "bmi": 25.6, "waist_cm": 92,
        "newcho": 195, "newhdl": 45, "newldl": 120, "newtg": 165,
        "newua": 5.6, "newcrea": 0.9, "newcrp": 2.01, "newbun": 15,
        "cystatinc": 0.9, "wbc": 6.8, "hgb": 14.2, "hematocrit": 42,
        "mcv": 90, "platelets": 230,
    }
