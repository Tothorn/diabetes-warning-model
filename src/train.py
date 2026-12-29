# -*- coding: utf-8 -*-
"""STEP 5-7 - Model training / evaluation for the CHARLS 2011 cross-sectional
diabetes-screening model.

Inputs : data\processed\analysis_dataset.csv
Outputs: models\*.joblib, models\metrics.json, models\features.json,
         models\test_predictions_*.csv,
         reports\tables\model_metrics.{csv,md}, reports\tables\shap_importance.csv,
         reports\figures\*.png

Run: D:\论文\课程设计\.venv\Scripts\python.exe src\train.py
"""
import os
import sys
import json
import time
import warnings

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier,
                              HistGradientBoostingClassifier)
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, confusion_matrix,
                             roc_curve, precision_recall_curve,
                             precision_score, recall_score, f1_score)
import statsmodels.api as sm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ---------------------------------------------------------------- optional
try:
    from catboost import CatBoostClassifier
    CAT_AVAILABLE = True
    try:
        import catboost as _cb
        CAT_VERSION = _cb.__version__
    except Exception:
        CAT_VERSION = "unknown"
except Exception as exc:            # pragma: no cover
    CAT_AVAILABLE = False
    CAT_VERSION = None
    print("WARNING: catboost not importable (%s) -> skipping catboost model" % exc)

try:
    import shap
    SHAP_AVAILABLE = True
    try:
        SHAP_VERSION = shap.__version__
    except Exception:
        SHAP_VERSION = "unknown"
except Exception as exc:            # pragma: no cover
    SHAP_AVAILABLE = False
    SHAP_VERSION = None
    print("WARNING: shap not importable (%s) -> SHAP step skipped" % exc)

DATA = os.path.join("data", "processed", "analysis_dataset.csv")
MODELS = "models"
REPORTS = "reports"
FIGS = os.path.join(REPORTS, "figures")
TABLES = os.path.join(REPORTS, "tables")
for d in (MODELS, FIGS, TABLES):
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------- feature sets
SET_A = ["age", "gender", "edu", "marital", "hukou", "birthplace_type",
         "htn", "dyslipidemia", "cancer", "lung", "liver", "heart", "stroke",
         "kidney", "digestive", "psych", "memory", "arthritis", "asthma",
         "smoke_status", "drink_status", "sleep_hours"]
SET_B = SET_A + ["sbp_mean", "dbp_mean", "height_cm", "weight_kg", "bmi",
                 "waist_cm"]
SET_C = SET_B + ["newcho", "newhdl", "newldl", "newtg", "newua", "newcrea",
                 "newcrp", "newbun", "cystatinc",
                 "wbc", "hgb", "hematocrit", "mcv", "platelets"]
FEATURE_SETS = {"A": SET_A, "B": SET_B, "C": SET_C}

CATEGORICAL = {"gender", "edu", "marital", "hukou", "birthplace_type",
               "htn", "dyslipidemia", "cancer", "lung", "liver", "heart",
               "stroke", "kidney", "digestive", "psych", "memory",
               "arthritis", "asthma", "smoke_status", "drink_status"}


# ---------------------------------------------------------------- helpers
def make_preprocessor(features):
    cat = [f for f in features if f in CATEGORICAL]
    num = [f for f in features if f not in CATEGORICAL]
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler())])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore",
                                 sparse_output=False)),
    ])
    return ColumnTransformer([("num", num_pipe, num),
                              ("cat", cat_pipe, cat)])


def get_feature_names(pre, features):
    try:
        names = list(pre.get_feature_names_out())
    except Exception:
        names = list(features)
    out = []
    for n in names:
        n = n.split("__", 1)[-1]
        out.append(n)
    return out


def pick_threshold(y, p, target_sens=0.80):
    """Favor sensitivity>=target_sens, then maximize specificity.
    Tie-break: higher threshold. Falls back to Youden-J if no threshold
    reaches the sensitivity target."""
    grid = np.unique(np.round(np.clip(p, 0.001, 0.999), 4))
    best = None
    fallback = None
    for t in grid:
        yhat = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        j = sens + spec - 1.0
        if sens >= target_sens:
            key = (spec, t)
            if best is None or key > best[0]:
                best = (key, t, sens, spec)
        if fallback is None or j > fallback[0]:
            fallback = (j, t, sens, spec)
    if best is not None:
        return best[1], best[2], best[3], "sens>=0.80 then max-spec (tie: higher thr)"
    return fallback[1], fallback[2], fallback[3], "youden-j fallback (sens target unreachable)"


def metrics_at(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    f1 = (2 * ppv * sens / (ppv + sens)) if (ppv and sens and not np.isnan(ppv)
                                              and not np.isnan(sens)) else np.nan
    return {"sensitivity": float(sens), "specificity": float(spec),
            "ppv": float(ppv), "npv": float(npv),
            "f1": float(f1) if f1 == f1 else float("nan"),
            "confusion": {"tn": int(tn), "fp": int(fp),
                          "fn": int(fn), "tp": int(tp)}}


def calibrate(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    try:
        X = sm.add_constant(logit, has_constant="add")
        res = sm.Logit(np.asarray(y, dtype=float), X).fit(disp=0)
        return float(res.params[0]), float(res.params[1])
    except Exception:
        return float("nan"), float("nan")


# ---------------------------------------------------------------- model zoo
def build_model(name, features):
    pre = make_preprocessor(features)
    if name == "logistic":
        clf = LogisticRegression(class_weight="balanced", max_iter=2000,
                                 random_state=SEED)
    elif name == "randomforest":
        clf = RandomForestClassifier(class_weight="balanced",
                                     n_estimators=400, random_state=SEED,
                                     n_jobs=-1)
    elif name == "histgb":
        clf = HistGradientBoostingClassifier(random_state=SEED)
    elif name == "catboost":
        if not CAT_AVAILABLE:
            return None, None
        clf = CatBoostClassifier(iterations=300, learning_rate=0.05,
                                 depth=6, l2_leaf_reg=3.0,
                                 random_seed=SEED, verbose=0,
                                 thread_count=4, allow_writing_files=False)
    else:
        raise ValueError(name)
    return pre, Pipeline([("pre", pre), ("clf", clf)])


def proba(model, X):
    p = model.predict_proba(X)
    return p[:, 1]


def evaluate_set(set_name, features, df, use_catboost_pipeline=True):
    """Train all models for one feature set. Returns (results, preds)."""
    X = df[features].copy()
    y = df["y"].astype(int).values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20,
                                          stratify=y, random_state=SEED)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, preds = {}, {}
    for name in ["logistic", "randomforest", "histgb", "catboost"]:
        pre, pipe = build_model(name, features)
        if pipe is None:
            continue
        t0 = time.time()
        # ---- OOF probabilities on the training set (leakage-free) --------
        try:
            oof = cross_val_predict(pipe, Xtr, ytr, cv=skf,
                                    method="predict_proba", n_jobs=1)[:, 1]
        except Exception as exc:
            print("   !! %s OOF failed (%s) -> skipping" % (name, exc))
            continue
        thr, oof_sens, oof_spec, rule = pick_threshold(ytr, oof)
        # ---- final fit on the full training set -------------------------
        pipe.fit(Xtr, ytr)
        pte = proba(pipe, Xte)
        m = {"roc_auc": float(roc_auc_score(yte, pte)),
             "pr_auc": float(average_precision_score(yte, pte)),
             "brier": float(brier_score_loss(yte, pte)),
             "threshold": float(thr),
             "oof_sensitivity": float(oof_sens),
             "oof_specificity": float(oof_spec),
             "threshold_rule": rule,
             "n_train": int(len(ytr)), "n_test": int(len(yte)),
             "pos_train": int(ytr.sum()), "pos_test": int(yte.sum())}
        m.update(metrics_at(yte, pte, thr))
        ci, cs = calibrate(yte, pte)
        m["calibration_intercept"] = ci
        m["calibration_slope"] = cs
        results[name] = m
        preds[name] = (yte, pte)
        joblib.dump({"pipeline": pipe, "threshold": float(thr),
                     "features": features, "set": set_name, "model": name,
                     "metadata": m},
                    os.path.join(MODELS, "%s_%s.joblib" % (set_name, name)))
        pd.DataFrame({"y_true": yte, "y_prob": pte}).to_csv(
            os.path.join(MODELS, "test_predictions_%s_%s.csv" % (set_name, name)),
            index=False, encoding="utf-8-sig")
        print("   [%s/%s] AUC=%.4f  PR=%.4f  Brier=%.4f  thr=%.3f  "
              "(%.1fs)" % (set_name, name, m["roc_auc"], m["pr_auc"],
                           m["brier"], thr, time.time() - t0))
    return results, preds


# ---------------------------------------------------------------- plotting
def plot_roc(all_preds, path):
    plt.figure(figsize=(7, 6))
    for label, (yte, pte) in all_preds.items():
        fpr, tpr, _ = roc_curve(yte, pte)
        plt.plot(fpr, tpr, lw=1.7,
                 label="%s (AUC=%.3f)" % (label, roc_auc_score(yte, pte)))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    plt.xlabel("1 - specificity (FPR)")
    plt.ylabel("Sensitivity (TPR)")
    plt.title("ROC curves - test set (feature set C)")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def plot_pr(all_preds, path):
    plt.figure(figsize=(7, 6))
    for label, (yte, pte) in all_preds.items():
        pre, rec, _ = precision_recall_curve(yte, pte)
        plt.plot(rec, pre, lw=1.7, label="%s (AP=%.3f)"
                 % (label, average_precision_score(yte, pte)))
    base = np.mean(next(iter(all_preds.values()))[0])
    plt.axhline(base, color="k", ls="--", lw=1, label="prevalence=%.3f" % base)
    plt.xlabel("Recall (sensitivity)")
    plt.ylabel("Precision (PPV)")
    plt.title("Precision-recall curves - test set (feature set C)")
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def plot_calibration(all_preds, path, n_bins=10):
    plt.figure(figsize=(7, 6))
    for label, (yte, pte) in all_preds.items():
        bins = np.linspace(0, 1, n_bins + 1)
        idx = np.digitize(pte, bins) - 1
        xs, ys = [], []
        for b in range(n_bins):
            m = idx == b
            if m.sum() > 0:
                xs.append(pte[m].mean())
                ys.append(yte[m].mean())
        plt.plot(xs, ys, "o-", lw=1.5, ms=4, label=label)
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title("Calibration (reliability) curves - test set (set C)")
    plt.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def plot_dca(all_preds, path):
    plt.figure(figsize=(7, 6))
    yte = next(iter(all_preds.values()))[0]
    n = len(yte)
    prev = yte.mean()
    pts = np.linspace(0.01, 0.60, 60)
    for label, (yte_m, pte) in all_preds.items():
        nb = []
        for pt in pts:
            yhat = (pte >= pt).astype(int)
            tp = int(((yhat == 1) & (yte_m == 1)).sum())
            fp = int(((yhat == 1) & (yte_m == 0)).sum())
            nb.append(tp / n - fp / n * (pt / (1 - pt)))
        plt.plot(pts, nb, lw=1.6, label=label)
    treat_all = [prev - (1 - prev) * (pt / (1 - pt)) for pt in pts]
    plt.plot(pts, treat_all, "k--", lw=1, label="treat all")
    plt.axhline(0, color="grey", ls=":", lw=1, label="treat none")
    plt.ylim(-0.05, max(0.15, prev + 0.03))
    plt.xlabel("Threshold probability")
    plt.ylabel("Net benefit")
    plt.title("Decision curve analysis - test set (set C)")
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def plot_model_comparison(rows, path):
    labels = ["%s|%s" % (r["set"], r["model"]) for r in rows]
    x = np.arange(len(rows))
    w = 0.28
    plt.figure(figsize=(max(8, len(rows) * 0.55), 6))
    plt.bar(x - w, [r["roc_auc"] for r in rows], w, label="ROC-AUC")
    plt.bar(x, [r["pr_auc"] for r in rows], w, label="PR-AUC")
    plt.bar(x + w, [r["brier"] for r in rows], w, label="Brier")
    plt.xticks(x, labels, rotation=60, ha="right", fontsize=7)
    plt.ylabel("value")
    plt.title("Model comparison (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def plot_confusion(yte, pte, thr, title, path):
    tn, fp, fn, tp = confusion_matrix(yte, (pte >= thr).astype(int),
                                      labels=[0, 1]).ravel()
    cm = np.array([[tn, fp], [fn, tp]])
    plt.figure(figsize=(5, 4.4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="black", fontsize=13)
    plt.xticks([0, 1], ["pred 0", "pred 1"])
    plt.yticks([0, 1], ["true 0", "true 1"])
    plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


# ---------------------------------------------------------------- SHAP
def run_shap(df, sets_results, preds):
    out_csv = os.path.join(TABLES, "shap_importance.csv")
    fig = os.path.join(FIGS, "shap_summary.png")
    if not SHAP_AVAILABLE:
        with open(out_csv, "w", encoding="utf-8") as fh:
            fh.write("# shap not available\n")
        print("SHAP: skipped (not importable)")
        return
    # best tree model by test ROC-AUC across sets
    best = None
    for s, res in sets_results.items():
        for name in ("randomforest", "histgb", "catboost"):
            if name in res:
                rec = ("%s" % s, name, res[name]["roc_auc"])
                if best is None or rec[2] > best[2]:
                    best = rec
    s_name, m_name, auc = best
    print("SHAP: best tree model = set %s / %s (AUC=%.4f)" % (s_name, m_name, auc))
    blob = joblib.load(os.path.join(MODELS, "%s_%s.joblib" % (s_name, m_name)))
    pipe = blob["pipeline"]
    features = blob["features"]
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    X = df[features]
    _, Xte, _, _ = train_test_split(X, df["y"].astype(int).values,
                                    test_size=0.20, stratify=df["y"].astype(int).values,
                                    random_state=SEED)
    if len(Xte) > 2000:
        Xte = Xte.sample(n=2000, random_state=SEED)
    Xt = np.asarray(pre.transform(Xte), dtype=float)
    names = get_feature_names(pre, features)
    try:
        expl = shap.TreeExplainer(clf)
        sv = expl.shap_values(Xt)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        sv = np.asarray(sv)
    except Exception as exc:
        print("   TreeExplainer failed (%s) -> shap.Explainer fallback" % exc)
        expl = shap.Explainer(clf.predict, Xt, feature_names=names)
        sv = expl(Xt).values
        sv = np.asarray(sv)
    mean_abs = np.abs(sv).mean(axis=0)
    imp = (pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
           .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    imp.to_csv(out_csv, index=False, encoding="utf-8-sig")
    plt.figure()
    shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=20)
    plt.title("SHAP summary - set %s / %s" % (s_name, m_name), fontsize=10)
    plt.tight_layout()
    plt.savefig(fig, dpi=140, bbox_inches="tight")
    plt.close()
    print("   SHAP importance -> %s (%d features)" % (out_csv, len(imp)))


# ---------------------------------------------------------------- main
def main():
    print("=" * 78)
    print("train.py  |  catboost=%s  shap=%s" % (CAT_VERSION, SHAP_VERSION))
    print("=" * 78)
    if not os.path.exists(DATA):
        print("analysis_dataset.csv not found - waiting up to 5 min ...")
        waited = 0
        while not os.path.exists(DATA) and waited < 300:
            time.sleep(15)
            waited += 15
        if not os.path.exists(DATA):
            print("ERROR: %s still missing. Aborting." % DATA)
            sys.exit(1)
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    df["ID"] = df["ID"].astype(str)
    print("Loaded %s : shape=%s  positives=%d (%.2f%%)"
          % (DATA, df.shape, int(df["y"].sum()),
             100 * df["y"].mean()))
    missing = [f for f in SET_C if f not in df.columns]
    if missing:
        print("WARNING: missing feature cols: %s" % missing)

    all_results, all_preds_by_set = {}, {}
    for s_name in ("A", "B", "C"):
        print("-" * 78)
        print("Feature set %s : %d features" % (s_name, len(FEATURE_SETS[s_name])))
        res, preds = evaluate_set(s_name, FEATURE_SETS[s_name], df)
        all_results[s_name] = res
        all_preds_by_set[s_name] = preds

    # ---- persistence -----------------------------------------------------
    with open(os.path.join(MODELS, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2)
    with open(os.path.join(MODELS, "features.json"), "w", encoding="utf-8") as fh:
        json.dump({"A": SET_A, "B": SET_B, "C": SET_C,
                   "categorical": sorted(CATEGORICAL)}, fh, indent=2)

    # ---- metrics table ---------------------------------------------------
    rows = []
    for s in ("A", "B", "C"):
        for m, v in all_results[s].items():
            rows.append({"set": s, "model": m,
                         "roc_auc": v["roc_auc"], "pr_auc": v["pr_auc"],
                         "brier": v["brier"], "threshold": v["threshold"],
                         "sensitivity": v["sensitivity"],
                         "specificity": v["specificity"],
                         "ppv": v["ppv"], "npv": v["npv"], "f1": v["f1"]})
    tbl = pd.DataFrame(rows).sort_values(["set", "roc_auc"], ascending=[True, False])
    tbl.to_csv(os.path.join(TABLES, "model_metrics.csv"), index=False,
               encoding="utf-8-sig")

    cols = ["set", "model", "roc_auc", "pr_auc", "brier", "sensitivity",
            "specificity", "ppv", "npv", "f1"]
    with open(os.path.join(TABLES, "model_metrics.md"), "w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(cols) + " |\n")
        fh.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for _, r in tbl.iterrows():
            fh.write("| " + " | ".join(
                ("%.4f" % r[c]) if isinstance(r[c], float) else str(r[c])
                for c in cols) + " |\n")

    # ---- console table ---------------------------------------------------
    print("=" * 78)
    print("FINAL COMPARISON (test set)")
    print("=" * 78)
    hdr = "%-3s %-13s %7s %7s %7s %7s %7s %7s %7s" % (
        "set", "model", "ROC", "PR", "Brier", "Sens", "Spec", "PPV", "F1")
    print(hdr)
    print("-" * len(hdr))
    for _, r in tbl.iterrows():
        print("%-3s %-13s %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f" % (
            r["set"], r["model"], r["roc_auc"], r["pr_auc"], r["brier"],
            r["sensitivity"], r["specificity"], r["ppv"], r["f1"]))
    best_row = tbl.sort_values("roc_auc", ascending=False).iloc[0]
    print("-" * len(hdr))
    print("BEST overall: set %s / %s  ROC-AUC=%.4f" % (
        best_row["set"], best_row["model"], best_row["roc_auc"]))

    # ---- figures ---------------------------------------------------------
    print("-" * 78)
    print("Rendering figures ...")
    cpreds = {"%s" % m: all_preds_by_set["C"][m] for m in all_preds_by_set["C"]}
    plot_roc(cpreds, os.path.join(FIGS, "roc_curves.png"))
    plot_pr(cpreds, os.path.join(FIGS, "pr_curves.png"))
    plot_calibration(cpreds, os.path.join(FIGS, "calibration_curves.png"))
    plot_dca(cpreds, os.path.join(FIGS, "dca_curves.png"))
    plot_model_comparison(rows, os.path.join(FIGS, "model_comparison.png"))
    # best model within set C
    if cpreds:
        best_c = max(cpreds, key=lambda m: all_results["C"][m]["roc_auc"])
        yte, pte = cpreds[best_c]
        plot_confusion(yte, pte, all_results["C"][best_c]["threshold"],
                       "Confusion matrix - set C / %s (thr=%.3f)"
                       % (best_c, all_results["C"][best_c]["threshold"]),
                       os.path.join(FIGS, "confusion_matrix_best.png"))
        print("   best set-C model: %s (AUC=%.4f)"
              % (best_c, all_results["C"][best_c]["roc_auc"]))
    print("   figures -> %s" % FIGS)

    # ---- SHAP ------------------------------------------------------------
    print("-" * 78)
    run_shap(df, all_results, all_preds_by_set)

    print("=" * 78)
    print("DONE.")
    print("=" * 78)


if __name__ == "__main__":
    main()
