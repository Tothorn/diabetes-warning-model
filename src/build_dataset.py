# -*- coding: utf-8 -*-
"""STEP 2-4 of the CHARLS 2011 cross-sectional diabetes-screening pipeline.

Builds the analysis dataset by:
  * loading the four 2011 modules (demographic / health / biomarker / blood),
  * constructing a leakage-free feature frame,
  * constructing the multi-component reference label y (STEP 2),
  * applying conservative plausibility cleaning to physical + lab measures,
  * asserting that no label variable leaked into the feature frame,
  * saving analysis_dataset.csv, variable_dictionary.csv, sample_flow.json,
    and models/leakage_list.json.

Run:  .venv\Scripts\python.exe src\build_dataset.py
"""
import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

RAW = os.path.join("data", "raw")
PROC = os.path.join("data", "processed")
MODELS = "models"
os.makedirs(PROC, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

SEED = 42
np.random.seed(SEED)

FILES = {
    "demographic": "demographic_2011.dta",
    "health": "health_2011.dta",
    "biomarker": "biomarker_2011.dta",
    "blood": "blood_2011.dta",
}


def load(name):
    return pd.read_stata(os.path.join(RAW, FILES[name]),
                         convert_categoricals=False)


def num(s):
    """Coerce (possibly object-coded) Stata column to numeric."""
    if s.dtype == object:
        return pd.to_numeric(s, errors="coerce")
    return s.astype(float)


def recode_yesno(s):
    """1 (Yes) -> 1 ; 2 (No) -> 0 ; anything else -> NaN."""
    x = num(s)
    out = pd.Series(np.nan, index=x.index, dtype=float)
    out[x == 1] = 1.0
    out[x == 2] = 0.0
    return out


def recode_flag(s, valid=(1, 2)):
    """Chronic-disease flag: valid[0] -> 1 (present) else 0 -> NaN."""
    x = num(s)
    out = pd.Series(np.nan, index=x.index, dtype=float)
    out[x == valid[0]] = 1.0
    out[x == valid[1]] = 0.0
    return out


def clean_range(s, lo, hi):
    """Set values outside [lo, hi] (and non-finite) to NaN. Returns cleaned."""
    x = num(s)
    bad = (~np.isfinite(x)) | (x < lo) | (x > hi)
    x = x.mask(bad)
    return x


# --------------------------------------------------------------------------
# Conservative plausibility rules (documented in variable_dictionary + report)
# --------------------------------------------------------------------------
LAB_RULES = {
    "newcho":     (40.0, 600.0),
    "newhdl":     (5.0, 150.0),
    "newldl":     (5.0, 400.0),
    "newtg":      (10.0, 1500.0),
    "newua":      (0.5, 20.0),
    "newcrea":    (0.2, 15.0),
    "newcrp":     (0.01, 100.0),
    "newbun":     (2.0, 100.0),
    "cystatinc":  (0.3, 8.0),
    "wbc":        (1.0, 30.0),
    "hgb":        (5.0, 22.0),
    "hematocrit": (15.0, 65.0),
    "mcv":        (40.0, 130.0),
    "platelets":  (20.0, 900.0),
}

PHYS_RULES = {
    "sbp":   (60.0, 300.0),
    "dbp":   (30.0, 200.0),
    "height_cm": (100.0, 250.0),
    "weight_kg": (20.0, 300.0),
    "waist_cm":  (40.0, 200.0),
    "bmi":   (10.0, 80.0),
    "sleep_hours": (1.0, 16.0),
    "age":   (40.0, 110.0),
}


def main():
    print("=" * 90)
    print("STEP 2-4  Build analysis dataset")
    print("=" * 90)

    demo = load("demographic")
    health = load("health")
    biom = load("biomarker")
    blood = load("blood")
    for nm, d in [("demographic", demo), ("health", health),
                  ("biomarker", biom), ("blood", blood)]:
        print("  loaded %-12s %s" % (nm, d.shape))

    flow = []
    flow.append({"step": "demographic_raw", "n": int(len(demo))})
    flow.append({"step": "health_raw", "n": int(len(health))})
    flow.append({"step": "biomarker_raw", "n": int(len(biom))})
    flow.append({"step": "blood_raw", "n": int(len(blood))})

    # ---- ID normalisation (store as 11-digit string) ---------------------
    def fix_id(d):
        d = d.copy()
        d["ID"] = d["ID"].astype(str).str.strip()
        return d

    demo, health, biom, blood = map(fix_id, (demo, health, biom, blood))

    # ======================================================================
    # STEP 2  Reference label
    # ======================================================================
    print("\n--- STEP 2: reference label components ---")

    # Components are keyed by ID and merged (health and blood have
    # DIFFERENT row counts and are NOT positionally aligned).
    # (a) self-report diabetes (health)
    self_rep = recode_yesno(health["da007_3_"])
    # (b) diabetes treatment: da014s1..s4 -> non-missing == selected
    #     (STEP 1 finding: s1 stores 1, s2 stores 2, s3 stores 3, s4 stores 4)
    s1 = num(health["da014s1"]); s2 = num(health["da014s2"])
    s3 = num(health["da014s3"]); s4 = num(health["da014s4"])
    treat_sel = (s1.notna() | s2.notna() | s3.notna())
    treat_avail = (s1.notna() | s2.notna() | s3.notna() | s4.notna())

    # IMPORTANT: da014* is a NESTED question, asked only of people who
    # self-reported diabetes (da007_3_==1). For a person who reported "No"
    # (da007_3_==2), diabetes treatment is trivially negative AND known, so
    # the treatment component is AVAILABLE for them. Only self-reported
    # diabetics who did not answer da014 leave the treatment component unknown.
    self_rep_code = num(health["da007_3_"])
    treat_avail_eff = ((self_rep_code == 2) | treat_avail)
    LH = pd.DataFrame({
        "ID": health["ID"].values,
        "self_rep": self_rep.values,
        "treat_sel": treat_sel.values,
        "treat_avail": treat_avail_eff.values,
    })
    # (c)(d) blood-derived
    a1c = num(blood["newhba1c"]); glu = num(blood["newglu"])
    fast = num(blood["qc1_va003"])
    LB = pd.DataFrame({
        "ID": blood["ID"].values,
        "a1c": a1c.values,
        "glu": glu.values,
        "fast": fast.values,
    })

    lab = LH.merge(LB, on="ID", how="inner")
    comp_a = (lab["self_rep"] == 1.0)
    avail_a = lab["self_rep"].notna()
    comp_b = lab["treat_sel"].astype(bool)
    avail_b = lab["treat_avail"].astype(bool)
    comp_c = (lab["a1c"] >= 6.5)
    avail_c = lab["a1c"].notna()
    comp_d = (lab["fast"] == 1) & (lab["glu"] >= 126)
    avail_d = lab["fast"].isin([1, 2]) & lab["glu"].notna()

    comps = pd.DataFrame({
        "ID": lab["ID"].values,
        "c_self_report": comp_a.values.astype(bool),
        "c_treatment": comp_b.values.astype(bool),
        "c_a1c": comp_c.values.astype(bool),
        "c_fpg": comp_d.values.astype(bool),
        "avail_self_report": avail_a.values.astype(bool),
        "avail_treatment": avail_b.values.astype(bool),
        "avail_a1c": avail_c.values.astype(bool),
        "avail_fpg": avail_d.values.astype(bool),
    })

    n_a = int(comps["c_self_report"].sum())
    n_b = int(comps["c_treatment"].sum())
    n_c = int(comps["c_a1c"].sum())
    n_d = int(comps["c_fpg"].sum())
    print("  (a) self-report da007_3_==1   positives: %d" % n_a)
    print("  (b) treatment da014s1-3 selected positives: %d" % n_b)
    print("  (c) newhba1c >= 6.5            positives: %d" % n_c)
    print("  (d) fasting & newglu >= 126    positives: %d" % n_d)

    print("\n  SANITY CHECK:")
    print("    HbA1c>=6.5 = %d   (expected ~561)" % n_c)
    print("    newglu>=126 (any) = %d ; fasting&newglu>=126 = %d   "
          "(expected ~1.5k)" % (int((glu >= 126).sum()), n_d))
    print("    base (health n blood on ID) = %d" % len(comps))

    any_pos = (comps["c_self_report"] | comps["c_treatment"]
               | comps["c_a1c"] | comps["c_fpg"])
    all_avail = (comps["avail_self_report"] & comps["avail_treatment"]
                 & comps["avail_a1c"] & comps["avail_fpg"])
    y = pd.Series(np.nan, index=comps.index, dtype=float)
    y[(any_pos).values] = 1.0
    y[((~any_pos) & all_avail).values] = 0.0
    comps["y"] = y.values

    n_pos = int((comps["y"] == 1).sum())
    n_neg = int((comps["y"] == 0).sum())
    n_unk = int(comps["y"].isna().sum())
    print("\n  total positive = %d ; total negative = %d ; excluded "
          "(unknown) = %d ; base N = %d"
          % (n_pos, n_neg, n_unk, len(comps)))

    flow.append({"step": "label_total_positive", "n": n_pos})
    flow.append({"step": "label_total_negative", "n": n_neg})
    flow.append({"step": "label_unknown_excluded", "n": n_unk})

    # ======================================================================
    # STEP 3  Feature construction (leakage-free)
    # ======================================================================
    print("\n--- STEP 3: feature construction ---")

    F = pd.DataFrame(index=demo.index)
    F["ID"] = demo["ID"]

    # demographics
    age = 2011.0 - num(demo["ba002_1"])
    age = clean_range(age, *PHYS_RULES["age"])
    F["age"] = age.values

    g = num(demo["rgender"])
    gender = pd.Series(np.nan, index=demo.index)
    gender[g == 1] = 1.0   # male
    gender[g == 2] = 2.0   # female
    F["gender"] = gender.values

    edu = num(demo["bd001"])
    edu = edu.where(edu.between(1, 11))
    F["edu"] = edu.values

    mar = num(demo["be001"])
    mar = mar.where(mar.between(1, 8))
    F["marital"] = mar.values

    hk = num(demo["bc001"])
    hk = hk.where(hk.between(1, 6))
    F["hukou"] = hk.values

    bp = num(demo["bb002"])
    bp = bp.where(bp.between(1, 4))
    F["birthplace_type"] = bp.values

    # health features live in a separate ID-keyed frame (health has a
    # different row count than demographic; merge below).
    H = pd.DataFrame({"ID": health["ID"]})
    flag_map = [
        ("htn", "da007_1_"), ("dyslipidemia", "da007_2_"),
        ("cancer", "da007_4_"), ("lung", "da007_5_"),
        ("liver", "da007_6_"), ("heart", "da007_7_"),
        ("stroke", "da007_8_"), ("kidney", "da007_9_"),
        ("digestive", "da007_10_"), ("psych", "da007_11_"),
        ("memory", "da007_12_"), ("arthritis", "da007_13_"),
        ("asthma", "da007_14_"),
    ]
    for name, src in flag_map:
        H[name] = recode_flag(health[src]).values

    # smoking -> 3 categories
    smk = num(health["da059"])
    still = num(health["da061"])
    smoke = pd.Series(np.nan, index=health.index)
    smoke[smk == 2] = 0.0                       # never
    smoke[(smk == 1) & (still == 2)] = 1.0      # former
    smoke[(smk == 1) & (still == 1)] = 2.0      # current
    H["smoke_status"] = smoke.values

    # drinking -> categorical (da067: 1 regular, 2 occasional, 3 none)
    drk = num(health["da067"])
    drink = pd.Series(np.nan, index=health.index)
    drink[drk == 3] = 0.0   # never / none of these
    drink[drk == 2] = 1.0   # less than once a month
    drink[drk == 1] = 2.0   # more than once a month
    H["drink_status"] = drink.values

    # sleep
    sleep = clean_range(health["da049"], *PHYS_RULES["sleep_hours"])
    H["sleep_hours"] = sleep.values

    # physical (biomarker module)
    sbp = pd.concat([clean_range(biom["qa003"], *PHYS_RULES["sbp"]),
                     clean_range(biom["qa007"], *PHYS_RULES["sbp"]),
                     clean_range(biom["qa011"], *PHYS_RULES["sbp"])], axis=1)
    dbp = pd.concat([clean_range(biom["qa004"], *PHYS_RULES["dbp"]),
                     clean_range(biom["qa008"], *PHYS_RULES["dbp"]),
                     clean_range(biom["qa012"], *PHYS_RULES["dbp"])], axis=1)

    hgt = clean_range(biom["qi002"], *PHYS_RULES["height_cm"])
    wgt = clean_range(biom["ql002"], *PHYS_RULES["weight_kg"])
    wst = clean_range(biom["qm002"], *PHYS_RULES["waist_cm"])
    bmi = wgt / (hgt / 100.0) ** 2
    bmi = clean_range(bmi, *PHYS_RULES["bmi"])

    P = pd.DataFrame({
        "ID": biom["ID"],
        "sbp_mean": sbp.mean(axis=1).values,
        "dbp_mean": dbp.mean(axis=1).values,
        "height_cm": hgt.values,
        "weight_kg": wgt.values,
        "bmi": bmi.values,
        "waist_cm": wst.values,
    })

    # labs (blood module, non-label)
    Lsrc = {
        "newcho": "newcho", "newhdl": "newhdl", "newldl": "newldl",
        "newtg": "newtg", "newua": "newua", "newcrea": "newcrea",
        "newcrp": "newcrp", "newbun": "newbun", "cystatinc": "cystatinc",
        "wbc": "qc1_vb002", "hgb": "qc1_vb004", "hematocrit": "qc1_vb005",
        "mcv": "qc1_vb006", "platelets": "qc1_vb009",
    }
    L = pd.DataFrame({"ID": blood["ID"]})
    for out, src in Lsrc.items():
        L[out] = clean_range(blood[src], *LAB_RULES[out]).values

    # ======================================================================
    # STEP 4  Assemble analysis sample
    # ======================================================================
    print("\n--- STEP 4: merge + save ---")
    feats = (F.merge(H, on="ID", how="left")
               .merge(P, on="ID", how="left")
               .merge(L, on="ID", how="left"))

    # merges (flow accounting) - report intersections
    def inter_n(a, b):
        return int(pd.Index(a).intersection(pd.Index(b)).size)

    flow.append({"step": "after_merge_health_biomarker_blood_feats",
                 "n": int(len(feats))})
    ids_demo = set(demo["ID"]); ids_health = set(health["ID"])
    ids_biom = set(biom["ID"]); ids_blood = set(blood["ID"])
    flow.append({"step": "intersection_4way_ids",
                 "n": len(ids_demo & ids_health & ids_biom & ids_blood)})

    # join label, keep analysis sample (y known)
    ds = feats.merge(comps[["ID", "y"]], on="ID", how="inner")
    # keep only rows where features came from blood (analysis base) and y known
    before = len(ds)
    ds = ds[ds["y"].notna()].copy()
    ds["y"] = ds["y"].astype(int)
    why_excl = before - len(ds)
    flow.append({"step": "after_label_complete_case_filter",
                 "n": int(len(ds)),
                 "excluded_unknown_or_unmatched": int(why_excl)})
    flow.append({"step": "final_analysis_N", "n": int(len(ds))})

    FEATURE_ORDER = [
        "age", "gender", "edu", "marital", "hukou", "birthplace_type",
        "htn", "dyslipidemia", "cancer", "lung", "liver", "heart", "stroke",
        "kidney", "digestive", "psych", "memory", "arthritis", "asthma",
        "smoke_status", "drink_status", "sleep_hours",
        "sbp_mean", "dbp_mean", "height_cm", "weight_kg", "bmi", "waist_cm",
        "newcho", "newhdl", "newldl", "newtg", "newua", "newcrea", "newcrp",
        "newbun", "cystatinc", "wbc", "hgb", "hematocrit", "mcv", "platelets",
    ]
    feature_cols = [c for c in FEATURE_ORDER if c in ds.columns]
    missing_expected = [c for c in FEATURE_ORDER if c not in ds.columns]
    assert not missing_expected, "missing expected features: %s" % missing_expected
    ds = ds[["ID", "y"] + feature_cols]

    n_final = len(ds)
    n_posf = int((ds["y"] == 1).sum())
    n_negf = int((ds["y"] == 0).sum())
    print("  final dataset shape = %s" % (ds.shape,))
    print("  class balance: pos=%d (%.1f%%)  neg=%d (%.1f%%)"
          % (n_posf, 100.0 * n_posf / n_final,
             n_negf, 100.0 * n_negf / n_final))

    # ---- leakage assertion -------------------------------------------------
    leakage_excluded = [
        "newhba1c", "newglu", "qc1_va003",
        "da007_3_", "da009_1_3_", "da009_2_3_", "da009_3_",
        "da014s1", "da014s2", "da014s3", "da014s4",
    ]
    banned_stems = ["da014"]
    feat_lower = [c.lower() for c in feature_cols]
    for b in leakage_excluded:
        assert b.lower() not in feat_lower, \
            "LEAKAGE: %s present in feature columns" % b
    for c in feature_cols:
        for stem in banned_stems:
            assert stem not in c.lower(), \
                "LEAKAGE: %s matches banned stem %s" % (c, stem)
    print("  leakage assertion PASSED (%d feature columns clean)"
          % len(feature_cols))

    with open(os.path.join(MODELS, "leakage_list.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"excluded_from_features": leakage_excluded,
                   "banned_substrings": banned_stems,
                   "note": ("These columns encode the reference outcome or "
                            "its components and must never appear as model "
                            "features.")},
                  fh, indent=2, ensure_ascii=False)

    # ---- save analysis dataset --------------------------------------------
    ds_path = os.path.join(PROC, "analysis_dataset.csv")
    ds.to_csv(ds_path, index=False, encoding="utf-8-sig")
    print("  wrote %s" % ds_path)

    # ---- variable dictionary ----------------------------------------------
    meta = build_var_meta(feature_cols)
    rows = []
    for c in feature_cols:
        miss = int(ds[c].isna().sum())
        rows.append({
            "var_name": c,
            "label_cn": meta[c]["label_cn"],
            "domain": meta[c]["domain"],
            "unit": meta[c]["unit"],
            "dtype": meta[c]["dtype"],
            "missing_n": miss,
            "missing_pct": round(100.0 * miss / n_final, 2),
        })
    vd = pd.DataFrame(rows)[["var_name", "label_cn", "domain", "unit",
                             "dtype", "missing_n", "missing_pct"]]
    vd_path = os.path.join(PROC, "variable_dictionary.csv")
    vd.to_csv(vd_path, index=False, encoding="utf-8-sig")
    print("  wrote %s (%d vars)" % (vd_path, len(vd)))

    # ---- sample flow -------------------------------------------------------
    # logical, ordered flow (raw -> merges -> label -> exclusions -> final)
    flow_ordered = [
        {"step": "start_demographic_raw", "n": int(len(demo))},
        {"step": "start_health_raw", "n": int(len(health))},
        {"step": "start_biomarker_raw", "n": int(len(biom))},
        {"step": "start_blood_raw", "n": int(len(blood))},
        {"step": "merge_demographic_health_biomarker_blood_features",
         "n": int(len(feats))},
        {"step": "intersection_4way_ids", "n": len(ids_demo & ids_health
                                                   & ids_biom & ids_blood)},
        {"step": "base_health_intersect_blood_on_ID", "n": int(len(comps))},
        {"step": "label_total_positive", "n": n_pos},
        {"step": "label_total_negative", "n": n_neg},
        {"step": "label_unknown_excluded", "n": n_unk},
        {"step": "after_label_exclusion_final", "n": n_final},
    ]
    sf_path = os.path.join(PROC, "sample_flow.json")
    with open(sf_path, "w", encoding="utf-8") as fh:
        json.dump({"steps": flow_ordered,
                   "final_N": n_final,
                   "final_positive": n_posf,
                   "final_negative": n_negf,
                   "label_component_counts": {
                       "self_report_da007_3": n_a,
                       "treatment_da014": n_b,
                       "hba1c_ge_6_5": n_c,
                       "fasting_glucose_ge_126": n_d},
                   "sanity_note": ("HbA1c>=6.5 expected ~561 and fasting "
                                   "glucose>=126 expected ~1.5k on the blood "
                                   "file")},
                  fh, indent=2, ensure_ascii=False)
    print("  wrote %s" % sf_path)

    print("\n  final shape = %s ; features = %d"
          % (ds.shape, len(feature_cols)))
    print("DONE.")


def build_var_meta(feature_cols):
    """Human-readable metadata for the variable dictionary."""
    M = {
        "age": ("年龄 (2011 - 出生年)", "demographic", "year", "continuous"),
        "gender": ("性别 (1=男,2=女)", "demographic", "code", "categorical"),
        "edu": ("最高受教育程度", "demographic", "code", "categorical"),
        "marital": ("婚姻状况", "demographic", "code", "categorical"),
        "hukou": ("户口类型", "demographic", "code", "categorical"),
        "birthplace_type": ("出生地类型", "demographic", "code", "categorical"),
        "htn": ("高血压 (1=是,0=否)", "health", "flag", "categorical"),
        "dyslipidemia": ("血脂异常", "health", "flag", "categorical"),
        "cancer": ("癌症/恶性肿瘤", "health", "flag", "categorical"),
        "lung": ("慢性肺部疾病", "health", "flag", "categorical"),
        "liver": ("肝脏疾病", "health", "flag", "categorical"),
        "heart": ("心脏疾病", "health", "flag", "categorical"),
        "stroke": ("中风", "health", "flag", "categorical"),
        "kidney": ("肾脏疾病", "health", "flag", "categorical"),
        "digestive": ("胃/消化系统疾病", "health", "flag", "categorical"),
        "psych": ("情绪/精神/神经问题", "health", "flag", "categorical"),
        "memory": ("记忆相关疾病", "health", "flag", "categorical"),
        "arthritis": ("关节炎/风湿病", "health", "flag", "categorical"),
        "asthma": ("哮喘", "health", "flag", "categorical"),
        "smoke_status": ("吸烟状态 (0=从不,1=曾吸,2=现在吸)", "health",
                         "code", "categorical"),
        "drink_status": ("饮酒状态 (0=从不,1=偶尔,2=经常)", "health",
                         "code", "categorical"),
        "sleep_hours": ("夜间平均睡眠小时数", "health", "hour", "continuous"),
        "sbp_mean": ("平均收缩压", "physical", "mmHg", "continuous"),
        "dbp_mean": ("平均舒张压", "physical", "mmHg", "continuous"),
        "height_cm": ("身高", "physical", "cm", "continuous"),
        "weight_kg": ("体重", "physical", "kg", "continuous"),
        "bmi": ("体质指数", "physical", "kg/m2", "continuous"),
        "waist_cm": ("腰围", "physical", "cm", "continuous"),
        "newcho": ("总胆固醇", "lab", "mg/dl", "continuous"),
        "newhdl": ("高密度脂蛋白胆固醇", "lab", "mg/dl", "continuous"),
        "newldl": ("低密度脂蛋白胆固醇", "lab", "mg/dl", "continuous"),
        "newtg": ("甘油三酯", "lab", "mg/dl", "continuous"),
        "newua": ("尿酸", "lab", "mg/dl", "continuous"),
        "newcrea": ("肌酐", "lab", "mg/dl", "continuous"),
        "newcrp": ("C反应蛋白", "lab", "mg/l", "continuous"),
        "newbun": ("血尿素氮", "lab", "mg/dl", "continuous"),
        "cystatinc": ("胱抑素C", "lab", "mg/l", "continuous"),
        "wbc": ("白细胞计数", "lab", "10^3/uL", "continuous"),
        "hgb": ("血红蛋白", "lab", "g/dl", "continuous"),
        "hematocrit": ("红细胞压积", "lab", "%", "continuous"),
        "mcv": ("平均红细胞体积", "lab", "fL", "continuous"),
        "platelets": ("血小板计数", "lab", "10^3/uL", "continuous"),
    }
    out = {}
    for c in feature_cols:
        if c in M:
            lbl, dom, unit, dt = M[c]
        else:
            lbl, dom, unit, dt = c, "lab", "", "continuous"
        out[c] = {"label_cn": lbl, "domain": dom, "unit": unit, "dtype": dt}
    return out


if __name__ == "__main__":
    main()
