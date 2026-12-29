# -*- coding: utf-8 -*-
"""STEP 1 - Focused variable audit for the CHARLS 2011 cross-sectional
diabetes-screening dataset.

Prints, for each candidate variable: exact name, variable label (from the
Stata dictionary), non-missing n, and value counts (or min/max).

Run:  python src\audit_variables.py
"""
import os
import sys
from collections import OrderedDict

import numpy as np
import pandas as pd

RAW = os.path.join("data", "raw")

FILES = OrderedDict([
    ("demographic", "demographic_2011.dta"),
    ("health", "health_2011.dta"),
    ("biomarker", "biomarker_2011.dta"),
    ("blood", "blood_2011.dta"),
])

CANDIDATES = OrderedDict([
    ("demographic", [
        "rgender", "ba002_1", "bd001", "be001", "bc001", "bb002",
    ]),
    ("health", (
        ["da007_%d_" % i for i in range(1, 15)]
        + ["da014s1", "da014s2", "da014s3", "da014s4"]
        + ["da009_1_3_", "da009_2_3_", "da009_3_"]
        + ["da059", "da060", "da061", "da062_1", "da063", "da064", "da065_1",
           "da067", "da068s1", "da068s2", "da068s3", "da069", "da070_1",
           "da071_1", "da072", "da073", "da074", "da075", "da076",
           "da049", "da050"]
    )),
    ("biomarker", [
        "qa003", "qa007", "qa011", "qa004", "qa008", "qa012",
        "qi002", "ql002", "qm002",
    ]),
    ("blood", [
        "qc1_va003", "newhba1c", "newglu", "newcho", "newhdl", "newldl",
        "newtg", "newua", "newcrea", "newcrp", "newbun", "cystatinc",
        "qc1_vb002", "qc1_vb004", "qc1_vb005", "qc1_vb006", "qc1_vb009",
    ]),
])

MAX_LEVELS = 40  # print every level for low-cardinality vars; else min/max


def label_of(stata, var):
    """Return the variable label from the Stata value-label/dictionary."""
    try:
        lab = stata.variable_labels().get(var, "")
    except Exception:
        lab = ""
    return lab or ""


def main():
    for domain, fname in FILES.items():
        path = os.path.join(RAW, fname)
        print("=" * 100)
        print("FILE: %s   (%s)" % (path, domain))
        print("=" * 100)
        if not os.path.exists(path):
            print("  !! MISSING FILE\n")
            continue
        df = pd.read_stata(path, convert_categoricals=False)
        with pd.io.stata.StataReader(path) as rdr:
            stata = pd.io.stata.StataReader(path)
        # variable labels via a fresh reader (context-managed read)
        labels = {}
        try:
            with pd.io.stata.StataReader(path) as r:
                labels = r.variable_labels()
        except Exception:
            pass
        print("  shape = %s" % (df.shape,))
        print("  n columns = %d ; ID dtype = %s ; ID unique = %d"
              % (df.shape[1], df["ID"].dtype, df["ID"].nunique()))
        print("-" * 100)
        print("%-12s %-46s %8s  %s" % ("var", "label", "nonmiss", "values"))
        print("-" * 100)
        for var in CANDIDATES[domain]:
            if var not in df.columns:
                print("%-12s %-46s %8s  %s"
                      % (var, "<<NOT IN FILE>>", "-", "-"))
                continue
            s = df[var]
            nm = int(s.notna().sum())
            lab = (labels.get(var, "") or "")[:46]
            if nm == 0:
                vals = "<all missing>"
            else:
                nu = s.dropna().nunique()
                if nu <= MAX_LEVELS:
                    vc = s.value_counts(dropna=True).sort_index()
                    items = ["%s:%d" % (fmt_level(k), int(v))
                             for k, v in vc.items()]
                    vals = " ".join(items)
                else:
                    mn, mx = s.min(), s.max()
                    vals = "min=%s max=%s n_unique=%d" % (fmt_level(mn),
                                                          fmt_level(mx), nu)
            print("%-12s %-46s %8d  %s" % (var, lab, nm, vals))
        print()

    print("=" * 100)
    print("da014s1..s4 ENCODING CHECK (the key trap)")
    print("=" * 100)
    h = pd.read_stata(os.path.join(RAW, "health_2011.dta"),
                      convert_categoricals=False)
    for v in ["da014s1", "da014s2", "da014s3", "da014s4"]:
        s = h[v]
        vc = s.value_counts(dropna=True).sort_index()
        present = sorted(vc.index.tolist())
        print("  %s: stored distinct=%s  ->  '==1' matches %d ; "
              "'notna' matches %d"
              % (v, present,
                 int((s == 1).sum()), int(s.notna().sum())))
    sel_notna = (h["da014s1"].notna() | h["da014s2"].notna()
                 | h["da014s3"].notna())
    print("\n  RULE 'non-missing == selected' for s1|s2|s3  ->  treatment "
          "positive n = %d" % int(sel_notna.sum()))
    print("  RULE '==1' for s1  only                  -> n = %d"
          % int((h["da014s1"] == 1).sum()))


def fmt_level(v):
    try:
        if isinstance(v, float) and float(v).is_integer():
            return str(int(v))
    except Exception:
        pass
    return str(v)


if __name__ == "__main__":
    main()
