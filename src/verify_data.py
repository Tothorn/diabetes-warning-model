import os
import pandas as pd

ROOT = "D:\\论文\\课程设计"
RAW = os.path.join(ROOT, "data", "raw")

FILES = [
    ("blood_2011.dta", "blood"),
    ("biomarker_2011.dta", "biomarker"),
    ("health_2011.dta", "health"),
    ("demographic_2011.dta", "demographic"),
]


def find_id_col(df):
    for c in df.columns:
        if c.upper() == "ID":
            return c
    for c in df.columns:
        if "ID" in c.upper():
            return c
    return None


def main():
    idsets = {}
    lines = []
    for fname, label in FILES:
        path = os.path.join(RAW, fname)
        df = pd.read_stata(path, convert_categoricals=False)
        idc = find_id_col(df)
        series = df[idc].astype(str).str.strip()
        lengths = sorted(set(int(x) for x in series.str.len().unique().tolist()))
        unique = bool(series.is_unique)
        idsets[label] = set(series.tolist())
        lines.append(
            "%s: shape=%dx%d | ID col='%s' | id_len=%s | unique=%s"
            % (fname, df.shape[0], df.shape[1], idc, lengths, unique)
        )

    four_way = set.intersection(*[idsets[k] for k in ("health", "blood", "biomarker", "demographic")])
    lines.append("INTERSECTION health&blood&biomarker&demographic=%d" % len(four_way))
    out = "\n".join(lines)
    print(out)
    with open(os.path.join(ROOT, "docs", "verify_tmp.txt"), "w", encoding="utf-8") as fh:
        fh.write(out)


if __name__ == "__main__":
    main()

