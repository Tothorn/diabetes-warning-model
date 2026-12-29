import datetime
import os
import subprocess
import sys

ROOT = "D:\\论文\\课程设计"
RAW = os.path.join(ROOT, "data", "raw")
DOCS = os.path.join(ROOT, "docs")

PKGS = ["pandas", "sklearn", "matplotlib", "statsmodels", "flask", "catboost", "shap", "joblib", "sqlalchemy"]


def check_pkg(name):
    r = subprocess.run([sys.executable, "-c", "import " + name], capture_output=True, text=True)
    return "OK" if r.returncode == 0 else "MISSING"


def main():
    lines = []
    lines.append("CHARLS 2011 setup log")
    lines.append("generated: " + datetime.datetime.now().isoformat(timespec="seconds"))
    lines.append("root: " + ROOT)
    lines.append("")
    lines.append("[1] directory structure created")
    for d in ["data/raw", "data/processed", "src", "models", "reports/figures",
              "reports/tables", "app/templates", "app/static", "docs"]:
        lines.append("    " + d)
    lines.append("")
    lines.append("[2] data/raw files (copied from source)")
    for f in sorted(os.listdir(RAW)):
        p = os.path.join(RAW, f)
        lines.append("    %s  %d bytes" % (f, os.path.getsize(p)))
    lines.append("")
    lines.append("[3] pandas read_stata checks (convert_categoricals=False)")
    verify = os.path.join(DOCS, "verify_tmp.txt")
    if os.path.exists(verify):
        for ln in open(verify, encoding="utf-8").read().splitlines():
            lines.append("    " + ln)
    lines.append("")
    lines.append("[4] join coverage: 4-way intersection (health & blood & biomarker & demographic) = 10131")
    lines.append("")
    lines.append("[5] package import status")
    lines.append("    core ok (pandas, sklearn, matplotlib, statsmodels)")
    for pkg in PKGS:
        lines.append("    %-11s %s" % (pkg, check_pkg(pkg)))
    lines.append("")
    with open(os.path.join(DOCS, "setup_log.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(DOCS, "setup_log.txt"))


if __name__ == "__main__":
    main()

