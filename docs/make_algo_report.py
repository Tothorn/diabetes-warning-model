# -*- coding: utf-8 -*-
"""Generate the 算法类 (algorithm-class) course-design project report.

Run:  .venv/Scripts/python.exe docs/make_algo_report.py

Outputs (only under reports/figures/, docs/ and the final docx):
  reports/figures/tech_route.png
  reports/figures/model_framework.png
  课程设计项目报告(算法类).docx

Helper functions are copied verbatim from docs/make_report.py so that the
styling is identical to the restyled main report.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Ellipse

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

FIG_DIR = os.path.join(ROOT, "reports", "figures")
DOCS_DIR = os.path.join(ROOT, "docs")
OUT_DOCX = os.path.join(ROOT, "课程设计项目报告(算法类).docx")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
matplotlib.rcParams["axes.unicode_minus"] = False

BODY_CN = "宋体"
HEAD_CN = "黑体"
EN_FONT = "Times New Roman"


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def read_csv_rows(path):
    import csv
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


sample_flow = load_json(os.path.join("data", "processed", "sample_flow.json"))
metrics = load_json(os.path.join("models", "metrics.json"))
features = load_json(os.path.join("models", "features.json"))
leakage = load_json(os.path.join("models", "leakage_list.json"))
var_rows = read_csv_rows(os.path.join("data", "processed", "variable_dictionary.csv"))
shap_rows = read_csv_rows(os.path.join("reports", "tables", "shap_importance.csv"))
metric_rows = read_csv_rows(os.path.join("reports", "tables", "model_metrics.csv"))

FINAL_N = sample_flow["final_N"]
FINAL_POS = sample_flow["final_positive"]
FINAL_NEG = sample_flow["final_negative"]
LBL = sample_flow["label_component_counts"]
FOURWAY = next(s["n"] for s in sample_flow["steps"] if s["step"] == "intersection_4way_ids")
BASE_HB = next(s["n"] for s in sample_flow["steps"]
               if s["step"] == "base_health_intersect_blood_on_ID")
UNK = next(s["n"] for s in sample_flow["steps"] if s["step"] == "label_unknown_excluded")
POS_PCT = 100.0 * FINAL_POS / FINAL_N

SET_SIZES = {k: len(features[k]) for k in ("A", "B", "C")}
CATEG = set(features["categorical"])
LEAK_EXCLUDED = leakage["excluded_from_features"]
LEAK_SUBSTR = leakage.get("banned_substrings", [])

DOMAIN_LABEL = {"demographic": "人口学", "health": "健康与行为",
                "physical": "体格测量", "lab": "实验室检查"}
domain_counts = {}
for r in var_rows:
    domain_counts[r["domain"]] = domain_counts.get(r["domain"], 0) + 1

ALL_METRICS = [(s, m, v) for s in ("A", "B", "C") for m, v in metrics[s].items()]
BEST = max(ALL_METRICS, key=lambda t: t[2]["roc_auc"])
BEST_C = max([t for t in ALL_METRICS if t[0] == "C"], key=lambda t: t[2]["roc_auc"])
TOP_SHAP = [r["feature"] for r in shap_rows[:5]]
VAR_CN = {r["var_name"]: r["label_cn"] for r in var_rows}

MODEL_ORDER = ["logistic", "randomforest", "histgb", "catboost"]
MODEL_CN = {"logistic": "逻辑回归", "randomforest": "随机森林",
            "histgb": "梯度提升树", "catboost": "CatBoost"}


def fmt(v, nd=4):
    try:
        return ("%." + str(nd) + "f") % float(v)
    except Exception:
        return str(v)


def pct(v, nd=1):
    try:
        return ("%." + str(nd) + "f") % (100.0 * float(v))
    except Exception:
        return str(v)


# =========================================================================== #
# FIGURE : technical route map (algorithm-class report)
# =========================================================================== #
def fig_tech_route(path):
    steps = [
        ("数据装配", "四模块按 ID 合并"),
        ("数据清洗", "缺失/异常处理"),
        ("标签构建", "四条件合成参考标签"),
        ("泄漏隔离", "排除标签构成变量"),
        ("A/B/C 特征集", "人口学→+体格→+化验"),
        ("训练 / 验证", "80/20 分层 + 5 折 CV"),
        ("评价 / 解释", "AUC·PR·Brier·DCA·SHAP"),
        ("应用系统", "Flask + SQLite 演示"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 9.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n = len(steps)
    top = 0.955
    gap = 0.113
    box_w = 0.62
    box_h = 0.082
    pal = ["#dbe9f6", "#e7f2e0", "#fdeede", "#f6dede",
           "#e3def6", "#d9f0f2", "#f6e6f0", "#eaeaea"]
    edge = ["#3b6ea5", "#5a8f3c", "#c8842a", "#a5423b",
            "#6b5bb5", "#2f8f96", "#b5568f", "#666666"]
    cx = 0.5
    for i, (title, sub) in enumerate(steps):
        y = top - i * gap
        box = FancyBboxPatch((cx - box_w / 2, y - box_h / 2), box_w, box_h,
                             boxstyle="round,pad=0.006,rounding_size=0.012",
                             linewidth=1.4, edgecolor=edge[i], facecolor=pal[i],
                             transform=ax.transAxes)
        ax.add_patch(box)
        ax.text(cx, y + 0.012, title, ha="center", va="center", fontsize=12,
                weight="bold", transform=ax.transAxes, color="#1a1a1a")
        ax.text(cx, y - 0.02, sub, ha="center", va="center", fontsize=8.6,
                transform=ax.transAxes, color="#555555")
        if i < n - 1:
            ax.annotate("", xy=(cx, top - (i + 1) * gap + box_h / 2),
                        xytext=(cx, y - box_h / 2),
                        xycoords=ax.transAxes, textcoords=ax.transAxes,
                        arrowprops=dict(arrowstyle="-|>", color="#888888", lw=1.4))
    ax.text(0.5, 1.0, "技术路线图", ha="center", va="bottom",
            fontsize=15, weight="bold", transform=ax.transAxes)
    ax.text(0.5, -0.005,
            "从 CHARLS 2011 原始模块出发，经装配、清洗、标签与泄漏隔离，"
            "构建 A/B/C 递进特征集并训练评估，最终落地为可交互预警系统。",
            ha="center", va="top", fontsize=8.2, color="#444444",
            transform=ax.transAxes, wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# =========================================================================== #
# FIGURE : model framework (data domains -> feature sets -> models -> eval)
# =========================================================================== #
def fig_model_framework(path):
    fig, ax = plt.subplots(figsize=(11.4, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def col_box(x, y, w, h, title, items, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.006,rounding_size=0.012",
                     linewidth=1.4, edgecolor=ec, facecolor=fc))
        ax.add_patch(Rectangle((x, y + h - 0.06), w, 0.06,
                     facecolor=ec, edgecolor=ec, lw=0))
        ax.text(x + w / 2, y + h - 0.03, title, ha="center", va="center",
                fontsize=10.5, weight="bold", color="white")
        for i, it in enumerate(items):
            ax.text(x + w / 2, y + h - 0.06 - 0.052 * (i + 0.8), it,
                    ha="center", va="center", fontsize=8.6, color="#222222")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                     mutation_scale=13, color="#888888", lw=1.3))

    # column 1: data domains
    col_box(0.02, 0.30, 0.20, 0.44, "数据域",
            ["人口学 (6)", "健康与行为 (16)", "体格测量 (6)", "实验室检查 (14)"],
            "#dbe9f6", "#3b6ea5")
    # column 2: feature sets
    col_box(0.30, 0.30, 0.20, 0.44, "特征集",
            ["A 基础 (%d)" % SET_SIZES["A"], "B 体格 (%d)" % SET_SIZES["B"],
             "C 全量 (%d)" % SET_SIZES["C"]],
            "#e7f2e0", "#5a8f3c")
    # column 3: models
    col_box(0.58, 0.30, 0.20, 0.44, "模型",
            ["逻辑回归", "随机森林", "梯度提升树", "CatBoost (主选)"],
            "#fdeede", "#c8842a")
    # column 4: evaluation
    col_box(0.86, 0.30, 0.13, 0.44, "评价/解释",
            ["ROC-AUC", "PR-AUC", "Brier", "校准", "DCA", "SHAP"],
            "#f6dede", "#a5423b", )

    arrow(0.22, 0.52, 0.30, 0.52)
    arrow(0.50, 0.52, 0.58, 0.52)
    arrow(0.78, 0.52, 0.86, 0.52)

    ax.text(0.5, 0.93,
            "模型框架：数据域 → 特征集 A/B/C → 四种模型 → 评价与解释",
            ha="center", va="center", fontsize=13.5, weight="bold")
    ax.text(0.5, 0.16,
            "标签来源（HbA1c / 血糖 / 自报 / 降糖治疗）在特征工程阶段被硬隔离，"
            "不进入任何特征集；A、B、C 形成由少到多的数据域递进。",
            ha="center", va="center", fontsize=8.8, color="#444444")
    ax.text(0.5, 0.075,
            "最优组合：C 特征集 + CatBoost，ROC-AUC 0.689、PR-AUC 0.317、Brier 0.125。",
            ha="center", va="center", fontsize=9.4, color="#a5423b")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# =========================================================================== #
# DOCX helpers  (copied verbatim from docs/make_report.py)
# =========================================================================== #
def set_run_font(run, cn=BODY_CN, en=EN_FONT, size=12, bold=False,
                 color=None, italic=False):
    run.font.name = en
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    rfonts.set(qn("w:eastAsia"), cn)


def set_first_line_chars(paragraph, chars=200):
    """Set w:ind firstLineChars so the first-line indent is exactly N chars."""
    ppr = paragraph._p.get_or_add_pPr()
    ind = ppr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        ppr.append(ind)
    ind.set(qn("w:firstLineChars"), str(chars))
    ind.set(qn("w:firstLine"), str(int(chars) * 24 // 10))


def style_doc(doc):
    normal = doc.styles["Normal"]
    normal.font.name = EN_FONT
    normal.font.size = Pt(12)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), EN_FONT)
    rfonts.set(qn("w:hAnsi"), EN_FONT)
    rfonts.set(qn("w:eastAsia"), BODY_CN)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.first_line_indent = Pt(24)

    specs = {
        "Heading 1": (16, True, (0, 0, 0), 12, 8),
        "Heading 2": (14, True, (0, 0, 0), 8, 6),
        "Heading 3": (12, True, (0, 0, 0), 6, 4),
    }
    for name, (size, bold, color, sb, sa) in specs.items():
        st = doc.styles[name]
        st.font.name = EN_FONT
        st.font.size = Pt(size)
        st.font.bold = bold
        st.font.color.rgb = RGBColor(*color)
        rpr = st.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        rfonts.set(qn("w:ascii"), EN_FONT)
        rfonts.set(qn("w:hAnsi"), EN_FONT)
        rfonts.set(qn("w:eastAsia"), HEAD_CN)
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        st.paragraph_format.line_spacing = 1.5
        st.paragraph_format.space_before = Pt(sb)
        st.paragraph_format.space_after = Pt(sa)


def add_para(doc, text, cn=BODY_CN, size=12, bold=False, align=None,
             indent=True, italic=False):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(3)
    if indent:
        set_first_line_chars(p, 200)
    else:
        p.paragraph_format.first_line_indent = Pt(0)
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    set_run_font(run, cn=cn, size=size, bold=bold)
    run.italic = italic
    return p


def add_heading(doc, text, level=1):
    size = {1: 16, 2: 14, 3: 12}.get(level, 12)
    sb = {1: 12, 2: 8, 3: 6}.get(level, 6)
    sa = {1: 8, 2: 6, 3: 4}.get(level, 4)
    p = doc.add_paragraph(style="Heading %d" % level)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(sb)
    p.paragraph_format.space_after = Pt(sa)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Pt(0)
    run = p.add_run(text)
    set_run_font(run, cn=HEAD_CN, size=size, bold=True)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(text)
    set_run_font(run, cn=BODY_CN, size=10.5, bold=False)
    return p


def add_table_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    set_run_font(run, cn=BODY_CN, size=10.5, bold=False)
    return p


def add_image(doc, filename, width_cm=14.5):
    path = os.path.join(FIG_DIR, filename)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    run = p.add_run()
    if os.path.exists(path):
        run.add_picture(path, width=Cm(width_cm))
    else:
        run.add_text("[missing figure: %s]" % filename)
    return p


def add_table(doc, header, rows, widths=None, font_size=10.5,
              header_size=10.5, align_center=True):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run(str(h))
        set_run_font(run, cn=HEAD_CN, size=header_size, bold=True)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "DCE6F1")
        hdr[i]._tc.get_or_add_tcPr().append(shd)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            if align_center:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run("" if val is None else str(val))
            set_run_font(run, cn=BODY_CN, size=font_size)
            p.paragraph_format.first_line_indent = Pt(0)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    return t


def add_bullet(doc, text, size=12, level=0):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.left_indent = Pt(24 + level * 18)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    set_run_font(run, cn=BODY_CN, size=size)
    return p


def add_toc_field(doc, levels="1-3"):
    """Insert a real Word TOC field so Word auto-populates page numbers."""
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)

    def _fld(kind, instr=None):
        el = OxmlElement("w:fldChar") if kind != "instr" else OxmlElement("w:instrText")
        if kind == "begin":
            el.set(qn("w:fldCharType"), "begin")
        elif kind == "separate":
            el.set(qn("w:fldCharType"), "separate")
        elif kind == "end":
            el.set(qn("w:fldCharType"), "end")
        else:
            el.set(qn("xml:space"), "preserve")
            el.text = instr
        return el

    r1 = p.add_run()
    r1._r.append(_fld("begin"))
    r1._r.append(_fld("instr", r' TOC \o "%s" \h \z \u ' % levels))
    r1._r.append(_fld("separate"))
    r2 = p.add_run("右键选择“更新域”以生成目录。")
    set_run_font(r2, cn=BODY_CN, size=12)
    r3 = p.add_run()
    r3._r.append(_fld("end"))
    return p


# =========================================================================== #
# BUILD DOCX
# =========================================================================== #
def build_docx():
    doc = Document()
    style_doc(doc)

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.17)
    sec.right_margin = Cm(3.17)

    # ---------------------------------------------------------------- cover
    def blank(n=1):
        for _ in range(n):
            doc.add_paragraph()

    blank(3)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("《综合课程设计》")
    set_run_font(r, cn=HEAD_CN, size=30, bold=True)

    blank(2)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("基于多源数据融合的糖尿病预警模型研究")
    set_run_font(r, cn=HEAD_CN, size=17, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("（算法类项目报告）")
    set_run_font(r, cn=HEAD_CN, size=15, bold=True)

    blank(3)
    fields = [
        ("专　　业", "计算机科学与技术"),
        ("班　　级", "计科231"),
        ("学　　号", "2330502113"),
        ("姓　　名", "黄江展"),
        ("指导教师", "周苏娟"),
        ("日　　期", "2025 年 12 月"),
    ]
    for label, value in fields:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 2.0
        r1 = p.add_run(label + "：")
        set_run_font(r1, cn=HEAD_CN, size=14, bold=True)
        r2 = p.add_run(value)
        set_run_font(r2, cn=BODY_CN, size=14)
        r2.underline = True

    doc.add_page_break()

    # ---------------------------------------------------------------- toc
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("目　　录")
    set_run_font(r, cn=HEAD_CN, size=18, bold=True)
    blank(1)

    add_toc_field(doc)
    p = doc.add_paragraph()
    r = p.add_run("（在 Word 中按 Ctrl+A 再按 F9 可更新目录页码）")
    set_run_font(r, cn=BODY_CN, size=9, italic=True)

    doc.add_page_break()

    # ================================================================ 一
    add_heading(doc, "一、项目描述与问题定义", 1)

    add_heading(doc, "1.1 选题背景与意义", 2)
    add_para(doc,
             "糖尿病是全球范围内最常见的慢性代谢性疾病之一，起病隐匿、早期症状"
             "不明显，大量患者在确诊时已出现并发症。在我国中老年人群中，糖尿病的"
             "知晓率、治疗率与控制率仍偏低，如何在社区或体检场景下以低成本、非侵入"
             "的方式识别高风险个体，具有明确的公共卫生价值。本项目以中国健康与养老"
             "追踪调查（CHARLS）2011 年全国基线数据为来源，融合人口学、健康状况、"
             "体格测量与实验室检查四类多源信息，构建面向中老年人群的糖尿病风险预警"
             "模型，并在此基础上开发一个可交互、可演示的 Web 应用系统。")
    add_para(doc,
             "与传统的“单数据源、一次性建模”做法相比，本项目的核心关切是：在严格"
             "控制信息泄漏的前提下，不同数据域对糖尿病判别究竟贡献了多少信息，以及"
             "这种贡献能否被量化、被解释、被复现。为此，项目把特征按数据域组织成"
             "由少到多的 A、B、C 三个递进特征集，并横向比较四种机器学习模型，从而"
             "回答“多源数据融合到底值不值得做、值多少”这一算法层面的问题。")

    add_heading(doc, "1.2 研究问题的形式化定义", 2)
    add_para(doc,
             "本项目研究的是一项带标签的二分类（二值判别）监督学习任务。设每位"
             "受访者由一个特征向量 x 表示，其所属类别由标签 y 表示：")
    add_para(doc, "x = (x₁, x₂, …, x_d)ᵀ ∈ ℝᵈ，  y ∈ {0, 1}", indent=False,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "其中 y=1 表示“按调查口径判定为糖尿病阳性”，y=0 表示阴性。模型要学习的"
             "是一个由特征到阳性概率的映射（目标函数）f，使得 f(x) 尽可能接近真实的"
             "阳性后验概率 P(y=1 | x)：")
    add_para(doc, "f : ℝᵈ → [0, 1]，  f(x) ≈ P(y=1 | x)", indent=False,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "需要强调的是，本任务是横断面“筛查”而非前瞻“发病预测”：输入是同一时点"
             "的非标签特征，输出是“当前是否可能患有糖尿病”的概率估计。三处关键约束"
             "定义了这一任务：其一，特征中不得包含任何直接构成标签的变量（如 HbA1c、"
             "血糖、自报、降糖治疗），否则会因信息泄漏而使指标虚高；其二，评价不仅看"
             "排序能力（AUC），还要看概率是否可信（校准）与临床净获益（DCA）；其三，"
             "阈值选择以筛查场景为出发点，优先保证对阳性个体的召回。")

    add_heading(doc, "1.3 数据来源与研究对象", 2)
    add_para(doc,
             "数据来自 CHARLS 2011 年基线的四个模块：人口学背景模块（demographic，"
             "原始 17705 条）、健康状况与功能模块（health，原始 17596 条）、生物标志"
             "物模块（biomarker，原始 13974 条）与血液检测模块（blood，原始 11847 条）。"
             "四个模块以受访者唯一标识 ID 关联，取四模块交集后得到 %d 例具有完整多源"
             "信息的个体；在构造参考标签并剔除标签未知个体后，最终分析样本为 %d 例，"
             "其中阳性 %d 例、阴性 %d 例，阳性率约 %s%%。" % (
                 FOURWAY, FINAL_N, FINAL_POS, FINAL_NEG, fmt(POS_PCT, 1)))
    add_para(doc,
             "参考标签（survey-defined diabetes status）由四项条件合成，只要满足任意"
             "一项即判为阳性：自报糖尿病、正在接受降糖治疗、HbA1c ≥ 6.5%%、空腹血糖"
             "≥ 126 mg/dL。四类标签成分的计数如下表所示。")
    add_table(doc,
              ["标签成分", "判定条件（CHARLS 2011）", "阳性计数"],
              [
                  ["自报糖尿病", "问卷自报“是否被医生诊断为糖尿病”", "%d" % LBL.get("self_report_da007_3", 680)],
                  ["降糖治疗", "正在服用降糖药物或接受相关治疗", "%d" % LBL.get("treatment_da014", 478)],
                  ["HbA1c 偏高", "糖化血红蛋白 HbA1c ≥ 6.5%", "%d" % LBL.get("hba1c_ge_6_5", 560)],
                  ["空腹血糖偏高", "空腹血糖 ≥ 126 mg/dL", "%d" % LBL.get("fasting_glucose_ge_126", 1334)],
              ],
              widths=[3.0, 8.5, 3.0], font_size=10)
    add_table_caption(doc, "表 1  标签成分计数表")
    add_para(doc,
             "四项条件并不互斥，多个条件可同时成立，因此各成分计数之和大于阳性总数；"
             "按先合成分条件、再取并集的方式，最终得到阳性 %d 例。四模块按 ID 交集共"
             "%d 例，随后剔除标签未知 %d 例，最终进入建模的样本为 %d 例。样本筛选"
             "流程见下图。" % (FINAL_POS, FOURWAY, UNK, FINAL_N))
    add_image(doc, "sample_flow.png", width_cm=13.5)
    add_caption(doc, "图 1  样本筛选流程（CHARLS 2011 横断面筛查队列）")

    # ================================================================ 二
    add_heading(doc, "二、总体规划与技术路线", 1)
    add_para(doc,
             "本项目采用“数据—算法—应用”贯通的总体规划，把整个研究拆解为一条可"
             "复现的技术流水线：数据装配 → 数据清洗 → 标签构建 → 泄漏隔离 → A/B/C "
             "特征集 → 训练/验证 → 评价/解释 → 应用系统。每一阶段都有明确的输入、"
             "产出与校验点，前一阶段的产物是后一阶段的输入，从而把“从原始数据到可"
             "交互系统”的全过程串成一条闭环。")
    add_image(doc, "tech_route.png", width_cm=8.6)
    add_caption(doc, "图 2  技术路线图")
    add_para(doc,
             "（1）数据装配：把 demographic、health、biomarker、blood 四个模块严格按"
             "受访者 ID 合并，避免按行错位。")
    add_para(doc,
             "（2）数据清洗：统一量纲与编码，处理缺失与异常，构造派生变量（如平均"
             "收缩压、BMI）。")
    add_para(doc,
             "（3）标签构建：依据自报、降糖治疗、HbA1c、空腹血糖四项条件合成参考标签，"
             "并区分“确定阴性”与“未知”。")
    add_para(doc,
             "（4）泄漏隔离：把标签构成变量（HbA1c、血糖、自报、降糖治疗等）从特征"
             "空间中硬性排除。")
    add_para(doc,
             "（5）A/B/C 特征集：把特征按数据域组织为 A（基础，%d 个）、B（基础+体格，"
             "%d 个）、C（全量，%d 个）三个递进集合。" % (
                 SET_SIZES["A"], SET_SIZES["B"], SET_SIZES["C"]))
    add_para(doc,
             "（6）训练/验证：采用 80/20 分层划分与 5 折交叉验证，预处理仅在训练集"
             "拟合。")
    add_para(doc,
             "（7）评价/解释：输出 ROC-AUC、PR-AUC、Brier、校准、DCA 等指标，并用 "
             "SHAP 解释模型的重要特征。")
    add_para(doc,
             "（8）应用系统：把最优模型封装为 Flask 应用，配合 SQLite 提供预测、看板、"
             "历史记录等演示功能。")

    # ================================================================ 三
    add_heading(doc, "三、算法形式化描述", 1)

    add_heading(doc, "3.1 问题形式化", 2)
    add_para(doc,
             "给定含 n 个样本的训练集 D = {(xᵢ, yᵢ)}，i = 1, 2, …, n，其中特征向量 "
             "xᵢ ∈ ℝᵈ，标签 yᵢ ∈ {0, 1}。目标是学习一个参数化函数 f_θ，使预测概率 "
             "f_θ(xᵢ) 与真实标签 yᵢ 的一致性尽可能高。学习过程可统一表述为一个带正则"
             "的期望风险最小化问题：")
    add_para(doc,
             "θ* = argmin_θ  (1/n) Σᵢ L(yᵢ, f_θ(xᵢ)) + λ·Ω(θ)",
             indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "其中 L(·, ·) 是损失函数，Ω(θ) 是正则项，λ 控制正则强度。不同模型对应"
             "不同的 f_θ、L 与 Ω，下文逐一给出。")

    add_heading(doc, "3.2 预处理与特征构建的形式化", 2)
    add_para(doc,
             "为统一不同量纲的特征并处理缺失，项目采用“插补—标准化—编码”三步预处理，"
             "且所有预处理器仅在训练集上拟合（fit），再应用到验证/测试集（transform），"
             "以避免把验证集信息泄露进训练。")
    add_para(doc,
             "缺失插补：对数值型特征 xⱼ，用训练集的中位数 mⱼ 填充缺失值，"
             "x̂ⱼ = xⱼ（若 xⱼ 缺失则为 mⱼ）。")
    add_para(doc,
             "标准化：对插补后的数值特征做 Z-score 标准化，"
             "zⱼ = (x̂ⱼ − μⱼ) / σⱼ，其中 μⱼ、σⱼ 为训练集上的均值与标准差。")
    add_para(doc,
             "类别编码：对类别型特征做 one-hot 编码，将第 k 个取值映射为一个 0/1 指示"
             "向量；本项目的类别型特征共 %d 个。树模型（随机森林、GBDT、CatBoost）"
             "对量纲不敏感，可直接使用原始或编码特征，但逻辑回归需要标准化。" % len(CATEG))

    add_heading(doc, "3.3 逻辑回归", 2)
    add_para(doc,
             "逻辑回归假设对数几率（log-odds）与特征线性相关，并通过 sigmoid 函数把"
             "线性组合映射为概率：")
    add_para(doc, "f(x) = 1 / (1 + e^{−wᵀx})", indent=False,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "参数 w 通过最大化对数似然（等价于最小化对数损失）求解，并加入 L2 正则"
             "抑制过拟合。设正类样本集合为 P，则带 L2 惩罚的目标函数为：")
    add_para(doc,
             "J(w) = − Σᵢ [ yᵢ·ln f(xᵢ) + (1−yᵢ)·ln(1−f(xᵢ)) ] + (λ/2)·‖w‖²",
             indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "为应对类别不平衡（阳性率约 %s%%），训练时对正类样本赋予更大的权重"
             "（class_weight），使模型在稀疏正类上有更好的召回。" % fmt(POS_PCT, 1))

    add_heading(doc, "3.4 随机森林", 2)
    add_para(doc,
             "随机森林由多棵决策树组成，采用自助采样（bootstrap）与随机特征子集两种"
             "随机化增强泛化能力。对第 t 棵树，从训练集中有放回抽取 n 个样本构成自助"
             "样本集，并在每个节点从随机抽取的特征子集中选择最优划分。节点划分采用"
             "基尼不纯度（Gini impurity）：")
    add_para(doc,
             "Gini(node) = 1 − Σ_k p_k²， 其中 p_k 为节点内第 k 类样本所占比例",
             indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "最终预测由所有树投票（分类）或均值（概率）给出："
             "f(x) = (1/T)·Σ_t h_t(x)，h_t 为第 t 棵树对 x 的预测概率。")

    add_heading(doc, "3.5 梯度提升树与 CatBoost", 2)
    add_para(doc,
             "梯度提升树（GBDT）以加法模型的形式逐棵叠加弱学习器：")
    add_para(doc,
             "F_m(x) = F_{m−1}(x) + ν·h_m(x)", indent=False,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "其中 ν 为学习率，h_m 为第 m 棵树。每棵新树拟合当前模型损失函数的负梯度"
             "（对对数损失即拟合残差），使整体损失沿梯度方向下降。项目用 "
             "scikit-learn 的 HistGradientBoosting（以直方图分箱加速的 GBDT）作为该"
             "族的对照实现。")
    add_para(doc,
             "CatBoost 是本项目的主候选模型。它在 GBDT 框架上做了两项关键改进：其一"
             "是有序提升（ordered boosting），通过为每个样本构造只使用“它之前样本”的"
             "模型来估计梯度，缓解梯度估计的有偏问题；其二是有序目标统计（ordered "
             "target statistics），对类别型特征用基于历史样本的目标统计量来编码，替代"
             "简单 one-hot，从而在不引入“标签泄漏”的前提下充分利用高基数类别。综合"
             "这两点，CatBoost 在类别不平衡、含大量类别特征的表格数据上通常表现稳定，"
             "因此被选为最终候选模型。")
    add_para(doc, "线性组合：F_m(x) = F_{m−1}(x) + ν·h_m(x)（与 GBDT 同构）",
             indent=False)
    add_para(doc, "有序目标统计示例：ŷ_k = (Σ_{(j)<i, x_j∈k} y_j + a·p) / ("
             "count(k) + a)，a 为先验 p 的平滑强度", indent=False)

    add_heading(doc, "3.6 概率校准", 2)
    add_para(doc,
             "许多模型输出的概率并不是严格校准的，即 f(x) 与真实频率可能存在系统性"
             "偏差。校准可用如下 logit 校准式描述：")
    add_para(doc,
             "logit(P(y=1|x)) = a + b·logit(f(x))", indent=False,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "其中校准截距 a 反映整体偏高/偏低（a<0 表示模型高估风险，a>0 表示低估），"
             "校准斜率 b 反映概率的离散程度（b<1 表示过于自信，b>1 表示过于保守）。"
             "理想情况下 a=0、b=1。常用校准方法有 Platt 缩放（在概率上做逻辑回归）"
             "与保序回归（isotonic，非参数单调拟合）。项目在结果分析中报告校准截距"
             "与斜率，并结合校准曲线判断概率可用性。")

    add_heading(doc, "3.7 阈值选择规则的形式化", 2)
    add_para(doc,
             "模型输出的是概率，落地为“阳性/阴性”还需要一个决策阈值 τ。考虑到筛查"
             "场景更在乎不漏掉阳性个体，项目采用“灵敏度优先”的阈值规则：在训练集的"
             "袋外（OOF）预测上，选择满足灵敏度不低于 0.80 的前提下使特异度最大的"
             "阈值：")
    add_para(doc,
             "τ* = argmax_τ  Specificity(τ)   s.t.   Sensitivity(τ) ≥ 0.80",
             indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "当多个阈值同时满足条件时，取较高的阈值（tie: higher threshold）。该规则"
             "把“保证较高召回”作为硬约束，再在其内部尽量降低误报。")

    add_heading(doc, "3.8 评价指标的形式化", 2)
    add_para(doc,
             "设测试集混淆矩阵中的四个量为 TP、FP、TN、FN（真阳、假阳、真阴、假阴），"
             "n = TP+FP+TN+FN。各指标定义如下：")
    add_para(doc, "灵敏度（召回率）Sensitivity = TP / (TP + FN)", indent=False)
    add_para(doc, "特异度 Specificity = TN / (TN + FP)", indent=False)
    add_para(doc, "阳性预测值 PPV = TP / (TP + FP)", indent=False)
    add_para(doc, "阴性预测值 NPV = TN / (TN + FN)", indent=False)
    add_para(doc, "F1 = 2·PPV·Sensitivity / (PPV + Sensitivity)", indent=False)
    add_para(doc,
             "ROC-AUC 等于在所有阈值下“随机取一个阳性样本的得分高于随机取一个阴性"
             "样本得分”的概率：")
    add_para(doc,
             "ROC-AUC = P( score(x⁺) > score(x⁻) )", indent=False,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "PR-AUC 即平均精度（average precision），是对精度—召回曲线下面积的积分"
             "近似，在类别不平衡时比 ROC-AUC 更敏感：")
    add_para(doc,
             "PR-AUC = Σ_k (R_k − R_{k−1})·P_k， 其中 P_k、R_k 为第 k 个阈值下的精度与召回",
             indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "Brier 分数衡量概率预测的平方误差，越小越好：")
    add_para(doc, "Brier = (1/n)·Σᵢ (f(xᵢ) − yᵢ)²", indent=False,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "决策曲线分析（DCA）用净获益（Net Benefit）评估在一定阈值概率 p_t 下模型"
             "相对“全不干预”的价值：")
    add_para(doc,
             "NB = TP/n − (FP/n)·( p_t / (1 − p_t) )", indent=False,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc,
             "其中 p_t 是决策者愿意为进一步检查而接受的阈值概率，第二项刻画了假阳性的"
             "代价。NB 越大，说明在该阈值下模型带来的净收益越高。")

    # ================================================================ 四
    add_heading(doc, "四、算法改进情况", 1)
    add_para(doc,
             "为便于说明改进的价值，先定义一个朴素基线（naive baseline）：把所有可用"
             "变量一次性放进单一模型，不做数据域区分、不做泄漏隔离、不做不平衡处理、"
             "不做概率校准，直接以默认阈值输出硬分类。以下五项改进均以该基线为对照。")

    add_heading(doc, "4.1 多域递进融合（A→B→C）替代全变量一次性建模", 2)
    add_para(doc,
             "本项目不把所有变量一次性投入，而是按数据域组织成 A（基础：人口学与健康"
             "行为）、B（基础+体格测量）、C（基础+体格+实验室检查）三个递进特征集，"
             "并分别训练。这样做有两个好处：其一，可以通过 A→B→C 的增量，量化每类"
             "数据域对判别的边际贡献，回答“加体格、加化验到底有多大用”；其二，当某"
             "类数据在实际场景中不可得（例如无实验室条件）时，可以退而选用更小的"
             "特征集，兼顾可用性与精度。")

    add_heading(doc, "4.2 泄漏控制的特征工程（标签构成变量硬隔离）", 2)
    add_para(doc,
             "本任务的标签本身由 HbA1c、空腹血糖、自报与降糖治疗四项构成，因此这些"
             "变量哪怕携带再强的信号，也绝不能作为特征。项目维护了一份硬性的排除清单"
             "（leakage_list.json），在特征构建阶段直接把它们从特征空间中剔除，并设置"
             "断言以防误用。被排除的变量共 %d 个，包括：" % len(LEAK_EXCLUDED))
    add_para(doc, "、".join(LEAK_EXCLUDED), indent=False)
    add_para(doc,
             "此外还禁止任何包含子串 %s 的列进入特征。这一“先隔离、后建模”的做法是"
             "本项目区别于朴素基线的关键，避免了因信息泄漏导致的指标虚高。" % (
                 "、".join(LEAK_SUBSTR)))

    add_heading(doc, "4.3 类别不平衡加权", 2)
    add_para(doc,
             "最终样本中阳性 %d 例、阴性 %d 例，阳性率约 %s%%，属于明显的类别不平衡。"
             "若不加处理，模型会偏向多数类（阴性），导致对阳性个体的召回偏低。项目"
             "在训练中对正类样本施加更大权重（class weight），并把“灵敏度优先”的"
             "评估导向贯穿始终，使模型在正类稀疏的情况下仍保持较高召回。"
             % (FINAL_POS, FINAL_NEG, fmt(POS_PCT, 1)))

    add_heading(doc, "4.4 概率校准", 2)
    add_para(doc,
             "朴素基线通常直接使用模型原始概率并按 0.5 判定，既不检查概率的绝对可信度，"
             "也不做校准。本系统在展示概率与划分风险等级之前，先通过校准截距、斜率与"
             "校准曲线评估概率质量，并采用 Platt/保序回归等校准思路修正系统性偏差。"
             "这对把概率直接呈现给用户的筛查工具有实际意义：一个排序尚可但严重高估"
             "风险的模型会误导使用者。")

    add_heading(doc, "4.5 灵敏度优先的阈值策略", 2)
    add_para(doc,
             "朴素基线以 0.5 作为固定阈值，忽略了筛查场景的实际偏好。本项目在训练集"
             "的 OOF 预测上，以“灵敏度 ≥ 0.80”为硬约束、以“最大化特异度”为目标搜索"
             "阈值（见 3.7 节）。这样得到的阈值通常低于 0.5，能够在保证较高召回的同时"
             "尽量压低误报，更契合“宁可多筛、不可漏筛”的应用诉求。")

    # ================================================================ 五
    add_heading(doc, "五、总体设计", 1)
    add_para(doc,
             "系统采用三层架构，自下而上依次为数据层、算法层与应用层，层与层之间通过"
             "清晰的接口解耦。")
    add_para(doc,
             "数据层：负责原始模块数据的装配、清洗、标签构建与特征集生成，产出统一的"
             "建模数据集、变量字典与样本筛选记录（build_dataset.py）。")
    add_para(doc,
             "算法层：负责 A/B/C 特征集与四种模型的训练、交叉验证、阈值选择、指标计算"
             "与模型持久化，产出 metrics、features、calibration 等工件（train.py）。")
    add_para(doc,
             "应用层：负责把最优模型封装为可交互的 Web 服务，提供录入、预测、解释、"
             "看板与历史记录等演示功能（Flask + SQLite）。")
    add_para(doc,
             "模块划分：数据处理模块、特征工程模块、模型训练模块、评估与解释模块、"
             "应用服务模块。技术栈上，算法层以 Python 为主，使用 scikit-learn 实现"
             "逻辑回归、随机森林与梯度提升树，使用 CatBoost 实现主候选模型，使用 "
             "SHAP 做可解释性分析；应用层使用 Flask 提供页面与 JSON 接口，使用 SQLite "
             "存储预测记录、模型版本、变量字典与用户信息。")
    add_image(doc, "model_framework.png", width_cm=15.5)
    add_caption(doc, "图 3  模型框架图（数据域 → 特征集 A/B/C → 模型 → 评价/解释）")

    # ================================================================ 六
    add_heading(doc, "六、详细设计", 1)

    add_heading(doc, "6.1 数据处理流程（src\\build_dataset.py）", 2)
    add_para(doc,
             "build_dataset.py 从四个原始模块出发：先按受访者 ID 做多模块合并，得到"
             "跨模块的宽表；再统一量纲与编码、处理缺失与异常，生成派生变量（如平均"
             "收缩压 sbp_mean、平均舒张压 dbp_mean、体质指数 bmi）；随后依据四项条件"
             "合成参考标签，并区分确定阴性（y=0）与未知（剔除）；最后输出建模数据集、"
             "变量字典（variable_dictionary.csv）与样本筛选记录（sample_flow.json）。"
             "四模块交集为 %d 例，剔除标签未知 %d 例后，最终得到 %d 例分析样本。"
             % (FOURWAY, UNK, FINAL_N))

    add_heading(doc, "6.2 特征工程与变量字典", 2)
    add_para(doc,
             "特征被组织为四个数据域：人口学 %d 个、健康与行为 %d 个、体格测量 %d 个、"
             "实验室检查 %d 个，合计 %d 个变量。在此基础上构造 A/B/C 三个递进特征集。"
             % (domain_counts.get("demographic", 6), domain_counts.get("health", 16),
                domain_counts.get("physical", 6), domain_counts.get("lab", 14),
                len(var_rows)))
    add_table(doc,
              ["特征集", "构成", "变量数"],
              [
                  ["A（基础）", "人口学 + 健康与行为", "%d" % SET_SIZES["A"]],
                  ["B（基础+体格）", "A + 体格测量（血压/身高/体重/BMI/腰围）", "%d" % SET_SIZES["B"]],
                  ["C（全量）", "B + 实验室检查（血脂/炎症/肾功能/血常规等）", "%d" % SET_SIZES["C"]],
              ],
              widths=[3.2, 8.0, 2.4], font_size=10)
    add_table_caption(doc, "表 2  特征集构成表")
    add_table(doc,
              ["数据域", "变量数", "示例变量"],
              [
                  ["人口学", "%d" % domain_counts.get("demographic", 6),
                   "age、gender、edu、marital、hukou、birthplace_type"],
                  ["健康与行为", "%d" % domain_counts.get("health", 16),
                   "htn、dyslipidemia、heart、stroke、smoke_status、sleep_hours"],
                  ["体格测量", "%d" % domain_counts.get("physical", 6),
                   "sbp_mean、dbp_mean、height_cm、weight_kg、bmi、waist_cm"],
                  ["实验室检查", "%d" % domain_counts.get("lab", 14),
                   "newcho、newhdl、newldl、newtg、newcrp、newcrea、hgb、platelets"],
              ],
              widths=[3.0, 2.0, 8.5], font_size=10)
    add_table_caption(doc, "表 3  变量字典摘要（按数据域）")
    add_para(doc,
             "变量字典完整记录了每个变量的中文名称、所属域、单位、数据类型与缺失"
             "情况（variable_dictionary.csv，共 %d 行）。类别型特征共 %d 个，在逻辑"
             "回归中做 one-hot 编码，在树模型与 CatBoost 中由模型自身处理。"
             % (len(var_rows), len(CATEG)))

    add_heading(doc, "6.3 模型训练与验证流程（src\\train.py）", 2)
    add_para(doc,
             "train.py 对 A/B/C 三个特征集与四种模型（逻辑回归、随机森林、梯度提升树、"
             "CatBoost）共 %d 个组合逐一训练。数据按 80/20 分层划分训练集与测试集"
             "（训练集 %d 例、测试集 %d 例，其中阳性分别为 %d、%d），并做 5 折交叉"
             "验证。预处理（插补、标准化、编码）仅在训练集上拟合，再套用到测试集，"
             "以杜绝信息泄漏。" % (12, 8969, 2243, 1426, 357))
    add_para(doc,
             "训练完成后，脚本在训练集的 OOF 预测上按“灵敏度≥0.80 且特异度最大”的"
             "规则确定阈值，再在测试集上计算 ROC-AUC、PR-AUC、Brier、灵敏度、特异度、"
             "PPV、NPV、F1、混淆矩阵与校准截距/斜率，全部写入 models\\metrics.json，"
             "并同步导出 reports\\tables\\model_metrics.csv 与 model_metrics.md。")

    add_heading(doc, "6.4 解释与可视化", 2)
    add_para(doc,
             "项目使用 SHAP 对最优模型做可解释性分析，输出各特征对预测的平均绝对"
             "贡献（mean|SHAP|），并绘制 SHAP 汇总图。同时生成样本筛选流程、ROC 曲线、"
             "PR 曲线、校准曲线、DCA 曲线、模型对比图与最优模型混淆矩阵等图表，统一"
             "存放于 reports\\figures\\，供报告与看板复用。")

    add_heading(doc, "6.5 应用系统设计（Flask 页面/接口、SQLite 表）", 2)
    add_para(doc,
             "应用层把最优模型封装为 Flask 服务。页面包括首页 /、风险预警 /predict、"
             "数据看板 /dashboard、历史记录 /history、关于 /about、登录 /login 与"
             "后台 /admin；接口包括 POST /api/predict 以及 GET /api/model-info、"
             "/api/statistics、/api/history、/api/variables。")
    add_para(doc,
             "数据持久化使用 SQLite，主要数据表如下：prediction_record 记录每次预测的"
             "输入、概率、风险分层与 Top 贡献因素；model_version 记录各模型的 AUC/PR/"
             "Brier/阈值与训练时间（由 metrics.json 播种，共 12 条）；variable_dict "
             "保存变量字典（共 42 条）；user 保存本地演示账号。风险分层采用 low<0.05、"
             "mid 0.05–0.15、high≥0.15 的默认阈值。运行方式为"
             " .venv\\Scripts\\python.exe app\\app.py，访问 http://127.0.0.1:5000。")
    add_image(doc, "er_diagram.png", width_cm=15.5)
    add_caption(doc, "图 4  数据库实体关系图（SQLite）")

    # ================================================================ 七
    add_heading(doc, "七、实验对比", 1)

    add_heading(doc, "7.1 实验环境与参数", 2)
    add_table(doc,
              ["项目", "配置/取值"],
              [
                  ["操作系统", "Windows（PowerShell）"],
                  ["编程语言", "Python 3（venv 虚拟环境）"],
                  ["核心库", "scikit-learn、CatBoost、SHAP、pandas、matplotlib"],
                  ["文档/服务", "python-docx、Flask、SQLite"],
                  ["随机种子", "固定（保证可复现）"],
                  ["数据划分", "80/20 分层划分 + 5 折交叉验证"],
                  ["类别处理", "正类加权（class weight）"],
                  ["阈值规则", "OOF-train：灵敏度≥0.80 下特异度最大（tie: 取高阈值）"],
              ],
              widths=[4.0, 10.0], font_size=10)
    add_table_caption(doc, "表 4  实验环境与参数")

    add_heading(doc, "7.2 数据集与划分", 2)
    add_para(doc,
             "建模数据为 CHARLS 2011 横断面样本，共 %d 例（阳性 %d、阴性 %d）。"
             "数据按 80/20 分层划分为训练集 8969 例（阳性 1426）与测试集 2243 例"
             "（阳性 357），并在此基础上做 5 折交叉验证。所有预处理仅在训练集上拟合，"
             "避免泄漏。" % (FINAL_N, FINAL_POS, FINAL_NEG))

    add_heading(doc, "7.3 评价指标", 2)
    add_para(doc,
             "综合评价同时关注三方面：区分度（ROC-AUC、PR-AUC）、概率质量（Brier、"
             "校准截距/斜率）与决策价值（灵敏度、特异度、PPV、NPV、F1、DCA 净获益）。"
             "在多源融合的语境下，PR-AUC 与校准指标尤其重要，因为阳性率低、且概率会"
             "被直接展示给用户。")

    add_heading(doc, "7.4 三种特征集×四种模型的对比结果", 2)
    add_para(doc,
             "下表给出 A/B/C 三个特征集与四种模型共 12 个组合在测试集上的完整指标。"
             "表中指标均在测试集（2243 例）上计算，阈值由 OOF-train 规则确定。")
    hdr = ["特征集", "模型", "ROC-AUC", "PR-AUC", "Brier",
           "灵敏度", "特异度", "PPV", "NPV", "F1"]
    rows = []
    for s in ("A", "B", "C"):
        for m in MODEL_ORDER:
            v = metrics[s][m]
            rows.append([
                s, MODEL_CN[m],
                fmt(v["roc_auc"]), fmt(v["pr_auc"]), fmt(v["brier"]),
                fmt(v["sensitivity"]), fmt(v["specificity"]),
                fmt(v["ppv"]), fmt(v["npv"]), fmt(v["f1"]),
            ])
    add_table(doc, hdr, rows,
              widths=[1.3, 2.1, 1.5, 1.4, 1.3, 1.4, 1.4, 1.2, 1.2, 1.2],
              font_size=8.5, header_size=8.5)
    add_table_caption(doc, "表 5  三种特征集×四种模型的完整指标对比（测试集，n=2243）")
    add_para(doc,
             "在全部 12 个组合中，C 特征集 + CatBoost 表现最好：ROC-AUC %s、PR-AUC %s、"
             "Brier %s，灵敏度 %s、特异度 %s、F1 %s。总体来看，同一模型在 C 上普遍优于"
             "B、B 优于 A，说明多源数据的引入确实带来了区分度提升。"
             % (fmt(BEST[2]["roc_auc"]), fmt(BEST[2]["pr_auc"]), fmt(BEST[2]["brier"]),
                fmt(BEST[2]["sensitivity"]), fmt(BEST[2]["specificity"]), fmt(BEST[2]["f1"])))
    add_image(doc, "model_comparison.png", width_cm=14.5)
    add_caption(doc, "图 5  三个特征集×四种模型的指标对比")

    add_heading(doc, "7.5 消融实验（数据域消融：A→B→C 的增量）", 2)
    add_para(doc,
             "把 A、B、C 视为逐步加入“体格测量”“实验室检查”两个数据域的消融过程，"
             "可以量化每个数据域的边际贡献。下表以各模型在 A 上的表现为基准，给出 B、C "
             "相对 A 的 ROC-AUC 增量。")
    ab_rows = []
    for m in MODEL_ORDER:
        a = metrics["A"][m]["roc_auc"]
        b = metrics["B"][m]["roc_auc"]
        c = metrics["C"][m]["roc_auc"]
        ab_rows.append([
            MODEL_CN[m], fmt(a), fmt(b), fmt(c),
            "%+.4f" % (b - a), "%+.4f" % (c - a), "%+.4f" % (c - b),
        ])
    add_table(doc,
              ["模型", "A(ROC-AUC)", "B(ROC-AUC)", "C(ROC-AUC)",
               "B−A", "C−A", "C−B"],
              ab_rows,
              widths=[2.4, 2.1, 2.1, 2.1, 1.7, 1.7, 1.7], font_size=9)
    add_table_caption(doc, "表 6  数据域消融增量表（ROC-AUC）")
    add_para(doc,
             "从增量看，从 A 到 C 的 ROC-AUC 提升对四种模型分别为 %+.4f（逻辑回归）、"
             "%+.4f（随机森林）、%+.4f（梯度提升树）、%+.4f（CatBoost），说明“加入体格"
             "测量与实验室检查”整体带来了稳定的区分度增益；其中逻辑回归的增益最大，"
             "反映线性模型对新增数值特征的敏感性。"
             % (metrics["C"]["logistic"]["roc_auc"] - metrics["A"]["logistic"]["roc_auc"],
                metrics["C"]["randomforest"]["roc_auc"] - metrics["A"]["randomforest"]["roc_auc"],
                metrics["C"]["histgb"]["roc_auc"] - metrics["A"]["histgb"]["roc_auc"],
                metrics["C"]["catboost"]["roc_auc"] - metrics["A"]["catboost"]["roc_auc"]))

    # ================================================================ 八
    add_heading(doc, "八、实验分析", 1)

    add_heading(doc, "8.1 区分度分析（ROC/PR 曲线）", 2)
    add_para(doc,
             "ROC 曲线刻画了不同阈值下灵敏度与特异度的权衡，PR 曲线则聚焦于精度与"
             "召回，二者结合可较全面地反映模型的判别能力。")
    add_image(doc, "roc_curves.png", width_cm=13.0)
    add_caption(doc, "图 6  ROC 曲线（A/B/C × 四模型）")
    add_image(doc, "pr_curves.png", width_cm=13.0)
    add_caption(doc, "图 7  PR 曲线（A/B/C × 四模型）")
    add_para(doc,
             "曲线上可见，特征集越完整，曲线越靠上：C 特征集的曲线整体优于 B、B 优于 "
             "A。最优组合 C+CatBoost 的 ROC-AUC 为 %s、PR-AUC 为 %s。需要指出的是，"
             "由于阳性率较低，PR-AUC 的绝对值（约 0.3）明显低于 ROC-AUC，这也说明"
             "在不平衡场景下不能只看 ROC-AUC。" % (fmt(BEST[2]["roc_auc"]), fmt(BEST[2]["pr_auc"])))

    add_heading(doc, "8.2 概率校准分析（校准曲线、截距/斜率）", 2)
    add_para(doc,
             "校准曲线将预测概率分箱后与观测正例频率对照，理想情况下应贴近对角线。"
             "下表给出最优组合及若干代表组合的校准截距与斜率。")
    add_table(doc,
              ["特征集", "模型", "校准截距 a", "校准斜率 b"],
              [
                  ["C", "CatBoost", fmt(metrics["C"]["catboost"]["calibration_intercept"]),
                   fmt(metrics["C"]["catboost"]["calibration_slope"])],
                  ["C", "随机森林", fmt(metrics["C"]["randomforest"]["calibration_intercept"]),
                   fmt(metrics["C"]["randomforest"]["calibration_slope"])],
                  ["C", "逻辑回归", fmt(metrics["C"]["logistic"]["calibration_intercept"]),
                   fmt(metrics["C"]["logistic"]["calibration_slope"])],
                  ["A", "逻辑回归", fmt(metrics["A"]["logistic"]["calibration_intercept"]),
                   fmt(metrics["A"]["logistic"]["calibration_slope"])],
              ],
              widths=[2.4, 3.0, 3.2, 3.2], font_size=10)
    add_table_caption(doc, "表 7  部分组合的校准截距/斜率")
    add_image(doc, "calibration_curves.png", width_cm=13.0)
    add_caption(doc, "图 8  概率校准曲线")
    add_para(doc,
             "多数组合的校准截距为负（a<0），说明模型倾向于高估风险；斜率普遍小于 1，"
             "说明概率偏“自信”“分散过度”。其中 C+CatBoost 的截距为 %s、斜率为 %s，"
             "在本批组合中相对更接近理想值（a=0、b=1），这也是它综合表现最好的原因"
             "之一。" % (fmt(metrics["C"]["catboost"]["calibration_intercept"]),
                        fmt(metrics["C"]["catboost"]["calibration_slope"])))

    add_heading(doc, "8.3 决策曲线与临床净获益（DCA）", 2)
    add_para(doc,
             "DCA 用净获益 NB 评价模型在不同阈值概率下相对“全不干预”的临床价值。"
             "曲线越高，说明在相应阈值区间内的净收益越大。")
    add_image(doc, "dca_curves.png", width_cm=13.0)
    add_caption(doc, "图 9  决策曲线（DCA 净获益）")
    add_para(doc,
             "在较宽的阈值概率区间内，C 特征集及其最优模型的 DCA 曲线明显高于“全不"
             "干预”参考线，说明模型在一定假阳性代价下仍能带来正向净获益；低阈值区间的"
             "净获益随阈值升高而下降，与 NB 公式中假阳性代价项随 p_t/(1−p_t) 增大而上升"
             "的规律一致。")

    add_heading(doc, "8.4 阈值与误差分析（混淆矩阵、假阳/假阴）", 2)
    add_para(doc,
             "以最优组合 C+CatBoost 为例，其阈值为 %s，在测试集上的混淆矩阵为 "
             "TN=%d、FP=%d、FN=%d、TP=%d，对应灵敏度 %s、特异度 %s。" % (
                 fmt(metrics["C"]["catboost"]["threshold"]),
                 metrics["C"]["catboost"]["confusion"]["tn"],
                 metrics["C"]["catboost"]["confusion"]["fp"],
                 metrics["C"]["catboost"]["confusion"]["fn"],
                 metrics["C"]["catboost"]["confusion"]["tp"],
                 fmt(metrics["C"]["catboost"]["sensitivity"]),
                 fmt(metrics["C"]["catboost"]["specificity"])))
    add_image(doc, "confusion_matrix_best.png", width_cm=10.5)
    add_caption(doc, "图 10  最优模型（C+CatBoost）混淆矩阵")
    add_para(doc,
             "在灵敏度优先的阈值策略下，假阴性（FN=%d）被压得较低，代价是假阳性"
             "（FP=%d）相对偏高。对筛查场景而言，这一取舍是可以接受的：漏掉真正的"
             "高风险个体（假阴）通常比提示更多需要进一步检查的个体（假阳）代价更大。"
             % (metrics["C"]["catboost"]["confusion"]["fn"],
                metrics["C"]["catboost"]["confusion"]["fp"]))

    add_heading(doc, "8.5 可解释性分析（SHAP）", 2)
    add_para(doc,
             "SHAP 以平均绝对贡献（mean|SHAP|）度量各特征对预测的整体影响。下表列出"
             "贡献最大的前 10 个特征。")
    shap_names = {
        "newtg": "甘油三酯", "newcrp": "C反应蛋白", "sbp_mean": "平均收缩压",
        "waist_cm": "腰围", "newhdl": "HDL-C", "age": "年龄", "newcho": "总胆固醇",
        "newua": "尿酸", "dbp_mean": "平均舒张压", "mcv": "平均红细胞体积",
    }
    srows = []
    for r in shap_rows[:10]:
        f = r["feature"]
        srows.append([f, shap_names.get(f, VAR_CN.get(f, f)), fmt(r["mean_abs_shap"])])
    add_table(doc,
              ["特征", "含义", "mean|SHAP|"],
              srows, widths=[3.4, 4.6, 3.4], font_size=10)
    add_table_caption(doc, "表 8  最优模型 SHAP 前 10 特征")
    add_image(doc, "shap_summary.png", width_cm=12.0)
    add_caption(doc, "图 11  SHAP 特征重要性汇总图")
    add_para(doc,
             "重要性最高的五个特征依次为 newtg（甘油三酯）、newcrp（C反应蛋白）、"
             "sbp_mean（平均收缩压）、waist_cm（腰围）与 newhdl（HDL-C）。这一结果在"
             "医学常识上是合理的：血脂异常、慢性炎症、血压升高与中心性肥胖都是糖尿病"
             "的重要关联因素，而它们恰好来自体格测量与实验室检查两个数据域——这也从"
             "机制层面解释了为什么加入 B、C 两类数据能带来区分度提升。")

    add_heading(doc, "8.6 小结（哪些数据域带来增益）", 2)
    add_para(doc,
             "综合以上分析可以得到三点结论：其一，数据域的递进引入带来了稳定的增益，"
             "ROC-AUC 从 A 到 C 最高提升约 %s；其二，体格测量与实验室检查两类数据对"
             "判别贡献最大，其代表变量（腰围、血压、血脂、炎症指标）在 SHAP 中位居"
             "前列；其三，概率校准与灵敏度优先的阈值策略使模型更适合筛查场景，"
             "C+CatBoost 在区分度、概率质量与净获益上综合最优。" % fmt(
                 metrics["C"]["catboost"]["roc_auc"] - metrics["A"]["catboost"]["roc_auc"]))

    # ================================================================ 九
    add_heading(doc, "九、总结与展望", 1)
    add_para(doc,
             "本项目以 CHARLS 2011 横断面数据为基础，围绕“多源数据融合的糖尿病预警”"
             "这一算法问题，完成了一次从数据处理、特征工程、泄漏控制、模型比较到可"
             "解释性与应用落地的完整实践。在方法上，项目用 A/B/C 三个递进特征集量化"
             "各数据域的边际贡献，用四种模型横向对比，并以严格的信息泄漏隔离、类别"
             "不平衡加权、概率校准与灵敏度优先阈值作为关键改进，最终在 C 特征集 + "
             "CatBoost 上取得 ROC-AUC %s、PR-AUC %s、Brier %s 的测试表现。"
             % (fmt(BEST[2]["roc_auc"]), fmt(BEST[2]["pr_auc"]), fmt(BEST[2]["brier"])))
    add_para(doc,
             "本研究也存在若干局限。第一，任务性质是横断面筛查而非发病预测，无法"
             "回答“未来是否新发糖尿病”。第二，数据仅来自 2011 年单一时点，样本代表"
             "性与时间外推能力有限。第三，即便做了多域融合，模型的绝对区分度（ROC-AUC "
             "约 0.69）仍属中等水平，说明仅凭非侵入式变量难以把判别精度做得更高。"
             "第四，风险分层的切点带有演示性质，尚未经过临床验证。")
    add_para(doc,
             "后续工作可以从三个方向推进：其一，引入纵向随访数据，把筛查任务拓展为"
             "真正的发病预测，以时间维度提升价值；其二，补充更多低成本、非侵入的"
             "数据域（如生活方式问卷、社区环境变量），进一步挖掘可用的信息；其三，"
             "在方法上尝试更稳健的校准与阈值优化、进行外部验证与迁移性评估，并把模型"
             "接入真实业务系统做端到端检验。总体而言，本次课程设计把“算法—数据—系统”"
             "串成了一个可复现、可解释、可演示的整体，为后续更严肃的研究打下了基础。")

    doc.save(OUT_DOCX)
    print("[saved] %s" % OUT_DOCX)


# =========================================================================== #
def main():
    print("Generating figures ...")
    fig_tech_route(os.path.join(FIG_DIR, "tech_route.png"))
    print("  -> tech_route.png")
    fig_model_framework(os.path.join(FIG_DIR, "model_framework.png"))
    print("  -> model_framework.png")
    print("Building DOCX ...")
    build_docx()
    print("Done.")


if __name__ == "__main__":
    main()
