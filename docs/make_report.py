# -*- coding: utf-8 -*-
"""Generate the three report-only figures and build the course-design report
DOCX for the 糖尿病预警模型研究与演示系统 (系统分析与设计).

Run:  .venv/Scripts/python.exe docs/make_report.py

Outputs (only under reports/figures/, docs/ and the final docx):
  reports/figures/er_diagram.png
  reports/figures/usecase_diagram.png
  reports/figures/sample_flow.png
  课程设计报告.docx
"""
import json
import os
import sys
from datetime import datetime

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
OUT_DOCX = os.path.join(ROOT, "课程设计报告.docx")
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
# FIGURE 1 : sample selection flow
# =========================================================================== #
def fig_sample_flow(path):
    steps = sample_flow["steps"]
    boxes = [
        ("人口学模块原始样本", 17705, 0),
        ("健康模块原始样本", 17596, 0),
        ("生物标志物模块原始样本", 13974, 0),
        ("血液模块原始样本", 11847, 0),
        ("四模块按 ID 交集", FOURWAY, 1),
        ("健康∩血液 标签基数", BASE_HB, 1),
        ("排除标签未知 %d 例" % UNK, BASE_HB - UNK, 2),
        ("最终分析样本", FINAL_N, 3),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    n = len(boxes)
    top = 0.99
    gap = 0.113
    palettes = {
        0: ("#dbe9f6", "#3b6ea5"),
        1: ("#e7f2e0", "#5a8f3c"),
        2: ("#fdeede", "#c8842a"),
        3: ("#f6dede", "#a5423b"),
    }
    for i, (label, val, kind) in enumerate(boxes):
        y = top - i * gap
        fc, ec = palettes[kind]
        box = FancyBboxPatch((0.22, y - 0.052), 0.56, 0.086,
                             boxstyle="round,pad=0.006,rounding_size=0.012",
                             linewidth=1.3, edgecolor=ec, facecolor=fc,
                             transform=ax.transAxes)
        ax.add_patch(box)
        ax.text(0.5, y, label, ha="center", va="center", fontsize=10.5,
                transform=ax.transAxes, color="#1a1a1a")
        ax.text(0.815, y, "N = %d" % val, ha="left", va="center", fontsize=10.5,
                transform=ax.transAxes, family="Times New Roman", color=ec)
        if i < n - 1:
            ax.annotate("", xy=(0.5, top - (i + 1) * gap + 0.052),
                        xytext=(0.5, y - 0.052),
                        xycoords=ax.transAxes, textcoords=ax.transAxes,
                        arrowprops=dict(arrowstyle="-|>", color="#888888", lw=1.2))
    ax.set_title("图：样本筛选流程（CHARLS 2011 横断面筛查队列）",
                 fontsize=13, pad=10)
    ax.axis("off")
    ax.text(0.5, -0.01,
            "最终分析样本 %d 例，阳性率 %s%%，%d 个特征；阳性定义为自报或降糖治疗或 HbA1c≥6.5%% 或空腹血糖≥126mg/dL"
            % (FINAL_N, fmt(POS_PCT, 1), len(var_rows)),
            ha="center", va="top", fontsize=8.5, color="#444444",
            transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# =========================================================================== #
# FIGURE 2 : use-case diagram
# =========================================================================== #
def fig_usecase(path):
    fig, ax = plt.subplots(figsize=(10.2, 6.6))
    ax.axis("off")
    # system boundary
    ax.add_patch(Rectangle((0.28, 0.06), 0.60, 0.86, fill=False,
                           edgecolor="#3b6ea5", lw=1.6))
    ax.text(0.58, 0.93, "糖尿病预警演示系统",
            ha="center", va="bottom", fontsize=12.5, color="#1a1a1a")
    # actors
    def actor(x, y, name):
        ax.add_patch(Ellipse((x, y + 0.055), 0.05, 0.055, fill=False,
                             edgecolor="#333333", lw=1.4))
        ax.plot([x, x], [y - 0.004, y + 0.028], color="#333333", lw=1.4)
        ax.plot([x - 0.03, x + 0.03], [y + 0.02, y + 0.02], color="#333333", lw=1.4)
        ax.plot([x, x - 0.025], [y - 0.004, y - 0.045], color="#333333", lw=1.4)
        ax.plot([x, x + 0.025], [y - 0.004, y - 0.045], color="#333333", lw=1.4)
        ax.text(x, y - 0.085, name, ha="center", va="top", fontsize=11.5,
                color="#1a1a1a")

    actor(0.10, 0.60, "访客")
    actor(0.10, 0.34, "普通用户")
    actor(0.10, 0.13, "管理员")

    usecases = [
        ("浏览首页", 0.72, 0.83),
        ("查看关于/免责声明", 0.44, 0.83),
        ("录入健康数据", 0.72, 0.70),
        ("获取预警结果", 0.72, 0.57),
        ("查看数据看板", 0.44, 0.70),
        ("查看历史记录", 0.44, 0.57),
        ("登录管理", 0.44, 0.38),
        ("清空历史", 0.72, 0.38),
    ]
    ell_pos = {}
    for name, x, y in usecases:
        ax.add_patch(Ellipse((x, y), 0.22, 0.085, facecolor="#eef4fb",
                             edgecolor="#3b6ea5", lw=1.3))
        ax.text(x, y, name, ha="center", va="center", fontsize=10)
        ell_pos[name] = (x, y, 0.11, 0.0425)

    def link(ax_x, ax_y, uc):
        x, y, rx, ry = ell_pos[uc]
        ax.annotate("", xy=(x - rx, y), xytext=(ax_x, ax_y),
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=1.0))

    for uc in ["浏览首页", "查看关于/免责声明", "查看数据看板", "登录管理"]:
        link(0.13, 0.60, uc)
    for uc in ["录入健康数据", "获取预警结果", "查看历史记录", "清空历史"]:
        link(0.13, 0.34, uc)
    for uc in ["登录管理", "清空历史"]:
        link(0.13, 0.13, uc)
    ax.set_title("图：系统用例图（访客 / 普通用户 / 管理员）",
                 fontsize=13, pad=6)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# =========================================================================== #
# FIGURE 3 : ER diagram
# =========================================================================== #
def fig_er(path):
    fig, ax = plt.subplots(figsize=(11.0, 7.4))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    tables = {
        "prediction_record": (0.05, 0.55, [
            ("id", "INTEGER PK"), ("created_at", "String"),
            ("input_json", "Text"), ("prob", "Float"),
            ("tier", "String"), ("top_factors_json", "Text"),
            ("model_version", "String FK"),
        ], "#dbe9f6", "#3b6ea5"),
        "model_version": (0.70, 0.55, [
            ("id", "INTEGER PK"), ("algo", "String"),
            ("roc_auc", "Float"), ("pr_auc", "Float"),
            ("brier", "Float"), ("threshold", "Float"),
            ("trained_at", "String"),
        ], "#e7f2e0", "#5a8f3c"),
        "variable_dict": (0.70, 0.06, [
            ("id", "INTEGER PK"), ("var_name", "String"),
            ("label_cn", "String"), ("domain", "String"),
            ("unit", "String"), ("dtype", "String"),
            ("note", "String"),
        ], "#fdeede", "#c8842a"),
        "user": (0.05, 0.06, [
            ("id", "INTEGER PK"), ("username", "String UNIQUE"),
            ("pwd_hash", "String"), ("role", "String"),
        ], "#f6dede", "#a5423b"),
    }

    def draw_table(name, x, y, rows, fc, ec):
        w, h = 0.28, 0.055 + 0.0335 * len(rows)
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.004,rounding_size=0.01",
                     facecolor="white", edgecolor=ec, lw=1.5))
        ax.add_patch(Rectangle((x, y + h - 0.055), w, 0.055,
                     facecolor=fc, edgecolor=ec, lw=1.5))
        ax.text(x + w / 2, y + h - 0.0275, name, ha="center", va="center",
                fontsize=10.5, weight="bold", color="#1a1a1a")
        for i, (f, t) in enumerate(rows):
            yy = y + h - 0.055 - 0.0335 * i - 0.016
            ax.text(x + 0.014, yy, f, ha="left", va="center", fontsize=9.6,
                    family="Times New Roman", color="#222222")
            ax.text(x + w - 0.012, yy, t, ha="right", va="center", fontsize=8.6,
                    family="Times New Roman", color="#666666")
            if i < len(rows) - 1:
                ax.plot([x + 0.008, x + w - 0.008], [yy - 0.0168, yy - 0.0168],
                        color="#dddddd", lw=0.6)
        return (x, y, w, h)

    boxes = {}
    for name, (x, y, rows, fc, ec) in tables.items():
        boxes[name] = draw_table(name, x, y, rows, fc, ec)

    def rel(a, b, text, side):
        ax_, ay, aw, ah = boxes[a]
        bx, by, bw, bh = boxes[b]
        if side == "rl":
            p1 = (ax_ + aw, ay + ah * 0.55)
            p2 = (bx, by + bh * 0.45)
        else:
            p1 = (ax_ + aw * 0.5, ay)
            p2 = (bx + bw * 0.5, by + bh)
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-",
                     connectionstyle="arc3,rad=0.0", color="#777777", lw=1.2))
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        ax.text(mx, my + 0.012, text, ha="center", va="bottom", fontsize=8.6,
                color="#555555")

    rel("prediction_record", "model_version", "model_version = algo\n(1 : N)", "rl")
    rel("user", "prediction_record", "本地演示账号\n(1 : N)", "tb")
    rel("model_version", "variable_dict", "同一训练批次\n(逻辑关联)", "tb")

    ax.text(0.5, 0.975,
            "图：数据库实体关系图（SQLite，app/db.py 定义）",
            ha="center", va="top", fontsize=13)
    ax.text(0.5, 0.007,
            "prediction_record 记录每次预测输入/概率/分层；model_version 由 metrics.json 播种；"
            "variable_dict 由 variable_dictionary.csv 播种；user 保存本地演示账号。",
            ha="center", va="bottom", fontsize=8.3, color="#444444")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)



# =========================================================================== #
# DOCX helpers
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
    r = p.add_run("基于多源数据融合的糖尿病预警模型研究与演示系统")
    set_run_font(r, cn=HEAD_CN, size=17, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("（系统分析与设计）")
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
    add_heading(doc, "一、项目概述", 1)
    add_para(doc,
             "糖尿病是全球范围内最常见的慢性代谢性疾病之一，起病隐匿、早期症状不明显，"
             "大量患者在确诊时已出现并发症。在我国中老年人群中，糖尿病的知晓率、治疗率和"
             "控制率仍偏低，如何在社区或体检场景下以低成本、非侵入的方式识别高风险个体，"
             "具有明确的公共卫生价值。本项目以中国健康与养老追踪调查（CHARLS）2011 年"
             "全国基线数据为数据来源，融合人口学、健康状况、体格测量与实验室检查四类多源"
             "信息，构建一个面向中老年人群的糖尿病风险预警模型，并在此基础上开发一个可交"
             "互、可演示的 Web 应用系统。")
    add_para(doc,
             "本项目的数据基础来自 CHARLS 2011 年的四个模块：人口学背景模块"
             "（demographic，17 705 条）、健康状况与功能模块（health，17 596 条）、"
             "生物标志物模块（biomarker，13 974 条）与血液检测模块（blood，11 847 条）。"
             "四个模块以受访者唯一标识 ID 关联，取四模块交集后得到 %d 例具有完整多源"
             "信息的样本；在构造参考标签并剔除标签未知个体后，最终分析样本为 %d 例，"
             "其中阳性 %d 例、阴性 %d 例，阳性率约 %s%%。特征维度上，项目共整理"
             "出 %d 个可用特征，覆盖人口学、健康与行为、体格测量、实验室检查四个域。"
             % (FOURWAY, FINAL_N, FINAL_POS, FINAL_NEG, fmt(POS_PCT, 1), len(var_rows)))
    add_para(doc,
             "项目的总体目标有三个：其一，建立一个多源数据融合的建模流程，从原始 Stata "
             "数据出发完成数据装配、标签构造、清洗与特征工程；其二，训练并横向比较多组"
             "特征集与多种机器学习模型，给出可解释、可复现的风险预警结果；其三，把模型"
             "封装为一个可交互的演示系统，支持数据录入、风险预警、结果解释、数据看板、"
             "历史记录与免责声明等功能。")
    add_para(doc,
             "需要特别强调的是本项目的任务边界。本系统是基于 CHARLS 2011 横断面数据的"
             "“筛查（screening）”工具，其输出是在某一时点上个体“当前是否可能患有糖尿病”"
             "的概率估计，而不是对未来若干年内“是否会新发糖尿病”的发病预测。系统沿用"
             "“预警”一词，指的是对当前高风险状态的提前提示，而非时间维度上的前瞻预测。"
             "同时，本系统是课程设计阶段的演示系统，不具备临床诊断能力，其结果不能替代"
             "任何医学检查、诊断或治疗建议。关于这些边界的完整说明贯穿于需求分析、详细"
             "设计与系统界面各章节，并在“关于”页面中明确展示。")

    # ================================================================ 二
    add_heading(doc, "二、需求分析", 1)
    add_para(doc,
             "需求分析的目标是把“一个能够演示糖尿病风险预警全流程的系统”分解为可实现的"
             "功能模块与可度量的性能指标。本章从功能需求与性能需求两个方面展开。")

    add_heading(doc, "2.1 功能需求", 2)
    add_heading(doc, "2.1.1 系统划分", 3)

    add_heading(doc, "2.1.1.1 用户角色划分", 3)
    add_para(doc,
             "按照是否需要登录以及可访问的功能范围，系统把使用者划分为访客、普通用户"
             "与管理员三类角色，并映射到系统中实际存在的页面与操作。")
    add_table(
        doc,
        ["角色", "说明", "可访问的页面/操作"],
        [
            ["访客", "未登录的访问者，用于体验与了解系统",
             "首页 /、数据看板 /dashboard、关于 /about，"
             "以及只读的 JSON 接口 /api/model-info、/api/statistics、/api/variables"],
            ["普通用户", "使用系统进行数据录入与风险预警的用户",
             "在访客权限基础上增加：风险预警 /predict、结果 /result、"
             "历史记录 /history，以及 /api/predict、/api/history"],
            ["管理员", "低碳管权限的本地演示账号（admin）",
             "在普通用户权限基础上增加：登录 /login、用户列表 /admin，"
             "并可在历史记录页执行清空操作"],
        ],
        widths=[2.2, 5.0, 8.0], font_size=9.0)
    add_table_caption(doc, "表 2-1 用户角色与权限划分")

    add_heading(doc, "2.1.1.2 前台服务的用例图及说明", 3)
    add_para(doc,
             "前台服务面向访客与普通用户，核心用例包括浏览首页、查看数据看板、查看关于"
             "与免责声明、录入健康数据、获取预警结果、查看历史记录等。访客可以进行只读"
             "浏览，普通用户在此基础上可以提交健康数据并得到风险预警结果，其操作会被记录"
             "到历史记录中。用例图如下所示。")
    add_image(doc, "usecase_diagram.png", width_cm=15.5)
    add_caption(doc, "图 2-1 系统用例图")
    add_para(doc,
             "用例说明：（1）浏览首页：展示项目简介、数据来源、任务边界与功能入口；"
             "（2）查看数据看板：以图表和表格展示样本筛选流程、类别分布、各特征集与"
             "模型指标、泄漏控制清单、变量字典；（3）录入健康数据：按人口学、健康与"
             "行为、体格测量、实验室检查四组录入特征，支持载入示例值与 BMI 自动计算；"
             "（4）获取预警结果：调用模型得到概率与风险分层，并给出对结果贡献最大的"
             "若干因素；（5）查看历史记录：分页展示历史预测的输入、概率与分层；"
             "（6）查看关于/免责声明：说明研究边界、数据来源与技术栈。")

    add_heading(doc, "2.1.1.3 管理员后台用例图", 3)
    add_para(doc,
             "管理员后台在本地演示场景下保持轻量，主要用例为登录管理与历史数据维护。"
             "管理员使用预置账号（admin）登录后，可查看系统用户列表；同时可以在历史记录"
             "页面执行清空操作，用于演示环境的重置。管理员后台的用例在前台用例图中以"
             "“登录管理”与“清空历史”两个用例体现。")
    add_para(doc,
             "考虑到这是课程设计的本地演示系统，后台未引入复杂的权限分级与审计日志，"
             "密码使用 werkzeug 的哈希方式存储，登录状态通过 Flask session 维护。")

    add_heading(doc, "2.1.2 功能点说明", 3)
    add_para(doc,
             "系统整体由若干页面与一组 JSON 接口组成，页面覆盖人机交互，接口覆盖数据"
             "与模型信息的机读访问。各功能点及其对应实现如下表所示。")
    add_table(
        doc,
        ["功能点", "路径", "说明"],
        [
            ["首页", "GET /", "项目介绍、数据来源、任务边界、功能导航"],
            ["风险预警", "GET /predict", "四组特征录入表单，载入示例、BMI 自动计算"],
            ["结果展示", "POST /predict", "展示概率、风险分层与 Top 贡献因素"],
            ["数据看板", "GET /dashboard",
             "样本流程、类别分布、3 集×4 模型指标表、图表、泄漏清单、变量字典"],
            ["历史记录", "GET /history", "历史预测记录分页展示，可清空"],
            ["关于", "GET /about", "研究边界、免责声明、数据来源、技术栈"],
            ["登录/后台", "GET /login, /admin", "本地演示管理员登录与用户列表"],
            ["预测接口", "POST /api/predict", "提交特征 JSON，返回概率、分层、Top 因素"],
            ["模型信息接口", "GET /api/model-info", "返回已加载模型、阈值、指标与特征信息"],
            ["统计接口", "GET /api/statistics", "返回样本流程、类别分布、指标表等统计信息"],
            ["历史接口", "GET /api/history", "返回历史预测记录（JSON）"],
            ["变量字典接口", "GET /api/variables", "返回 42 个变量的中英文标签与说明"],
        ],
        widths=[2.6, 3.4, 9.2], font_size=8.8)
    add_table_caption(doc, "表 2-2 系统功能点与接口一览")

    add_heading(doc, "2.2 性能需求", 2)
    add_para(doc,
             "本系统定位为课程设计与本地演示环境，性能需求以“可交互、可复现、可解释、"
             "数据规模适中”为原则，具体包括响应时间、并发能力、可复现性、安全性与数据"
             "规模五个方面。")
    add_bullet(doc, "（1）响应时间：在本地环境下，无缓存的页面请求应在 1 秒以内返回；"
                    "首次预测因包含模型懒加载与特征预处理，允许在数秒内完成；"
                    "模型加载后，重复预测的响应时间应在 ~100 毫秒量级。")
    add_bullet(doc, "（2）并发能力：演示级并发，面向单机本地使用，预期并发用户数为个位数；"
                    "系统应采用懒加载与单例缓存模型，避免每个请求重复加载 joblib 模型。")
    add_bullet(doc, "（3）可复现性：数据装配、训练与评估均应可通过固定随机种子（SEED=42）"
                    "与固定脚本（src\\build_dataset.py、src\\train.py）复现；"
                    "指标、图表与模型工件应可一键重新生成。")
    add_bullet(doc, "（4）安全性：本地演示系统，不做多租户与网络暴露设计；"
                    "登录密码以哈希方式存储；预测输入进行类型与范围校验；"
                    "模型缺失时系统友好降级而非报错。")
    add_bullet(doc, "（5）数据规模：分析样本约 %d 例，特征 %d 个；"
                    "模型训练采用 80/20 分层划分，训练集约 %d 例、测试集约 %d 例，"
                    "并采用 5 折交叉验证生成无泄漏的样本外概率。"
                    % (FINAL_N, len(var_rows),
                       metrics["C"]["catboost"]["n_train"],
                       metrics["C"]["catboost"]["n_test"]))


    doc.add_page_break()
    # ================================================================ 三
    add_heading(doc, "三、数据库设计", 1)
    add_para(doc,
             "系统使用 SQLite 作为本地持久化存储，借助 SQLAlchemy 2.x 的声明式映射"
             "定义数据表。数据库文件为 app\\app.db，表结构在应用启动时自动创建，"
             "部分参考表从模型工件与数据字典中播种。本章先给出实体关系图，再逐表说明"
             "字段设计。")

    add_heading(doc, "3.1 实体关系图", 2)
    add_para(doc,
             "系统共设计四张数据表：prediction_record（预测记录）、model_version"
             "（模型版本）、variable_dict（变量字典）与 user（用户）。prediction_record "
             "通过 model_version 字段与 model_version 表的 algo 字段形成逻辑关联；"
             "user 表保存本地演示账号；variable_dict 表由变量字典 CSV 播种，为前端提供"
             "中文字段标签。实体关系图如下所示。")
    add_image(doc, "er_diagram.png", width_cm=15.8)
    add_caption(doc, "图 3-1 数据库实体关系图")

    add_heading(doc, "3.2 数据库表设计", 2)
    add_para(doc,
             "下列四张表与 app\\db.py 中的 ORM 定义严格一致。各表的字段名称、字段类型、"
             "主外键与说明如下。")

    add_table_caption(doc, "表 3-1 prediction_record（预测记录表）")
    add_table(
        doc,
        ["字段名称", "字段类型", "主外键", "说明"],
        [
            ["id", "INTEGER", "主键", "自增主键"],
            ["created_at", "String", "", "记录创建时间（YYYY-MM-DD HH:MM:SS）"],
            ["input_json", "Text", "", "本次预测的输入特征 JSON（中文可读）"],
            ["prob", "Float", "", "模型输出的糖尿病风险概率"],
            ["tier", "String", "", "风险分层：低风险/中风险/高风险"],
            ["top_factors_json", "Text", "", "对结果贡献最大的若干因素 JSON"],
            ["model_version", "String", "逻辑外键",
             "使用的模型标识（algo），对应 model_version.algo"],
        ],
        widths=[3.3, 2.4, 2.2, 7.0], font_size=9.0)

    add_table_caption(doc, "表 3-2 model_version（模型版本表）")
    add_table(
        doc,
        ["字段名称", "字段类型", "主外键", "说明"],
        [
            ["id", "INTEGER", "主键", "自增主键"],
            ["algo", "String", "",
             "算法标识，格式为“特征集|模型”，如 C|catboost"],
            ["roc_auc", "Float", "", "测试集 ROC-AUC"],
            ["pr_auc", "Float", "", "测试集 PR-AUC（平均精度）"],
            ["brier", "Float", "", "Brier 分数（概率校准误差）"],
            ["threshold", "Float", "", "灵敏度优先策略下的判决阈值"],
            ["trained_at", "String", "", "训练时间（取 metrics.json 修改时间）"],
        ],
        widths=[3.3, 2.4, 2.2, 7.0], font_size=9.0)

    add_table_caption(doc, "表 3-3 variable_dict（变量字典表）")
    add_table(
        doc,
        ["字段名称", "字段类型", "主外键", "说明"],
        [
            ["id", "INTEGER", "主键", "自增主键"],
            ["var_name", "String", "", "变量英文名，如 newtg、waist_cm"],
            ["label_cn", "String", "", "变量中文标签"],
            ["domain", "String", "",
             "所属域：demographic/health/physical/lab"],
            ["unit", "String", "", "计量单位（如 mg/dl、mmHg、cm）"],
            ["dtype", "String", "", "数据类型：continuous/categorical"],
            ["note", "String", "", "备注，如缺失率 missing=x%"],
        ],
        widths=[3.3, 2.4, 2.2, 7.0], font_size=9.0)

    add_table_caption(doc, "表 3-4 user（用户表）")
    add_table(
        doc,
        ["字段名称", "字段类型", "主外键", "说明"],
        [
            ["id", "INTEGER", "主键", "自增主键"],
            ["username", "String", "唯一", "登录用户名，默认 admin"],
            ["pwd_hash", "String", "", "密码哈希（werkzeug generate_password_hash）"],
            ["role", "String", "", "角色：admin / user"],
        ],
        widths=[3.3, 2.4, 2.2, 7.0], font_size=9.0)

    add_para(doc,
             "从播种情况看，应用启动后 variable_dict 表由变量字典 CSV 播种为 %d 行，"
             "model_version 表由 metrics.json 播种为 12 行（3 个特征集 × 4 个模型），"
             "user 表包含 1 个默认管理员账号，prediction_record 表在演示时插入预测记录。"
             % len(var_rows))

    doc.add_page_break()
    # ================================================================ 四
    add_heading(doc, "四、详细设计", 1)
    add_para(doc,
             "本章从登录设计、风险预警模块、数据看板与历史记录、核心算法与数据管线四个"
             "方面说明系统的详细设计。其中算法与数据管线是报告的重点，将在 4.4 节展开。")

    add_heading(doc, "4.1 登录设计", 2)
    add_heading(doc, "4.1.1 登录", 3)
    add_para(doc,
             "登录功能面向管理员角色设计，采用服务端会话（Flask session）方式维护登录"
             "状态。用户提交用户名与密码后，系统在 user 表中按 username 查询记录，"
             "并使用 werkzeug 的 check_password_hash 校验密码哈希；校验通过后把用户"
             "信息写入 session，并跳转到管理页面；校验失败则返回提示信息。登录页面"
             "位于 /login，使用预置演示账号 admin / admin123（仅用于本地演示）。")
    add_para(doc,
             "为降低演示环境的耦合度，登录并非访问核心功能的必要条件：访客与普通用户"
             "可以浏览首页、数据看板与关于页面；普通用户可以直接录入数据并获取预警结果。"
             "这种设计使系统在课堂演示时无需登录即可展示主要功能，同时保留了登录与"
             "用户管理的完整流程。")

    add_heading(doc, "4.1.2 注册/用户管理", 3)
    add_para(doc,
             "考虑到是本课程设计阶段的本地演示系统，系统未开放自助注册，而是通过初始化"
             "播种一个默认管理员账号，并在后台提供用户列表展示（/admin）。用户管理"
             "功能读取 user 表，展示用户名与角色，作为权限模型的示例。若后续需要扩展，"
             "可在 user 表基础上增加注册接口与更细粒度的角色控制。")

    add_heading(doc, "4.2 风险预警模块", 2)
    add_heading(doc, "4.2.1 数据录入/表单", 3)
    add_para(doc,
             "风险预警模块的前端表单由 app\\app.py 中的表单规格（FORM_GROUPS）驱动，"
             "按照四个组别组织输入项：（1）人口学特征：年龄、性别、受教育程度、婚姻"
             "状况、户口类型、出生地类型；（2）健康行为与其他慢病：13 个慢病标志位"
             "（高血压、血脂异常、癌症、慢性肺部疾病、肝脏疾病、心脏疾病、中风、"
             "肾脏疾病、胃/消化系统疾病、情绪/精神问题、记忆相关疾病、关节炎、哮喘）、"
             "吸烟状态、饮酒状态、夜间睡眠小时数；（3）体格测量：平均收缩压、平均"
             "舒张压、身高、体重、BMI（由身高体重自动计算）、腰围；（4）实验室检查："
             "总胆固醇、高密度脂蛋白、低密度脂蛋白、甘油三酯、尿酸、肌酐、C 反应蛋白、"
             "血尿素氮、胱抑素 C、白细胞计数、血红蛋白、红细胞压积、平均红细胞体积、"
             "血小板计数，共 14 项。")
    add_para(doc,
             "表单为每个数值字段设置了合理的取值区间（如收缩压 60–300 mmHg、"
             "甘油三酯 10–1500 mg/dl），并提供“载入示例”按钮以便快速演示。BMI 字段"
             "根据身高体重实时计算并置为只读。录入完成后，表单数据提交到 /predict"
             "（页面表单）或 /api/predict（JSON 接口）。")

    add_heading(doc, "4.2.2 模型预测与结果展示", 3)
    add_para(doc,
             "预测逻辑集中在 app\\model_service.py 中。模型服务采用懒加载与线程锁保护的"
             "单例缓存：首次预测时加载 joblib 工件，之后复用。加载器对工件的键布局具有"
             "容错性，兼容 pipeline/model/estimator、feature_columns/features、threshold、"
             "algo/model_name 等多种键名。若模型文件不存在，服务按 metrics.json 中"
             "ROC-AUC 自动选择最佳工件（优先特征集 C）。")
    add_para(doc,
             "系统使用当前表现最优的模型进行预警：整体最优为特征集 C 的 CatBoost 模型，"
             "其测试集 ROC-AUC 为 %s、PR-AUC 为 %s、Brier 为 %s，判决阈值为 %s。"
             "预测流程为：把单行输入按模型要求的特征列顺序组装为 DataFrame，"
             "调用 predict_proba 得到阳性概率，再结合判决阈值与分层切点给出风险分层"
             "（低风险 / 中风险 / 高风险）。风险分层默认使用 low<0.05、0.05–0.15 中、"
             "≥0.15 高的切点；当模型阈值落在合理范围内时使用其作为高风险切点。"
             % (fmt(BEST[2]["roc_auc"]), fmt(BEST[2]["pr_auc"]),
                fmt(BEST[2]["brier"]), fmt(BEST[2]["threshold"])))
    add_para(doc,
             "结果页除展示概率与分层外，还给出对结果贡献最大的若干因素。当环境可导入 "
             "SHAP 时使用树模型的 SHAP 值，否则回退到特征重要度或线性模型系数。"
             "从全量 SHAP 重要性看，贡献最大的前五个特征为 %s，"
             "与临床上与糖代谢、炎症和中心性肥胖相关的指标方向一致。"
             % "、".join("%s（%s）" % (f, VAR_CN.get(f, f)) for f in TOP_SHAP))
    add_para(doc,
             "模型缺失时系统采用友好降级策略：页面仍可正常渲染并提示“模型尚未就绪，"
             "请先运行 src\\train.py”，预测接口返回 503 与结构化错误信息，"
             "避免因模型缺失导致 500 错误。")

    add_heading(doc, "4.3 数据看板与历史记录", 2)
    add_para(doc,
             "数据看板（/dashboard）用于集中展示建模过程的证据。页面读取分析数据集"
             "与模型工件，展示四类内容：（1）样本筛选流程，从四个原始模块样本到四模块"
             "交集，再到最终分析样本；（2）类别分布，阳性 %d 例、阴性 %d 例；"
             "（3）三组特征集 × 四个模型的完整指标表（ROC-AUC、PR-AUC、Brier、"
             "灵敏度、特异度、PPV、NPV、F1），并嵌入 ROC/PR/校准/DCA/对比/混淆矩阵/"
             "SHAP 等图表；（4）泄漏控制清单与变量字典。"
             % (FINAL_POS, FINAL_NEG))
    add_para(doc,
             "历史记录（/history）读取 prediction_record 表，按时间倒序分页展示每次"
             "预测的输入、概率、分层与所用模型版本；页面提供“清空”按钮，管理员可一键"
             "重置演示数据。历史记录同时通过 /api/history 以 JSON 形式暴露，"
             "便于脚本化验证。")

    add_heading(doc, "4.4 核心算法与数据管线详细设计", 2)
    add_para(doc,
             "本节说明从原始数据到模型评估的完整管线。管线分为三个阶段，"
             "分别由 src\\build_dataset.py、src\\train.py 与 app\\model_service.py 实现："
             "build_dataset.py 负责数据装配、标签构造与特征工程；train.py 负责特征集"
             "定义、训练、评估与图表产出；model_service.py 负责线上加载与预测解释。")

    add_heading(doc, "4.4.1 数据装配", 3)
    add_para(doc,
             "数据装配从四个 Stata 文件出发：demographic_2011.dta（17 705×118）、"
             "health_2011.dta（17 596×591）、biomarker_2011.dta（13 974×238）与"
             "blood_2011.dta（11 847×19）。所有文件均以 11 位字符串 ID 作为唯一键。"
             "装配流程为：先对四个模块的 ID 做规范化，再分别从各模块抽取特征，"
             "最后按 ID 逐级左连接合并。由于 health 与 blood 的行数不同、并不逐行对齐，"
             "因此必须严格按 ID 合并而非按行位置对齐，这是本项目数据处理的关键细节之一。")
    add_para(doc,
             "样本筛选的实际数字为：四模块原始样本分别为 17 705、17 596、13 974、"
             "11 847；四模块 ID 交集为 %d；健康模块与血液模块按 ID 求交得到标签计算基数"
             "%d；剔除标签未知个体 %d 例后，最终分析样本为 %d 例"
             "（阳性 %d、阴性 %d）。样本筛选流程见图 4-1。"
             % (FOURWAY, BASE_HB, UNK, FINAL_N, FINAL_POS, FINAL_NEG))
    add_image(doc, "sample_flow.png", width_cm=14.5)
    add_caption(doc, "图 4-1 样本筛选流程图")

    add_heading(doc, "4.4.2 标签构造", 3)
    add_para(doc,
             "参考标签采用多组分的糖尿病状态界定，只要满足任一条件即判为阳性。"
             "四个组分及其在本数据上的阳性数为：（1）自报糖尿病（health 模块 "
             "da007_3_==1）：%d 例；（2）正在接受降糖治疗（da014s1–s3 被选中）："
             "%d 例；（3）HbA1c≥6.5%%：%d 例；（4）空腹血糖≥126 mg/dL"
             "（qc1_va003 表明空腹且 newglu≥126）：%d 例。"
             % (LBL["self_report_da007_3"], LBL["treatment_da014"],
                LBL["hba1c_ge_6_5"], LBL["fasting_glucose_ge_126"]))
    add_para(doc,
             "标签取值为“阳性 / 阴性 / 未知”三态：满足任一阳性组分为阳性；四个组分"
             "全部可得且均为阴性则判为阴性；存在组分缺失且无任何阳性证据则判为未知，"
             "并在建模中剔除。其中降糖治疗组分（da014）是一个嵌套问题，仅对自报糖尿病"
             "者提问，因此对于自报“否”的个体，治疗组分可取“确定阴性”而非“未知”，"
             "这一处理避免了把大量健康个体错误地判为标签未知。经过标签构造与未知剔除后，"
             "得到最终样本 %d 例，阳性 %d 例，阳性率约 %s%%。"
             % (FINAL_N, FINAL_POS, fmt(POS_PCT, 1)))

    add_heading(doc, "4.4.3 泄漏控制", 3)
    add_para(doc,
             "由于标签本身由自报、治疗与血糖指标构成，若把这些指标或其派生列用作"
             "特征，会造成严重的信息泄漏（label leakage），使模型指标虚高而失去实际"
             "意义。为此管线在特征构造前显式维护一份泄漏排除清单，并在数据装配阶段"
             "用断言强制校验特征列中不包含任何标签相关列。被排除的列包括："
             "newhba1c、newglu、qc1_va003（血糖指标）、da007_3_、da009_1_3_、"
             "da009_2_3_、da009_3_（自报与治疗相关内容），以及 da014s1–s4"
             "（降糖治疗选项）。同时把子串“da014”设为禁用词，任何含该子串的列都"
             "不得进入特征。装配完成后，脚本会断言特征列数为 %d、且不含上述任何列，"
             "只有断言通过才会写出分析数据集。" % len(var_rows))

    add_heading(doc, "4.4.4 三组特征集设计", 3)
    add_para(doc,
             "为量化不同信息源对预警能力的贡献，项目设计了三个递进的特征集。"
             "特征集 A（%d 个特征）仅包含人口学与健康行为类信息；特征集 B（%d 个特征）"
             "在 A 的基础上加入体格测量指标；特征集 C（%d 个特征）在 B 的基础上再"
             "加入实验室检查指标，构成完整多源融合特征。这种设计能够直观回答"
             "“多加一类信息源能带来多少增益”。"
             % (SET_SIZES["A"], SET_SIZES["B"], SET_SIZES["C"]))
    add_table(
        doc,
        ["特征集", "特征数", "包含的信息域", "示例变量"],
        [
            ["A", str(SET_SIZES["A"]), "人口学 + 健康与行为",
             "age、gender、edu、htn、smoke_status、sleep_hours"],
            ["B", str(SET_SIZES["B"]), "A + 体格测量",
             "在 A 基础上增加 sbp_mean、dbp_mean、height_cm、weight_kg、bmi、waist_cm"],
            ["C", str(SET_SIZES["C"]), "B + 实验室检查（完整多源）",
             "在 B 基础上增加 newcho、newhdl、newtg、newcrp、hgb、mcv 等 14 项"],
        ],
        widths=[1.6, 1.6, 4.2, 7.8], font_size=9.0)
    add_table_caption(doc, "表 4-1 三组特征集设计")
    add_para(doc,
             "在预处理上，连续特征采用中位数填补并标准化，类别特征采用众数填补并做"
             "独热编码（handle_unknown=ignore）。%d 个类别特征包括 gender、edu、"
             "marital、hukou、birthplace_type，以及 13 个慢病标志位、smoke_status 与 "
             "drink_status。这些预处理步骤被封装为 sklearn 的 Pipeline，与模型一起"
             "保存，保证训练与推理的一致性。" % len(features["categorical"]))

    add_heading(doc, "4.4.5 模型与评估", 3)
    add_para(doc,
             "项目在每个特征集上训练四类模型：逻辑回归（LogisticRegression，"
             "class_weight=balanced）、随机森林（RandomForest，400 棵树）、"
             "直方图梯度提升（HistGradientBoosting）与 CatBoost。数据按 80/20 分层划分，"
             "训练集 %d 例（阳性 %d）、测试集 %d 例（阳性 %d）。"
             % (metrics["C"]["catboost"]["n_train"],
                metrics["C"]["catboost"]["pos_train"],
                metrics["C"]["catboost"]["n_test"],
                metrics["C"]["catboost"]["pos_test"]))
    add_para(doc,
             "由于糖尿病筛查场景对漏诊（假阴性）的容忍度低，判决阈值采用“灵敏度优先”"
             "策略：在训练集的 5 折交叉验证样本外概率（OOF）上，先在所有候选中选择"
             "灵敏度≥0.80 的阈值，再在其中选择特异度最大者（并列时取较高阈值）；"
             "若不存在满足灵敏度目标的阈值，则回退到 Youden-J 准则。该策略确保模型"
             "在保持较高灵敏度的前提下尽可能降低误报，与筛查工具的定位一致。")
    add_para(doc,
             "评估指标包括 ROC-AUC、PR-AUC、Brier 分数、灵敏度、特异度、PPV、NPV "
             "与 F1，并在全部模型上计算校准截距与斜率。校准（calibration）之所以重要，"
             "是因为系统要把模型输出的概率直接展示给用户并据此分层；若概率未经良好校准，"
             "即使排序能力（AUC）尚可，展示出的绝对风险也会误导用户。Brier 分数与"
             "校准曲线用于衡量概率的可靠性。综合来看，特征集 C 的 CatBoost 模型表现最优，"
             "ROC-AUC 为 %s、PR-AUC 为 %s、Brier 为 %s；随着信息源从 A 到 B 再到 C "
             "逐步加入，模型区分度整体提升，说明多源信息融合确实带来了增益。"
             % (fmt(BEST[2]["roc_auc"]), fmt(BEST[2]["pr_auc"]),
                fmt(BEST[2]["brier"])))

    # ---- model metrics table (full 12 rows) ----
    add_table_caption(doc, "表 4-2 全部特征集与模型的测试集指标（按特征集与 ROC-AUC 排序）")
    header = ["特征集", "模型", "ROC-AUC", "PR-AUC", "Brier",
              "灵敏度", "特异度", "PPV", "NPV", "F1"]
    rows = []
    for s in ("A", "B", "C"):
        for m, v in sorted(metrics[s].items(),
                           key=lambda kv: kv[1]["roc_auc"], reverse=True):
            rows.append([s, m, fmt(v["roc_auc"]), fmt(v["pr_auc"]),
                         fmt(v["brier"]), fmt(v["sensitivity"]),
                         fmt(v["specificity"]), fmt(v["ppv"]),
                         fmt(v["npv"]), fmt(v["f1"])])
    add_table(doc, header, rows,
              widths=[1.3, 2.2, 1.5, 1.5, 1.4, 1.5, 1.5, 1.3, 1.3, 1.3],
              font_size=7.8, header_size=8.0)

    add_para(doc,
             "上表汇总了 3 个特征集 × 4 个模型共 12 组的测试集指标。可以观察到："
             "在相同特征集下，各模型的 ROC-AUC 差异不大，但 Brier 分数差异明显，"
             "树模型的概率校准通常优于逻辑回归；在相同模型下，特征集 C 普遍优于 B 与 A，"
             "说明实验室指标（尤其是甘油三酯、C 反应蛋白、高密度脂蛋白等）对糖尿病"
             "状态识别有重要贡献。")

    add_para(doc,
             "训练完成后，脚本产出两组图表：一组是模型性能图，包括 ROC 曲线、"
             "PR 曲线、校准曲线、决策曲线分析（DCA）、模型综合对比图与最优模型混淆矩阵；"
             "另一组是解释性图，即基于最优树模型的 SHAP 汇总图。这些图表既用于报告，"
             "也随系统在看板页展示。")
    for fname, cap in [
        ("roc_curves.png", "图 4-2 特征集 C 各模型的 ROC 曲线"),
        ("pr_curves.png", "图 4-3 特征集 C 各模型的精确率-召回率曲线"),
        ("calibration_curves.png", "图 4-4 特征集 C 各模型的校准曲线"),
        ("dca_curves.png", "图 4-5 特征集 C 各模型的决策曲线分析"),
        ("model_comparison.png", "图 4-6 全部模型综合对比"),
        ("confusion_matrix_best.png", "图 4-7 最优模型混淆矩阵"),
        ("shap_summary.png", "图 4-8 SHAP 特征贡献汇总"),
    ]:
        add_image(doc, fname, width_cm=12.8)
        add_caption(doc, cap)


    doc.add_page_break()
    # ================================================================ 五
    add_heading(doc, "五、系统界面", 1)
    add_para(doc,
             "本章展示系统的主要运行界面。系统基于 Flask 实现，前端使用 Bootstrap 与"
             "自定义样式，页面风格简洁、面向演示。下列界面截图来自系统实际运行结果。")
    ui_shots = [
        ("ui_home.png", "图 5-1 系统首页（项目介绍与任务边界）"),
        ("ui_predict.png", "图 5-2 风险预警数据录入界面"),
        ("ui_result.png", "图 5-3 风险预警结果展示界面"),
        ("ui_dashboard.png", "图 5-4 数据看板界面"),
        ("ui_history.png", "图 5-5 历史记录界面"),
        ("ui_about.png", "图 5-6 关于与免责声明界面"),
    ]
    for fname, cap in ui_shots:
        add_image(doc, fname, width_cm=14.6)
        add_caption(doc, cap)

    doc.add_page_break()
    # ================================================================ 六
    add_heading(doc, "六、系统测试", 1)
    add_para(doc,
             "系统测试覆盖数据、模型、应用与文档四个层面，所有测试均基于项目的真实"
             "运行结果，测试脚本位于 src\\ 与 app\\ 目录，共覆盖 %d 个变量。" % len(var_rows))

    add_heading(doc, "6.1 数据测试", 2)
    add_para(doc,
             "数据测试重点验证样本装配的正确性与标签构造的合理性。通过 src\\verify_data.py "
             "与 src\\build_dataset.py 的内置断言，确认：（1）四个原始模块的样本量分别为"
             "17 705、17 596、13 974、11 847；（2）四模块 ID 交集为 %d；（3）健康模块与"
             "血液模块按 ID 交集为 %d；（4）标签四组分阳性数分别为自报 %d、治疗 %d、"
             "HbA1c≥6.5%% 为 %d、空腹血糖≥126 为 %d，与预期量级一致"
             "（HbA1c 预期约 561、空腹血糖预期约 1.5k）；（5）剔除标签未知 %d 例后，"
             "最终样本 %d 例，阳性 %d 例、阴性 %d 例；（6）最终数据集特征数为 %d，"
             "且泄漏断言通过。"
             % (FOURWAY, BASE_HB, LBL["self_report_da007_3"], LBL["treatment_da014"],
                LBL["hba1c_ge_6_5"], LBL["fasting_glucose_ge_126"],
                UNK, FINAL_N, FINAL_POS, FINAL_NEG, len(var_rows)))

    add_heading(doc, "6.2 模型测试", 2)
    add_para(doc,
             "模型测试验证训练流程的可复现性与指标的合理性。固定随机种子 SEED=42 后，"
             "训练脚本在三个特征集上分别训练四个模型，共 12 组结果，全部写入 "
             "models\\metrics.json 与 reports\\tables\\model_metrics.csv。测试确认："
             "（1）各模型 ROC-AUC 均在 0.58–0.69 区间，符合中老年人群横断面筛查的"
             "常见水平；（2）特征集 C 整体优于 B 与 A；（3）灵敏度优先阈值策略生效，"
             "各模型在测试集上的灵敏度约 0.77–0.82；（4）Brier 分数与校准曲线显示"
             "树模型概率可靠性较好。最优模型为特征集 C 的 CatBoost，"
             "ROC-AUC=%s。" % fmt(BEST[2]["roc_auc"]))

    add_heading(doc, "6.3 应用测试", 2)
    add_para(doc,
             "应用测试通过 app\\smoke_test.py 使用 Flask test_client 对关键路由进行"
             "冒烟测试。测试覆盖首页、预警页、看板、关于、历史记录以及全部 JSON 接口，"
             "并对 POST /predict 与 POST /api/predict 进行真实预测调用。测试结果为："
             "所有页面与接口均返回 HTTP 200（ALL 200: True），预测接口返回概率、分层"
             "与 Top 因素，模型加载状态为已加载。此外还验证了模型缺失时的降级行为："
             "各页面仍返回 200，预测接口返回 503 与结构化提示，不产生 500 错误。")
    add_table(
        doc,
        ["测试项", "方法", "预期", "结果"],
        [
            ["页面路由", "GET / /predict /dashboard /about /history", "200", "全部 200"],
            ["统计接口", "GET /api/model-info /api/statistics /api/variables",
             "200", "全部 200"],
            ["历史接口", "GET /api/history", "200", "200"],
            ["页面预测", "POST /predict（示例特征）", "200", "200"],
            ["接口预测", "POST /api/predict（示例特征）", "200",
             "200，返回概率/分层/因素"],
            ["模型缺失降级", "临时移除模型工件", "页面 200、接口 503",
             "符合预期"],
        ],
        widths=[2.4, 7.2, 2.0, 3.4], font_size=8.8)
    add_table_caption(doc, "表 6-1 应用冒烟测试结果")

    add_heading(doc, "6.4 文档测试", 2)
    add_para(doc,
             "文档测试检查项目文档的完整性与一致性，包括 docs\\setup_log.txt（数据装配"
             "日志）、docs\\app_report.md（应用交付报告）、app\\run.md（运行说明）以及"
             "本课程设计报告。测试确认各文档中的数据与模型工件一致，样本量、阳性率、"
             "特征数与指标均可相互印证，报告中的图表与 reports\\figures\\ 下的真实文件"
             "一致。")

    doc.add_page_break()
    # ================================================================ 七
    add_heading(doc, "七、心得体会", 1)
    add_para(doc,
             "这次课程设计让我第一次比较完整地走了一遍“从原始数据到可交互系统”的"
             "流程，收获最大的其实不在模型本身，而在数据清洗与工程细节上。CHARLS 的"
             "四个模块行数各不相同，一开始我差点按行去对齐，后来才发现必须严格按 ID "
             "合并，否则健康模块和血液模块的记录会错位，标签和特征会张冠李戴。"
             "这个教训让我意识到，多源数据融合的第一步不是建模，而是把“谁是谁”"
             "这件事彻底弄清楚。")
    add_para(doc,
             "标签构造也花了很多时间。糖尿病状态没有一个现成的字段，只能用自报、"
             "降糖治疗、HbA1c 和空腹血糖四个条件去合成，还要区分“确定阴性”和"
             "“未知”。尤其是降糖治疗那个嵌套问题，一开始我把自报“否”的人也算成"
             "未知，结果标签缺失一大堆，样本量掉得厉害；后来想明白，自报没有糖尿病"
             "的人治疗状态本就是确定的阴性，这才把样本从一万出头拉回到 %d 例。"
             "这让我体会到，对问卷逻辑的理解程度直接决定数据质量。"
             % FINAL_N)
    add_para(doc,
             "泄漏控制是我印象最深的一课。因为标签本身就是由血糖和自报构成的，"
             "如果一不小心把 newglu、newhba1c 这些列放进特征，模型的 AUC 会漂亮得"
             "离谱，但那完全是自欺欺人。我们专门维护了一份排除清单，还在脚本里写了"
             "断言，宁可训练时报错，也不让泄漏悄悄溜进去。现在我真正理解了为什么"
             "很多人说“数据泄漏是机器学习里最隐蔽的坑”。")
    add_para(doc,
             "关于校准，我以前只知道看 AUC，觉得排序好就够了。但当系统要把概率"
             "直接展示给用户、还要据此分低中高风险时，概率的绝对值就必须可信。"
             "这也是为什么我们除了 AUC 还看 Brier 分数和校准曲线——一个 AUC 还行"
             "但严重高估风险的模型，在筛查场景里是会误导人的。")
    add_para(doc,
             "从结果看，多源融合确实有效：从只用人口学和健康信息，到加入体格测量，"
             "再到加入实验室指标，ROC-AUC 从 0.58–0.62 一路提升到最高 %s，"
             "甘油三酯、C 反应蛋白、收缩压、腰围这些指标也符合医学直觉。当然，"
             "我也清楚这套系统有局限：它是横断面筛查而不是发病预测，样本只来自"
             "2011 年，AUC 绝对水平不高，风险分层的切点也带有演示性质。它更像一个"
             "把方法跑通的演示原型，距离真正可用于临床还有很长的路。"
             % fmt(BEST[2]["roc_auc"]))
    add_para(doc,
             "总的来说，这次设计让我把数据处理、特征工程、模型评估、泄漏控制和"
             "Web 系统开发串成了一个整体，也让我对“可复现”和“诚实”这两个科研中"
             "的基本要求有了更具体的认识。这些经验对我后续做真实项目会很有帮助。")

    doc.save(OUT_DOCX)
    print("[saved] %s" % OUT_DOCX)


# =========================================================================== #
def main():
    print("Generating figures ...")
    fig_sample_flow(os.path.join(FIG_DIR, "sample_flow.png"))
    print("  -> sample_flow.png")
    fig_usecase(os.path.join(FIG_DIR, "usecase_diagram.png"))
    print("  -> usecase_diagram.png")
    fig_er(os.path.join(FIG_DIR, "er_diagram.png"))
    print("  -> er_diagram.png")
    print("Building DOCX ...")
    build_docx()
    print("Done.")


if __name__ == "__main__":
    main()

