# -*- coding: utf-8 -*-
"""Generate 《综合课程设计》项目验收问答记录.docx (Question 2 answer:
a 教师提问–学生回答 (Q&A) record) for the 糖尿病预警模型 course design.

Run:  .venv/Scripts/python.exe docs/make_qa.py

Output (only this docx):
  项目验收问答记录.docx
Styling helpers are copied from docs/make_report.py so the look matches.
"""
import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT_DOCX = os.path.join(ROOT, "项目验收问答记录.docx")

BODY_CN = "宋体"
HEAD_CN = "黑体"
EN_FONT = "Times New Roman"


# --------------------------------------------------------------------------- #
# styling helpers (copied from docs/make_report.py)
# --------------------------------------------------------------------------- #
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


def add_qa(doc, idx, question, answers):
    """One Q&A group: 问题行 (黑体12pt加粗无缩进) + 答案段 (宋体12pt首行缩进)."""
    q = doc.add_paragraph()
    q.paragraph_format.first_line_indent = Pt(0)
    q.paragraph_format.line_spacing = 1.5
    q.paragraph_format.space_before = Pt(4)
    q.paragraph_format.space_after = Pt(2)
    qr = q.add_run("问题%d（教师）：%s" % (idx, question))
    set_run_font(qr, cn=HEAD_CN, size=12, bold=True)
    for i, ans in enumerate(answers):
        a = doc.add_paragraph()
        a.paragraph_format.line_spacing = 1.5
        a.paragraph_format.space_after = Pt(2)
        set_first_line_chars(a, 200)
        label = "回答：" if i == 0 else ""
        run = a.add_run(label + ans)
        set_run_font(run, cn=BODY_CN, size=12, bold=False)


# --------------------------------------------------------------------------- #
# content
# --------------------------------------------------------------------------- #
QA = [
    # 选题与需求
    ("本课程设计的题目和交付物是什么？为什么选择糖尿病作为研究对象？",
     ["题目是《基于多源数据融合的糖尿病预警模型研究》。交付物包括三部分：一是可复现的建模管线（从原始数据到最终模型，一条命令即可重跑）；"
      "二是基于 Flask + SQLite 的网页演示系统，供教师现场录入指标并查看风险预警结果；三是配套的课程设计报告。",
      "选择糖尿病，一是因为它在我国患病率高、早期症状隐匿，属于典型的“可干预但容易被漏掉”的慢性病，筛查价值高；"
      "二是 CHARLS 2011 提供了人口学、健康问卷、体格和血液等多模块的个体级数据，天然契合“多源数据融合”这一主题，能体现数据装配、标签构造和泄漏控制等工程难点。"]),

    ("你这个模型是做什么用的？是诊断还是筛查？",
     ["定位是横断面筛查（risk screening），不是临床诊断。它输出的是个体在当前调查时点“是否可能已经患有糖尿病”的风险概率，"
      "用来提示是否需要进一步做血糖检测和就医确认，不替代医生的诊断结论。",
      "因此在指标选择上，我优先考虑在基层或体检场景容易获得的变量，并采用“灵敏度优先”的阈值策略，尽量减少漏筛。"]),

    ("系统有哪些页面和功能？主要面向什么用户？",
     ["系统包含六个页面：首页、风险预警、预测结果、数据看板、历史记录和关于。首页介绍项目背景与使用方法；"
      "风险预警页提供指标录入表单；预测结果页展示风险概率、阈值判断和主要驱动因素；数据看板展示样本构成与模型指标；"
      "历史记录页按时间列出已保存的预测；关于页说明模型版本与免责声明。",
      "后端提供 JSON API，并用 SQLite 保存四张表：prediction_record（预测记录）、model_version（模型版本）、"
      "variable_dict（变量字典）和 user（用户）。主要面向需要做糖尿病风险初筛的基层医务人员、体检场景和课程演示。"]),

    # 数据与标签
    ("你用了哪些数据？不同模块是怎么对齐的？",
     ["数据来自 CHARLS 2011，使用了四个模块：人口学、健康问卷、体格测量和血液检测。",
      "对齐的关键是居民个体标识，四个模块都带有一个 11 位的个体 ID，我用它在个体层面做内连接。"
      "四模块取交集后为 10131 例；而标签构造需要健康问卷和血液两个模块同时存在，这个“分析基”是 11808 例。"]),

    ("样本量最后是多少？阳性率多少？",
     ["在分析基上排除标签未知的 596 例后，最终分析样本 N=11212，其中阳性 1783 例，占 15.9%，阴性 9429 例。"]),

    ("阳性标签是怎么定义的？会不会有漏标？",
     ["阳性采用“任一满足即判正”的四条规则：自报糖尿病（da007_3_==1）、正在接受降糖治疗（da014s1/s2/s3 任一为是）、"
      "HbA1c≥6.5%，或者“空腹且血糖≥126mg/dL”。这四条规则各覆盖 680、478、560 和 1334 例，取并集后即 1783 例阳性。",
      "这种复合标签比只看自报更稳健，可以减少“已患病但未自报”造成的漏标。不过它仍然是基于单次检测和自报，"
      "存在误分类，这也是模型指标中等的原因之一，我在报告和创新性/局限部分都如实说明了。"]),

    ("为什么要排除那 596 例？",
     ["这 596 例缺少构造标签所需的关键信息，比如没有血液检测结果，或关键项目缺失，无法判断其阳性/阴性，"
      "如果强行保留并当作阴性会引入系统性偏倚，所以按“标签未知”显式排除，并在报告里给出了排除数量。"]),

    # 泄漏与严谨性
    ("“数据泄漏”在这个项目里指什么？你是怎么控制的？",
     ["数据泄漏指的是把与标签定义直接相关的信息当作输入特征，从而在测试集上得到虚高的指标。"
      "本项目里最典型的就是 HbA1c 和空腹血糖，它们本身就是阳性定义的一部分，如果用它们当特征，模型就等于在“抄答案”。",
      "我的控制做法是硬性排除以下变量：newhba1c、newglu、qc1_va003、da007_3_、da009_* 以及所有 da014*。"
      "我用一个显式的泄漏变量清单（leakage_list）在特征装配阶段过滤，保证三组特征集都不含这些字段，并可在报告里逐项核对。"]),

    ("三组特征集 A、B、C 有什么区别？",
     ["特征集采用由窄到宽的分层设计：A 集 22 个变量，只有人口学和健康行为信息；"
      "B 集 28 个变量，在 A 的基础上加入体格测量（如血压、腰围、身高体重）；"
      "C 集为全量特征，在 B 的基础上再加入非标签相关的实验室指标（如甘油三酯、C 反应蛋白、HDL 等）。",
      "这样设计可以清楚回答“多加一类数据到底带来多少增益”，也让特征集之间的对比成为报告的一个分析点。"]),

    ("怎么保证结果是可复现的？",
     ["整个管线是脚本化、可复现的：数据装配、标签构造、特征工程、模型训练和评估都由固定脚本按固定随机种子执行，"
      "运行一条命令即可从原始数据得到最终模型和指标文件；变量字典、泄漏清单、样本筛选流程都落盘保存，便于逐项核对。"
      "系统运行时也读取固定的模型版本文件，保证演示结果与报告指标一致。"]),

    # 算法与结果
    ("你用了哪些模型？最后哪个最好？",
     ["我对比了四类模型：逻辑回归、随机森林、HistGradientBoosting 和 CatBoost，并在 A、B、C 三组特征上分别评估。",
      "最优组合是特征集 C + CatBoost：ROC-AUC 0.689，PR-AUC 0.317，Brier 分数 0.125。"
      "梯度提升类模型在这份数据上整体优于逻辑回归，说明变量间存在非线性与交互效应。"]),

    ("指标看起来不算高，你如何解释？分类阈值怎么选？",
     ["ROC-AUC 0.689 属于中等水平，原因是横断面、单次检测的标签存在误分类，且样本阳性率只有 15.9%，"
      "而特征又以常规体检变量为主。我认为它作为筛查提示是合理的，但不能当成高精度诊断工具。",
      "阈值上我采用“灵敏度优先”策略：先把灵敏度约束在 0.80 以上，再在此前提下最大化特异度。"
      "最终混淆矩阵为 tn=831、fp=1055、fn=74、tp=283，对应灵敏度 0.793、特异度 0.441、PPV 0.212、NPV 0.918。"
      "也就是尽量少漏掉真正的高风险个体，代价是会有较多假阳性，需要后续确认。"]),

    ("模型主要看哪些指标？做过可解释性分析吗？",
     ["做过。我用 SHAP 分析主要驱动因素，排名靠前的依次是甘油三酯（newtg）、C 反应蛋白（newcrp）、"
      "平均收缩压（sbp_mean）、腰围（waist_cm）和 HDL（newhdl）。",
      "这些变量与代谢综合征和糖尿病风险在医学上是一致的，说明模型学到的是有意义的信号，而不是噪声；"
      "预测结果页也会把主要驱动因素展示给使用者，提升可解释性。"]),

    # 系统与工程
    ("网页系统是怎么实现的？怎么运行？",
     ["后端用 Flask 提供页面路由和 JSON API，数据持久化用 SQLite，前端是配套的 HTML 模板和表单。"
      "运行方式是：在本项目目录下执行 .venv\\Scripts\\python.exe app\\app.py，然后浏览器打开 http://127.0.0.1:5000 即可访问。"]),

    ("数据库里存了哪些数据？预测历史是怎么保存的？",
     ["SQLite 里有四张表：prediction_record 保存每次预测的输入、概率、阈值判断和时间；"
      "model_version 记录模型版本及其指标；variable_dict 保存变量字典；user 保存用户信息。",
      "每次在风险预警页提交后，系统会把输入特征、输出概率、是否超过阈值和模型版本一起写入 prediction_record，"
      "历史记录页按时间倒序展示，便于回看和对比。"]),

    # 应用与局限
    ("这个系统有哪些局限？如果继续做可以怎么改进？",
     ["局限主要有四点：第一，数据是横断面、单一调查（CHARLS 2011），只能做关联性筛查，不能做时间上的因果推断；"
      "第二，没有外部数据做外部验证，泛化性未知；第三，标签依赖单次检测和自报，存在误分类；第四，模型 AUC 属于中等水平。",
      "改进方向包括：引入多期随访数据做时序建模和外部验证；补充更丰富的生化指标和生活方式变量；"
      "用重采样或代价敏感学习进一步优化阈值；以及在更大样本上重新校准概率输出。"]),
]


def build():
    doc = Document()
    style_doc(doc)

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.17)
    sec.right_margin = Cm(3.17)

    # 顶部标题
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.first_line_indent = Pt(0)
    title.paragraph_format.space_after = Pt(4)
    tr = title.add_run("《综合课程设计》项目验收问答记录")
    set_run_font(tr, cn=HEAD_CN, size=16, bold=True)

    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    info.paragraph_format.first_line_indent = Pt(0)
    info.paragraph_format.space_after = Pt(6)
    ir = info.add_run("姓名：黄江展    学号：2330502113    班级：计科231    指导教师：周苏娟")
    set_run_font(ir, cn=BODY_CN, size=12)

    # 一、项目概述
    add_heading(doc, "一、项目概述", 1)
    add_para(doc, "本课程设计题目为《基于多源数据融合的糖尿病预警模型研究》，以 CHARLS 2011 横断面数据为基础，"
                  "融合人口学、健康问卷、体格测量和血液检测四个模块，构建糖尿病风险预警模型，并配套开发网页演示系统。"
                  "交付物包括：可复现的建模管线、Flask + SQLite 网页演示系统，以及课程设计报告。")
    add_para(doc, "数据方面，四个模块通过 11 位个体 ID 对齐，四模块交集为 10131 例，标签分析基（健康∩血液）为 11808 例。"
                  "阳性标签采用复合规则：自报糖尿病、降糖治疗、HbA1c≥6.5%，或空腹且血糖≥126mg/dL，四条规则覆盖 680、478、560 和 1334 例，"
                  "取并集并排除 596 例标签未知后，最终 N=11212（阳性 1783 例，占 15.9%）。")
    add_para(doc, "建模方面，特征集分为 A（22，人口学+健康行为）、B（28，A+体格）和 C（全量，B+非标签实验室）三组，"
                  "对比逻辑回归、随机森林、HistGradientBoosting 和 CatBoost 四类模型。最优组合为 C + CatBoost："
                  "ROC-AUC 0.689、PR-AUC 0.317、Brier 0.125；阈值采用灵敏度优先策略，混淆矩阵 tn=831、fp=1055、fn=74、tp=283，"
                  "对应灵敏度 0.793、特异度 0.441、PPV 0.212、NPV 0.918。SHAP 显示主要驱动因素为甘油三酯、C 反应蛋白、"
                  "平均收缩压、腰围和 HDL。系统包含首页、风险预警、预测结果、数据看板、历史记录和关于六个页面，提供 JSON API，"
                  "SQLite 保存预测记录、模型版本、变量字典和用户信息。")

    # 二、问答
    add_heading(doc, "二、教师提问与学生回答", 1)
    for i, (q, a) in enumerate(QA, 1):
        add_qa(doc, i, q, a)

    # 三、运行与上传
    add_heading(doc, "三、系统运行与代码上传说明", 1)
    add_para(doc, "环境准备：安装 Python 3 后，在项目根目录创建虚拟环境，并安装依赖（Flask、python-docx、"
                  "scikit-learn、catboost、shap 等）。本项目现成环境为 .venv，可直接使用。")
    add_para(doc, "运行系统：在本项目根目录执行 .venv\\Scripts\\python.exe app\\app.py，"
                  "然后在浏览器打开 http://127.0.0.1:5000 访问系统，按“风险预警 → 预测结果 → 历史记录”顺序体验。", indent=True)
    add_para(doc, "重跑模型：执行建模管线脚本即可从原始数据重新产出特征集、模型文件和指标，保证结果可复现。")
    add_para(doc, "打包与上传：将项目根目录整体打包（排除 .venv 等临时目录）得到压缩包，"
                  "上传时应包含 app/（网页系统）、src/（建模代码）、models/（模型文件）、data/（数据与变量字典）、"
                  "docs/（说明与脚本）、报告文档及本问答记录，确保评委可在本地还原环境并运行。")

    doc.save(OUT_DOCX)
    return OUT_DOCX


if __name__ == "__main__":
    out = build()
    print("saved:", out)
