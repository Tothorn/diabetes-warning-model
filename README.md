# 基于多源数据融合的糖尿病预警模型研究

> 课程设计项目：基于 **CHARLS 2011**（中国健康与养老追踪调查）横断面数据，
> 融合人口学、健康状况、体测与血液生化等多源信息，构建糖尿病风险预警模型，
> 并提供 **Flask + SQLite** 网页演示系统。

---

## 1. 项目简介

本项目以“**多源数据融合**”为主线，完成从原始数据到可交互演示系统的完整链路：

- **数据管线（src/）**：读取 CHARLS 2011 的四个模块（人口学 demographic / 健康状况 health /
  生物标志物 biomarker / 血液 blood），构建无泄漏（leakage-free）特征表，按多分量规则
  构造参照标签 y，对体测与化验指标做保守的合理性清洗，并输出分析数据集与变量字典。
- **模型（models/）**：在三个特征子集上训练多类模型（Logistic / HistGradientBoosting /
  CatBoost / RandomForest），进行交叉验证、阈值选择、ROC/PR/校准曲线、DCA 决策曲线与 SHAP 解释。
- **网页系统（app/）**：Flask + SQLite 实现的演示站点，包含首页、预测、结果、历史、
  模型对比、变量字典、关于/登录等页面，并展示 SHAP 等重要图表。
- **报告（docs/ 与 *.docx）**：算法报告、应用报告与最终课程设计文档。

> ⚠️ **注意：本模型为“横断面风险筛查”工具，仅用于研究与教学演示，不能作为临床诊断依据。**
> 详见文末[免责声明](#8-免责声明)。

---

## 2. 项目结构

```
课程设计/
├── .gitignore                 # Git 忽略规则（见第 6 节说明）
├── README.md                  # 本文件
├── requirements.txt           # 依赖清单（pip freeze 导出）
├── 启动服务器.bat              # 一键启动演示服务器（Windows）
├── 启动服务器.ps1              # 一键启动演示服务器（PowerShell）
├── 综合课程设计.docx            # 课程设计最终文档
├── 课程设计项目报告(算法类).docx  # 算法类报告
├── 项目验收问答记录.docx         # 验收问答记录
│
├── src/                       # 数据管线与训练代码
│   ├── build_dataset.py       # 构建分析数据集（清洗 + 标签 + 特征表）
│   ├── train.py               # 模型训练 / 评估 / 解释 / 出图
│   ├── audit_variables.py     # 变量审计
│   ├── verify_data.py         # 数据校验
│   └── write_setup_log.py     # 环境与运行日志
│
├── data/
│   ├── raw/                   # ⚠️ CHARLS 原始数据（未纳入版本库，见第 6 节）
│   └── processed/
│       ├── analysis_dataset.csv        # ⚠️ 个体级分析数据集（未纳入版本库）
│       ├── variable_dictionary.csv     # 变量字典（已纳入）
│       └── sample_flow.json            # 样本流程图数据（已纳入）
│
├── models/                    # 模型与评估产物
│   ├── A/B/C_logistic.joblib       # 逻辑回归（小，已纳入）
│   ├── A/B/C_histgb.joblib          # 直方图梯度提升（已纳入）
│   ├── A/B/C_catboost.joblib        # CatBoost（已纳入）
│   ├── A/B/C_randomforest.joblib    # 随机森林（大，未纳入，需重新训练）
│   ├── metrics.json / features.json / leakage_list.json
│   └── test_predictions_*.csv
│
├── app/                       # Flask 演示系统
│   ├── app.py                 # 应用入口（路由）
│   ├── db.py                  # SQLAlchemy + SQLite 持久层
│   ├── model_service.py       # 模型加载与在线预测
│   ├── smoke_test.py          # 冒烟测试
│   ├── templates/             # 页面模板
│   └── static/                # 样式与图表
│
├── docs/                      # 报告与生成脚本
│   ├── make_report.py / make_algo_report.py / make_qa.py / shot.py
│   ├── app_report.md
│   └── figures/ tables/
│
└── reports/                   # 生成的图表与表格
    ├── figures/
    └── tables/
```

---

## 3. 环境准备

要求：**Python 3.11**（本项目在 3.11.3 上开发/测试）。

```powershell
# 1) 创建虚拟环境
python -m venv .venv

# 2) 安装依赖
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 4. 运行方法

### 4.1 重建数据与模型

> 由于数据使用协议与体积限制，**原始数据与三个大模型未随仓库提供**，
> 需要先获取原始数据（见第 6 节），再运行下面的脚本重新生成。

```powershell
.venv\Scripts\python.exe src\build_dataset.py   # 生成 data/processed 下的分析数据集
.venv\Scripts\python.exe src\train.py           # 训练模型，生成 models/ 下的 *.joblib 与报告
```

### 4.2 启动网页系统

方式一：双击 `启动服务器.bat`（Windows 一键启动）。

方式二：命令行启动：

```powershell
.venv\Scripts\python.exe app\app.py
```

然后在浏览器中打开：<http://127.0.0.1:5000>

> 首次运行会自动创建本地 SQLite 数据库 `app/app.db` 并初始化演示账号
> （默认管理员账号 `admin` / 密码 `admin123`，仅用于本地演示）。
> 若模型文件缺失，页面仍可正常浏览，预测页会提示“模型尚未就绪”。

---

## 5. 数据说明

- 本项目使用的原始数据来自 **CHARLS（中国健康与养老追踪调查）2011 年**的四个模块。
- **数据许可**：CHARLS 数据受其《数据使用协议》约束，仅限申请人在约定范围内使用，
  **不得向第三方传播、再分发或公开上传**。
- 因此，本仓库**不提供** `data/raw/` 下的原始 `.dta` 文件；
  如需复现，请**自行向 CHARLS 官方申请**数据使用权限，获批后将文件放入 `data/raw/`，
  再按第 4.1 节重建数据与模型。

---

## 6. 版本库未包含的内容（.gitignore 说明）

为保证合规与可推送，以下内容被 `.gitignore` 排除：

| 排除项 | 原因 |
| --- | --- |
| `data/raw/`（CHARLS `.dta`） | 受 CHARLS 数据使用协议约束，禁止公开 |
| `data/processed/analysis_dataset.csv` | 个体级健康数据，涉隐私与协议约束 |
| `models/A,B,C_randomforest.joblib` | 单文件 > 77MB，超过 GitHub 100MB 上限，且大二进制不宜入库 |
| `.venv/` | 虚拟环境，体积大且与平台相关 |
| `代码/`、`*.zip`（含 `代码.zip`） | 项目重复副本与压缩包，体积大 |
| `app/app.db`、`*.db` | 本地 SQLite 运行时数据（含预测历史） |
| `__pycache__/`、`*.pyc` | Python 编译缓存 |
| `docs/*.log`、`.DS_Store`、`Thumbs.db` 等 | 日志与系统临时文件 |

> 已保留的小文件：`models/*_logistic.joblib`（约 7KB）、`*_histgb.joblib`（约 400KB）、
> `*_catboost.joblib`（约 350KB），以及 `data/processed/` 下的变量字典与样本流程图。
> 被排除的大模型可通过 `python src/train.py` 由数据重新训练得到。

---

## 7. 主要技术栈

Python 3.11 · pandas / numpy · scikit-learn · CatBoost · imbalanced-learn ·
SHAP · matplotlib · statsmodels · Flask · SQLAlchemy · SQLite · pyreadstat

---

## 8. 免责声明

1. 本项目使用的标签与特征均来自**横断面（单时点）调查数据**，模型输出为**风险筛查提示**，
   **并非临床诊断**，不能用于任何医疗决策。
2. 模型性能受数据来源、样本构成与变量可得性限制，**不保证**在其他人群或场景下同样有效。
3. 本项目仅用于**课程设计、学习与学术研究**，请勿用于商业用途或真实临床场景。
4. 使用 CHARLS 数据须遵守其数据使用协议，使用者应自行承担相应合规责任。
