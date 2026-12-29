# Flask 演示系统交付报告 — 糖尿病预警演示系统

生成时间：2026-12-27  ·  范围：app\ + docs\（未触碰 src\ / data\ / models\ / reports\）

## 1. 创建的文件

| 文件 | 说明 |
| --- | --- |
| `app\app.py` | Flask 主程序：页面路由 + JSON API + 表单规格 + 启动引导 |
| `app\db.py` | SQLAlchemy 2.x + SQLite 持久层，建表/播种/查询 |
| `app\model_service.py` | 懒加载+缓存 joblib 模型、预测、SHAP/系数解释、风险分层 |
| `app\smoke_test.py` | test_client 冒烟测试脚本 |
| `app\run.md` | 运行说明 |
| `app\static\style.css` | 样式 |
| `app\templates\base.html` | 导航 + Bootstrap CDN + 页脚免责声明 |
| `app\templates\index.html` | 首页（项目介绍、任务边界） |
| `app\templates\predict.html` | 四组特征输入表单 + 载入示例 + BMI 自动计算 |
| `app\templates\result.html` | 预测结果（概率、分层、Top 因素） |
| `app\templates\dashboard.html` | 样本流程、类别分布、3集×模型指标表、图表、泄漏清单、变量字典 |
| `app\templates\history.html` | 历史记录表 + 清空按钮 |
| `app\templates\about.html` | 研究边界、免责声明、数据来源、技术栈 |
| `app\templates\login.html` / `admin.html` | 可选管理员登录与用户列表 |
| `app\app.db` | SQLite 数据库（首次启动自动创建） |
| `app\static\figures\` | 训练后图表自动复制目录 |

## 2. 数据库表（启动时自动创建）

- `prediction_record(id, created_at, input_json, prob, tier, top_factors_json, model_version)`
- `model_version(id, algo, roc_auc, pr_auc, brier, threshold, trained_at)` — 从 metrics.json 播种
- `variable_dict(id, var_name, label_cn, domain, unit, dtype, note)` — 从 variable_dictionary.csv 播种
- `user(id, username UNIQUE, pwd_hash, role)` — 默认 admin / admin123（werkzeug 哈希）

验证（本次运行）：prediction_record=4（含2条 demo 种子）、variable_dict=42、user=1（admin）。

## 3. test_client 冒烟测试结果

```
MODEL LOADED: True - logistic
OK  /                  -> 200
OK  /predict           -> 200
OK  /dashboard         -> 200
OK  /about             -> 200
OK  /history           -> 200
OK  /api/model-info    -> 200
OK  /api/variables     -> 200
OK  /api/statistics    -> 200
OK  /api/history       -> 200
POST /predict        -> 200
POST /api/predict    -> 200   (prob=0.4146, tier=高风险, top_factors=8)
ALL 200: True
```

实时服务器验证：`app\app.py` 后台启动，`GET /` 与 `GET /api/model-info` 均返回 200，随后停止。

## 4. 模型缺失时的降级验证

将模型目录指向不存在的路径后：`/`、`/predict`、`/dashboard`、`/about`、`/api/model-info` 均返回 200；
`/api/predict` 返回 503 `{error: model_not_ready, message: 模型尚未就绪，请先运行 src\train.py}`。
页面顶部显示友好提示，不产生 500。

## 5. 备注

- 模型服务支持 joblib 字典的多种键布局（pipeline/model/estimator、feature_columns/features、threshold、algo/model_name）。
- 若 best_model.joblib 不存在，则按 metrics.json 的 ROC-AUC 自动选择最佳 `*.joblib`（优先特征集 C）。
- 风险分层默认 low<0.05、0.05–0.15 中、≥0.15 高；若模型阈值在合理范围内则用其作为高风险切点（本次为 0.15）。
