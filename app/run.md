# 糖尿病预警演示系统 — 运行说明

## 环境
- Python 虚拟环境：`D:\论文\课程设计\.venv`

## 启动
在 PowerShell 中执行：

```powershell
D:\论文\课程设计\.venv\Scripts\python.exe D:\论文\课程设计\app\app.py
```

然后打开浏览器访问：

```
http://127.0.0.1:5000
```

## 说明
- 首次启动会自动创建 SQLite 数据库 `app\app.db` 及所需表：`prediction_record`、`model_version`、`variable_dict`、`user`。
- 若 `models\best_model.joblib` 尚未生成（src\train.py 仍在训练），系统会自动降级：所有页面仍可访问，预测页会提示“模型尚未就绪，请先运行 src\train.py”。
- 训练完成后重新启动即可使用预测、SHAP 解释与图表展示。
- 默认演示账号：admin / admin123（仅用于本地演示）。

## 页面
| 路径 | 说明 |
| --- | --- |
| `/` | 首页（项目介绍、任务边界） |
| `/predict` | 风险预警表单（四组特征） |
| `/dashboard` | 数据与模型（样本流程、指标表、图表、泄漏清单） |
| `/history` | 历史预测记录（可清空） |
| `/about` | 研究边界、免责声明、数据来源、技术栈 |
| `/login`, `/admin` | 可选的管理员登录与用户列表 |

## JSON API
- `POST /api/predict`  body: {feature: value, ...}
- `GET /api/model-info`
- `GET /api/statistics`
- `GET /api/history`
- `GET /api/variables`
