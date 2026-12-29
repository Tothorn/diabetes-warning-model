# -*- coding: utf-8 -*-
"""SQLite persistence layer for the 糖尿病预警演示系统 Flask demo.

Uses SQLAlchemy 2.x (declarative) against a local SQLite file (app/app.db).
Tables are created on startup; a few reference tables are seeded from the
model artifacts produced by src/train.py when they are available.
"""
import csv
import json
import os
from datetime import datetime

from sqlalchemy import (Column, Float, Integer, String, Text, create_engine,
                        delete, func, select)
from sqlalchemy.orm import declarative_base, sessionmaker
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DB_PATH = os.path.join(BASE_DIR, "app.db")
DB_URL = "sqlite:///" + DB_PATH.replace("\\", "/")

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
TABLES_DIR = os.path.join(PROJECT_ROOT, "reports", "tables")

Base = declarative_base()


class PredictionRecord(Base):
    __tablename__ = "prediction_record"
    id = Column(Integer, primary_key=True)
    created_at = Column(String)
    input_json = Column(Text)
    prob = Column(Float)
    tier = Column(String)
    top_factors_json = Column(Text)
    model_version = Column(String)


class ModelVersion(Base):
    __tablename__ = "model_version"
    id = Column(Integer, primary_key=True)
    algo = Column(String)
    roc_auc = Column(Float)
    pr_auc = Column(Float)
    brier = Column(Float)
    threshold = Column(Float)
    trained_at = Column(String)


class VariableDict(Base):
    __tablename__ = "variable_dict"
    id = Column(Integer, primary_key=True)
    var_name = Column(String)
    label_cn = Column(String)
    domain = Column(String)
    unit = Column(String)
    dtype = Column(String)
    note = Column(String)


class User(Base):
    __tablename__ = "user"
    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True)
    pwd_hash = Column(String)
    role = Column(String)


engine = create_engine(DB_URL, future=True,
                       connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, future=True, expire_on_commit=False)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _read_variable_csv():
    """Return a list of dict rows from the variable dictionary CSV."""
    candidates = [
        os.path.join(PROCESSED_DIR, "variable_dictionary.csv"),
        os.path.join(TABLES_DIR, "variable_dictionary.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8-sig", newline="") as fh:
                    return list(csv.DictReader(fh))
            except Exception:
                continue
    return []


# --------------------------------------------------------------------------- #
# schema + seed
# --------------------------------------------------------------------------- #
def init_db(app=None, seed_demo=True):
    """Create all tables if missing and seed reference data once."""
    Base.metadata.create_all(engine)
    with SessionLocal() as s:
        _seed_model_versions(s)
        _seed_variable_dict(s)
        _seed_admin(s)
        if seed_demo:
            _seed_demo_predictions(s)
        s.commit()


def _seed_model_versions(session):
    """Populate model_version from models/metrics.json (if present)."""
    if session.scalar(select(func.count()).select_from(ModelVersion)):
        return
    metrics = _read_json(os.path.join(MODELS_DIR, "metrics.json"))
    if not metrics:
        return
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    trained_at = _now_str()
    try:
        trained_at = datetime.fromtimestamp(
            os.path.getmtime(metrics_path)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        pass
    rows = []
    for set_name, models in metrics.items():
        if not isinstance(models, dict):
            continue
        for model_name, m in models.items():
            if not isinstance(m, dict):
                continue
            rows.append(ModelVersion(
                algo="%s|%s" % (set_name, model_name),
                roc_auc=_f(m.get("roc_auc")),
                pr_auc=_f(m.get("pr_auc")),
                brier=_f(m.get("brier")),
                threshold=_f(m.get("threshold")),
                trained_at=trained_at,
            ))
    if rows:
        session.add_all(rows)


def _seed_variable_dict(session):
    if session.scalar(select(func.count()).select_from(VariableDict)):
        return
    rows = []
    for r in _read_variable_csv():
        note_bits = []
        if r.get("missing_pct"):
            note_bits.append("missing=%s%%" % r["missing_pct"])
        rows.append(VariableDict(
            var_name=r.get("var_name", ""),
            label_cn=r.get("label_cn", ""),
            domain=r.get("domain", ""),
            unit=r.get("unit", ""),
            dtype=r.get("dtype", ""),
            note="; ".join(note_bits),
        ))
    if rows:
        session.add_all(rows)


def _seed_admin(session):
    if session.scalar(select(func.count()).select_from(User)):
        return
    session.add(User(username="admin",
                     pwd_hash=generate_password_hash("admin123"),
                     role="admin"))


def _seed_demo_predictions(session):
    """Two demo rows so /history isn't empty, only if model is loadable."""
    if session.scalar(select(func.count()).select_from(PredictionRecord)):
        return
    artifact_ready = os.path.exists(
        os.path.join(MODELS_DIR, "best_model.joblib")) or any(
        f.endswith(".joblib") for f in _safe_listdir(MODELS_DIR))
    if not artifact_ready:
        return
    demos = [
        (0.062, "中风险", {"age": 58, "gender": 1, "bmi": 24.9,
                          "sbp_mean": 138, "htn": 1, "smoke_status": 2}),
        (0.021, "低风险", {"age": 46, "gender": 2, "bmi": 22.1,
                          "sbp_mean": 118, "htn": 0, "smoke_status": 0}),
    ]
    for prob, tier, payload in demos:
        session.add(PredictionRecord(
            created_at=_now_str(),
            input_json=json.dumps(payload, ensure_ascii=False),
            prob=prob, tier=tier,
            top_factors_json=json.dumps([], ensure_ascii=False),
            model_version="demo-seed",
        ))


def _safe_listdir(path):
    try:
        return os.listdir(path)
    except Exception:
        return []


def _f(v):
    try:
        return float(v)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# query helpers used by the routes
# --------------------------------------------------------------------------- #
def add_prediction(input_dict, prob, tier, top_factors, model_version):
    with SessionLocal() as s:
        rec = PredictionRecord(
            created_at=_now_str(),
            input_json=json.dumps(input_dict, ensure_ascii=False),
            prob=float(prob), tier=tier,
            top_factors_json=json.dumps(top_factors, ensure_ascii=False),
            model_version=model_version or "",
        )
        s.add(rec)
        s.commit()
        return rec.id


def list_predictions(limit=None, newest_first=True):
    with SessionLocal() as s:
        stmt = select(PredictionRecord)
        stmt = stmt.order_by(PredictionRecord.id.desc() if newest_first
                             else PredictionRecord.id.asc())
        if limit:
            stmt = stmt.limit(limit)
        return [_rec_dict(r) for r in s.scalars(stmt).all()]


def clear_predictions():
    with SessionLocal() as s:
        n = s.scalar(select(func.count()).select_from(PredictionRecord)) or 0
        s.execute(delete(PredictionRecord))
        s.commit()
        return int(n)


def _rec_dict(r):
    return {
        "id": r.id,
        "created_at": r.created_at,
        "input_json": r.input_json,
        "prob": r.prob,
        "tier": r.tier,
        "top_factors_json": r.top_factors_json,
        "model_version": r.model_version,
    }


def list_model_versions():
    with SessionLocal() as s:
        rows = s.scalars(select(ModelVersion)
                         .order_by(ModelVersion.roc_auc.desc())).all()
        return [{"id": r.id, "algo": r.algo, "roc_auc": r.roc_auc,
                 "pr_auc": r.pr_auc, "brier": r.brier,
                 "threshold": r.threshold, "trained_at": r.trained_at}
                for r in rows]


def list_variables(domain=None):
    with SessionLocal() as s:
        stmt = select(VariableDict)
        if domain:
            stmt = stmt.where(VariableDict.domain == domain)
        rows = s.scalars(stmt).all()
        return [{"id": r.id, "var_name": r.var_name, "label_cn": r.label_cn,
                 "domain": r.domain, "unit": r.unit, "dtype": r.dtype,
                 "note": r.note} for r in rows]


def variable_label_map():
    """var_name -> Chinese label (falls back to the raw name)."""
    out = {}
    for r in list_variables():
        out[r["var_name"]] = r["label_cn"] or r["var_name"]
    return out


def list_users():
    with SessionLocal() as s:
        return [{"id": r.id, "username": r.username, "role": r.role}
                for r in s.scalars(select(User)).all()]


def verify_user(username, password):
    with SessionLocal() as s:
        u = s.scalar(select(User).where(User.username == username))
        if u and check_password_hash(u.pwd_hash, password):
            return {"id": u.id, "username": u.username, "role": u.role}
    return None
