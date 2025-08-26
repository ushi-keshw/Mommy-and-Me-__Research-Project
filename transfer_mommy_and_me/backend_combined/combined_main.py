# combined_main.py

from typing import List, Optional, Dict, Any
from datetime import date, timedelta
import os
import uuid

from fastapi.concurrency import asynccontextmanager
import predict as risk_predict

import numpy as np
import pandas as pd
import qrcode
import requests
from fastapi import FastAPI, Depends, HTTPException, Query, APIRouter, Path, status
from sklearn.linear_model import LinearRegression
from sqlalchemy.orm import Session
from sqlalchemy import UUID, func, text, or_,and_
from sqlalchemy import select
from models import BabyWeight, Hospital
import json
import httpx
import ollama
from schemas import RiskPredictIn, RiskPredictOut
import predict as risk_predict  

import models, schemas
from database import engine, SessionLocal, get_db
from ai_utils import get_weight_status
from fastapi.responses import HTMLResponse
from html import escape
from typing import Optional
from fastapi import Header
from pydantic import BaseModel, EmailStr, Field
from models import PregnantMother, Hospital
from schemas import MotherSignupIn, PregnantMotherOut,MotherLoginIn, TokenOut
import ai_utils as auth_utils
from models import MotherRiskEvent
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
bearer_scheme = HTTPBearer()  # shows the top box in Swagger
from datetime import timedelta
from sqlalchemy import select, and_, func
from models import MaternalVaccination, MaternalVaccineCatalog, Pregnancy, PregnantMother
from schemas import (
    PregnancyStartIn, PregnancyOut,
    MaternalVaccinationCreate, MaternalVaccinationOut,
    TTStatusOut,
)
from uuid import UUID as UUID_t
import inspect
print("create_access_token signature ->", inspect.signature(auth_utils.create_access_token))

# --- Helpers ---
def _get_or_create_active_pregnancy(db: Session, mother_id):
    # FIX: use status column instead of non-existent is_active
    preg = db.execute(
        select(Pregnancy).where(and_(Pregnancy.mother_id == mother_id, Pregnancy.status == "active"))
    ).scalar_one_or_none()
    if preg:
        return preg
    # create minimal record (no LMP/EDD)
    preg = Pregnancy(id=uuid.uuid4(), mother_id=mother_id, status="active")
    db.add(preg); db.commit(); db.refresh(preg)
    return preg

def _tt_status(db: Session, mother_id, pregnancy_id=None):
    q_all = select(MaternalVaccination).where(
        and_(MaternalVaccination.mother_id == mother_id, MaternalVaccination.vaccine_code == "TT")
    )
    all_tt = db.execute(q_all).scalars().all()
    lifetime_tt = sum(1 for r in all_tt if r.dose_label.upper().startswith("TT"))

    this_preg_tt = 0
    last_tt1_date = None
    if pregnancy_id:
        q_preg = select(MaternalVaccination).where(
            and_(
                MaternalVaccination.mother_id == mother_id,
                MaternalVaccination.pregnancy_id == pregnancy_id,
                MaternalVaccination.vaccine_code == "TT",
            )
        )
        preg_tt = db.execute(q_preg).scalars().all()
        this_preg_tt = sum(1 for r in preg_tt if r.dose_label.upper().startswith("TT"))
        # find TT1 date in this pregnancy
        for r in preg_tt:
            if r.dose_label.upper() == "TT1":
                last_tt1_date = r.given_date

    # Recommendation
    recommended_next = None
    tt2_earliest = None
    if lifetime_tt >= 5:
        recommended_next = "Protected (≥5 lifetime TT doses)"
    else:
        if this_preg_tt == 0:
            recommended_next = "TT1 (after 12 weeks GA)"
        elif this_preg_tt == 1:
            recommended_next = "TT2"
            if last_tt1_date:
                tt2_earliest = last_tt1_date + timedelta(days=42)  # 6 weeks
        else:
            # 2+ in this pregnancy, but lifetime < 5 (rare if counting per-pregnancy only)
            recommended_next = "Future pregnancy boosters until lifetime total reaches 5"

    return lifetime_tt, this_preg_tt, last_tt1_date, tt2_earliest, recommended_next

def get_current_mother(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> PregnantMother:
    token = credentials.credentials  # raw JWT from Swagger “Authorize”
    try:
        payload = auth_utils.decode_token(token)
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    if payload.get("role") != "mother":
        raise HTTPException(status_code=403, detail="Invalid role")

    mom_id = payload.get("sub")
    mom = db.execute(select(PregnantMother).where(PregnantMother.id == mom_id)).scalar_one_or_none()
    if not mom:
        raise HTTPException(status_code=401, detail="User not found")
    return mom

# ↓↓↓ NEW IMPORTS FOR AUTH/JWT (added; everything else unchanged) ↓↓↓
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials, OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from datetime import datetime
from suggestions import router as suggestions_router
from advice import router as advice_router
from suggestions import SuggestRequest, suggest

# ↑↑↑ NEW IMPORTS FOR AUTH/JWT ↑↑↑
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/mothers/login")

class ParentSignupPayload(BaseModel):
    parent: schemas.ParentCreate   # password will come from parent.password


class ParentLoginIn(BaseModel):
    email: EmailStr
    password: str

class ChildCreateForParent(BaseModel):
    full_name: str
    dob: date
    gender: Optional[str] = None
    nic_or_brf: Optional[str] = None  # <-- NEW



# Public base URL used inside the QR (must be reachable from phones)
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000")

def build_qr_url(token: str) -> str:
    return f"{PUBLIC_BASE_URL}/public/child/{token}"

# -----------------------------------------------------------------------------
# App init
# -----------------------------------------------------------------------------
models.Base.metadata.create_all(bind=engine)
app = FastAPI()
  # for Swagger "Authorize" button
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RISK_CSV = os.getenv(
    "RISK_DEFAULT_CSV",
    os.path.join(BASE_DIR, "Maternal Health Risk Data Set (2).csv")
)


app.include_router(suggestions_router)
app.include_router(advice_router)

# --- ensure parents_auth table exists (idempotent) ---
with engine.begin() as _conn:
    _conn.execute(text("""
        CREATE TABLE IF NOT EXISTS parents_auth (
            parent_id INTEGER PRIMARY KEY REFERENCES parents(id) ON DELETE CASCADE,
            password_hash TEXT NOT NULL
        );
    """))


# --- ensure support table exists (idempotent) ---
from sqlalchemy import text as _text_for_bootstrap  # alias to avoid name clash

with engine.begin() as _conn:
    _conn.execute(_text_for_bootstrap("""
        CREATE TABLE IF NOT EXISTS midwife_saved_children (
            midwife_id INTEGER NOT NULL REFERENCES midwives(id) ON DELETE CASCADE,
            child_id   INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
            saved_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (midwife_id, child_id)
        );
    """))
    _conn.execute(_text_for_bootstrap("""
        CREATE INDEX IF NOT EXISTS ix_msc_midwife ON midwife_saved_children(midwife_id);
    """))
@app.on_event("startup")
def _ensure_risk_model():
    try:
        if not os.path.exists(risk_predict.RISK_MODEL_PATH):
            print(f"[risk] No model at {risk_predict.RISK_MODEL_PATH}. Training from {DEFAULT_RISK_CSV} …")
            risk_predict.train_risk_model(DEFAULT_RISK_CSV)
            print("[risk] Training complete.")
        else:
            print(f"[risk] Found model at {risk_predict.RISK_MODEL_PATH}.")
    except Exception as e:
        # Don’t block startup; /risk/predict will return 503 if model is missing
        print(f"[risk] Startup training skipped: {e}")



# -----------------------------------------------------------------------------
# NEW: Auth / JWT helpers (added; no existing code changed)
# -----------------------------------------------------------------------------
JWT_SECRET = os.getenv("JWT_SECRET", "CHANGE_ME_IN_PROD")  # set in env for production
JWT_ALG = "HS256"
JWT_EXPIRE_MINUTES = 60 * 24  # 1 day

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
auth_scheme = HTTPBearer(auto_error=True)

def hash_password(raw: str) -> str:
    return pwd_context.hash(raw)

def verify_password(raw: str, hashed: str) -> bool:
    return pwd_context.verify(raw, hashed)

def create_access_token(*, midwife_id: int, name: str) -> str:
    payload = {
        "sub": str(midwife_id),
        "name": name,
        "role": "midwife",
        "iat": int(datetime.utcnow().timestamp()),
        "exp": int((datetime.utcnow() + timedelta(minutes=JWT_EXPIRE_MINUTES)).timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)

def require_midwife(
    credentials: HTTPAuthorizationCredentials = Depends(auth_scheme),
    db: Session = Depends(get_db)
) -> models.Midwife:
    if not JWT_SECRET:
        raise HTTPException(status_code=500, detail="JWT_SECRET is not configured.")
    token = credentials.credentials  # from "Authorization: Bearer <token>"
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
        midwife_id = int(payload.get("sub", 0))
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token.")
    mw = db.query(models.Midwife).get(midwife_id)
    if not mw:
        raise HTTPException(status_code=401, detail="Midwife not found.")
    return mw

def create_parent_access_token(*, parent_id: int, name: str) -> str:
    payload = {
        "sub": str(parent_id),
        "name": name,
        "role": "parent",
        "iat": int(datetime.utcnow().timestamp()),
        "exp": int((datetime.utcnow() + timedelta(minutes=JWT_EXPIRE_MINUTES)).timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)

def require_parent(
    credentials: HTTPAuthorizationCredentials = Depends(auth_scheme),
    db: Session = Depends(get_db)
) -> models.Parent:
    if not JWT_SECRET:
        raise HTTPException(status_code=500, detail="JWT_SECRET is not configured.")
    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
        parent_id = int(payload.get("sub", 0))
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token.")
    p = db.query(models.Parent).get(parent_id)
    if not p:
        raise HTTPException(status_code=401, detail="Parent not found.")
    return p



# -----------------------------------------------------------------------------
# Chatbot (Ollama) - minimal stateless endpoint
# -----------------------------------------------------------------------------
OLLAMA_API_URL = "http://localhost:11434"
MODEL_NAME = "llama2:latest"

@app.post("/chat")
def chat(prompt: str = Query(..., description="The user input for the chatbot")):
    try:
        payload = {
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        }
        response = requests.post(f"{OLLAMA_API_URL}/api/generate", json=payload)
        if response.status_code != 200:
            raise HTTPException(status_code=500, detail=f"Ollama API error: {response.text}")
        result = response.json()
        ai_reply = result.get("response", "").strip()
        return {"reply": ai_reply}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# -----------------------------------------------------------------------------
# Utility helpers
# -----------------------------------------------------------------------------
def train_and_predict(user_weights: List[float], gender: str):
    """
    Train a simple linear regression on combined training + user data,
    predict next month, and blend with WHO average for that gender.
    """
    n = len(user_weights)
    if n == 0:
        return None

    # Load WHO averages
    who_file = "who_male.csv" if gender.lower() == "male" else "who_female.csv"
    df_who = pd.read_csv(who_file)
    df_who["avg_weight"] = (df_who["min_weight"] + df_who["max_weight"]) / 2

    # Load training data
    df_train = pd.read_csv("baby_weight_training_data.csv")  # columns month_1..month_6

    X_train, y_train = [], []
    for _, row in df_train.iterrows():
        months = np.arange(1, 7).reshape(-1, 1)
        weights = row.values[:6].reshape(-1, 1)
        X_train.extend(months)
        y_train.extend(weights)

    # Combine with user data
    X_user = np.arange(1, n + 1).reshape(-1, 1)
    y_user = np.array(user_weights).reshape(-1, 1)
    X_combined = np.vstack([X_train, X_user])
    y_combined = np.vstack([np.array(y_train).reshape(-1, 1), y_user]).ravel()

    # Train linear regression
    model = LinearRegression()
    model.fit(X_combined, y_combined)

    # Predict next month only
    next_month = n + 1
    pred = model.predict(np.array([[next_month]]))[0]

    # Blend with WHO
    who_avg = df_who.loc[df_who["month"] == next_month, "avg_weight"].values
    alpha = 0.7 if n >= 3 else 0.5
    if len(who_avg):
        final_pred = float(alpha * pred + (1 - alpha) * who_avg[0])
    else:
        final_pred = float(pred)

    return {next_month: final_pred}

def _build_public_snapshot_json(child: models.Child, db: Session) -> Dict[str, Any]:
    """Return the same JSON shape your public QR endpoint returns, always fresh."""
    rows = (db.query(models.VaccinationRecord, models.VaccineDose, models.Vaccine)
              .join(models.VaccineDose, models.VaccinationRecord.vaccine_dose_id == models.VaccineDose.id, isouter=True)
              .join(models.Vaccine, models.VaccineDose.vaccine_id == models.Vaccine.id, isouter=True)
              .filter(models.VaccinationRecord.child_id == child.id)
              .all())
    today = date.today()
    payload = []
    completed_count = missed_count = upcoming_count = 0
    next_due = None

    for rec, dose, vac in rows:
        due = rec.next_due_date
        if rec.administered_date:
            ui = "Completed"; completed_count += 1
        elif due and due < today:
            ui = "Missed"; missed_count += 1
        else:
            ui = "Upcoming"; upcoming_count += 1
            if due and (next_due is None or due < next_due):
                next_due = due

        payload.append({
            "record_id": rec.id,
            "vaccine_name": (vac.display_name if vac else None),
            "dose_label": (dose.recommended_label if dose else None),
            "dose_number": (dose.dose_number if dose else None),
            "total_doses_in_series": (dose.total_doses_in_series if dose else None),
            "target_age_months": (dose.target_age_months if dose else None),
            "due_date": due,
            "administered_date": rec.administered_date,
            "ui_badge": ui,
            "db_status": rec.status,
            "doctor": rec.doctor,
            "hospital": rec.hospital,
            "doctor_notes": rec.doctor_notes,
        })

    # weights panel (uses your existing helper)
    weight_snapshot = get_qr_weight_snapshot(db, child.id)

    payload.sort(key=lambda x: x["due_date"] or date.max)
    return {
        "child": {
            "id": child.id, "full_name": child.full_name,
            "dob": child.dob, "gender": child.gender
        },
        "summary": {
            "total": len(rows), "completed": completed_count, "missed": missed_count,
            "upcoming": upcoming_count, "next_due_date": next_due
        },
        "records": payload,
        "weight_snapshot": weight_snapshot,
        "qr_url": build_qr_url(child.qr_token) if getattr(child, "qr_token", None) else None
    }


def generate_qr_code(data: str, filename: str):
    os.makedirs("static", exist_ok=True)
    filepath = os.path.join("static", filename)
    qrcode.make(data).save(filepath)
    return filepath

# -----------------------------------------------------------------------------
# Parents / Children / Weights Endpoints
# -----------------------------------------------------------------------------
@app.post("/parents/", response_model=schemas.ParentResponse)
def create_parent(parent: schemas.ParentCreate, db: Session = Depends(get_db)):
    db_parent = models.Parent(**parent.dict())
    db.add(db_parent)
    db.commit()
    db.refresh(db_parent)
    return db_parent

@app.post("/children/", response_model=schemas.ChildResponse)
def create_child(child: schemas.ChildCreate, db: Session = Depends(get_db)):
    db_child = models.Child(**child.dict())
    db.add(db_child)
    db.commit()
    db.refresh(db_child)

    # --- Assign a QR token (if absent) and generate a QR that encodes a LIVE URL ---
    if not getattr(db_child, "qr_token", None):
        db_child.qr_token = uuid.uuid4().hex

    qr_url = build_qr_url(db_child.qr_token)     # URL the midwife will open by scanning
    qr_path = generate_qr_code(qr_url, f"child_{db_child.id}_qr.png")
    db_child.qr_code_url = qr_path
    db.commit()
    db.refresh(db_child)

    # --- Auto-generate that child's vaccination schedule (gender-aware, status='scheduled') ---
    gen_sql = text("""
        INSERT INTO vaccination_records (
            child_id, vaccine_dose_id, status, administered_date, next_due_date,
            reminder_enabled, doctor, doctor_notes, hospital
        )
        SELECT
            :child_id,
            vd.id,
            'scheduled',
            NULL,
            (c.dob + (vd.target_age_months || ' months')::interval)::date,
            TRUE,
            NULL, NULL, NULL
        FROM children c
        JOIN vaccine_doses vd
          ON (vd.gender_requirement = 'any' OR vd.gender_requirement = c.gender)
        WHERE c.id = :child_id
        ON CONFLICT (child_id, vaccine_dose_id) DO NOTHING
    """)
    db.execute(gen_sql, {"child_id": db_child.id})
    db.commit()

    return db_child

@app.post("/baby_weights/{child_id}", response_model=schemas.BabyWeightWithPredictionResponse)
def add_baby_weight(child_id: int, weight: schemas.BabyWeightCreate, db: Session = Depends(get_db)):
    child = db.query(models.Child).filter(models.Child.id == child_id).first()
    if not child:
        raise HTTPException(status_code=404, detail="Child not found")

    existing = db.query(models.BabyWeight).filter(
        models.BabyWeight.child_id == child_id,
        models.BabyWeight.month == weight.month
    ).first()

    if existing:
        existing.weight_kg = weight.weight_kg
        existing.recorded_by = "user"
        existing.is_predicted = False
        existing.status = get_weight_status(weight.month, weight.weight_kg, child.gender)
        db.commit()
        db.refresh(existing)
        db_weight = existing
    else:
        db_weight = models.BabyWeight(
            child_id=child_id,
            month=weight.month,
            weight_kg=weight.weight_kg,
            recorded_by="user",
            notes=weight.notes,
            recorded_date=weight.recorded_date,
            status=get_weight_status(weight.month, weight.weight_kg, child.gender)
        )
        db.add(db_weight)
        db.commit()
        db.refresh(db_weight)

    # Get all previous user-entered weights
    user_weights = [bw.weight_kg for bw in db.query(models.BabyWeight).filter(
        models.BabyWeight.child_id == child_id,
        models.BabyWeight.recorded_by == "user"
    ).order_by(models.BabyWeight.month).all()]

    # Predict next month
    predictions = train_and_predict(user_weights, child.gender)
    next_prediction_obj = None
    if predictions:
        next_month = list(predictions.keys())[0]
        next_pred_weight = predictions[next_month]

        predicted_row = db.query(models.BabyWeight).filter(
            models.BabyWeight.child_id == child_id,
            models.BabyWeight.month == next_month
        ).first()
        if not predicted_row:
            predicted_row = models.BabyWeight(
                child_id=child_id,
                month=next_month,
                weight_kg=next_pred_weight,
                recorded_by="prediction",
                predicted_weight=next_pred_weight,
                is_predicted=True,
                status=get_weight_status(next_month, next_pred_weight, child.gender)
            )
            db.add(predicted_row)
            db.commit()
            db.refresh(predicted_row)

        next_prediction_obj = schemas.WeightPredictionDetail(
            month=next_month,
            predicted_weight=next_pred_weight,
            status=predicted_row.status
        )

    return schemas.BabyWeightWithPredictionResponse(
        recorded=db_weight,
        next_prediction=next_prediction_obj
    )

@app.get("/baby_weights/{child_id}", response_model=List[schemas.BabyWeightWithPredictionResponse])
def get_baby_weights(child_id: int, db: Session = Depends(get_db)):
    child = db.query(models.Child).filter(models.Child.id == child_id).first()
    if not child:
        raise HTTPException(status_code=404, detail="Child not found")

    user_weights = db.query(models.BabyWeight).filter(
        models.BabyWeight.child_id == child_id,
        models.BabyWeight.recorded_by == "user"
    ).order_by(models.BabyWeight.month).all()

    response_data = []
    for bw in user_weights:
        predictions = train_and_predict(
            [w.weight_kg for w in user_weights if w.month <= bw.month],
            child.gender
        )
        next_pred = None
        if predictions:
            month = list(predictions.keys())[0]
            next_pred = schemas.WeightPredictionDetail(
                month=month,
                predicted_weight=predictions[month],
                status=get_weight_status(month, predictions[month], child.gender)
            )
        response_data.append(schemas.BabyWeightWithPredictionResponse(
            recorded=bw,
            next_prediction=next_pred
        ))

    return response_data

# -----------------------------------------------------------------------------
# Vaccinations Router
# -----------------------------------------------------------------------------
vacc_router = APIRouter(prefix="/vaccinations", tags=["vaccinations"])

def _effective_due(rec) -> Optional[date]:
    # Extend later if you add rescheduled/custom fields
    return rec.next_due_date

def _status_from_dates(administered: Optional[date], due: Optional[date]) -> str:
    # UI-only statuses; DB still uses scheduled|completed
    if administered:
        return "completed"
    if not due:
        return "pending"
    today = date.today()
    if today > due:
        return "overdue"
    if today >= due - timedelta(days=7):
        return "due"
    return "pending"

@vacc_router.post("/generate")
def generate_schedule(payload: schemas.VaccinationsGenerateIn, db: Session = Depends(get_db)):
    """
    Create schedule rows for a child with status='scheduled'.
    Gender-aware: only doses where (vd.gender_requirement='any' OR = child's gender).
    Idempotent via unique (child_id, vaccine_dose_id).
    """
    child = db.query(models.Child).filter(models.Child.id == payload.child_id).first()
    if not child:
        raise HTTPException(status_code=404, detail="Child not found")

    if payload.overwrite_existing_uncompleted:
        db.query(models.VaccinationRecord)\
          .filter(models.VaccinationRecord.child_id == payload.child_id,
                  models.VaccinationRecord.administered_date.is_(None))\
          .delete(synchronize_session=False)
        db.commit()

    sql = text("""
        INSERT INTO vaccination_records (
            child_id, vaccine_dose_id, status, administered_date, next_due_date,
            reminder_enabled, doctor, doctor_notes, hospital
        )
        SELECT
            :child_id,
            vd.id,
            'scheduled',
            NULL,
            (c.dob + (vd.target_age_months || ' months')::interval)::date,
            TRUE,
            NULL, NULL, NULL
        FROM children c
        JOIN vaccine_doses vd
          ON (vd.gender_requirement = 'any' OR vd.gender_requirement = c.gender)
        WHERE c.id = :child_id
        ON CONFLICT (child_id, vaccine_dose_id) DO NOTHING
    """)
    db.execute(sql, {"child_id": payload.child_id})
    db.commit()
    return {"ok": True}

@vacc_router.get("/child/{child_id}/next", response_model=Optional[schemas.VaccinationNextOut])
def get_next_due(child_id: int, db: Session = Depends(get_db)):
    rows = (db.query(models.VaccinationRecord, models.VaccineDose, models.Vaccine)
              .join(models.VaccineDose, models.VaccinationRecord.vaccine_dose_id == models.VaccineDose.id, isouter=True)
              .join(models.Vaccine, models.VaccineDose.vaccine_id == models.Vaccine.id, isouter=True)
              .filter(models.VaccinationRecord.child_id == child_id,
                      models.VaccinationRecord.administered_date.is_(None))
              .all())
    if not rows:
        return None

    best = None
    for rec, dose, vac in rows:
        due = _effective_due(rec) or date.max
        if best is None or due < best[0]:
            best = (due, rec, dose, vac)

    due, rec, dose, vac = best
    eff_due = None if due == date.max else due
    status = _status_from_dates(rec.administered_date, eff_due)
    vaccine_name = (vac.display_name if vac else None)
    dose_label = (dose.recommended_label if dose else None)

    return {
        "record_id": rec.id,
        "vaccine_name": vaccine_name,
        "dose_label": dose_label,
        "effective_due_date": eff_due,
        "status": status
    }

@vacc_router.get("/child/{child_id}/upcoming", response_model=List[schemas.VaccinationUpcomingOut])
def list_upcoming(child_id: int, limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    rows = (db.query(models.VaccinationRecord, models.VaccineDose, models.Vaccine)
              .join(models.VaccineDose, models.VaccinationRecord.vaccine_dose_id == models.VaccineDose.id, isouter=True)
              .join(models.Vaccine, models.VaccineDose.vaccine_id == models.Vaccine.id, isouter=True)
              .filter(models.VaccinationRecord.child_id == child_id,
                      models.VaccinationRecord.administered_date.is_(None))
              .all())

    items = []
    for rec, dose, vac in rows:
        due = _effective_due(rec)
        status = _status_from_dates(rec.administered_date, due)
        items.append({
            "record_id": rec.id,
            "vaccine_name": (vac.display_name if vac else None),
            "dose_label": (dose.recommended_label if dose else None),
            "effective_due_date": due,
            "status": status
        })
    items.sort(key=lambda x: x["effective_due_date"] or date.max)
    return items[:limit]

@vacc_router.post("/complete")
def mark_completed(payload: schemas.VaccinationCompleteIn, db: Session = Depends(get_db)):
    rec = db.query(models.VaccinationRecord).get(payload.record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Record not found")
    rec.administered_date = payload.administered_date or date.today()
    rec.status = "completed"
    if payload.doctor:
        rec.doctor = payload.doctor
    if payload.hospital:
        rec.hospital = payload.hospital
    if payload.note:
        rec.doctor_notes = (rec.doctor_notes or "") + (f"\n{payload.note}" if rec.doctor_notes else payload.note)
    rec.reminder_enabled = False
    db.add(rec); db.commit(); db.refresh(rec)
    return {"ok": True, "record_id": rec.id, "status": rec.status, "administered_date": rec.administered_date}

@vacc_router.post("/skip")
def skip(*_args, **_kwargs):
    # Option B: users cannot set 'missed' manually; it's derived when overdue.
    raise HTTPException(status_code=403, detail="Marking missed is automatic; users cannot set it manually.")

@vacc_router.post("/reschedule")
def reschedule(
    payload: schemas.VaccinationRescheduleIn,
    current_midwife: models.Midwife = Depends(require_midwife),  # <-- NEW: protect with JWT midwife
    db: Session = Depends(get_db)
):
    """
    Reschedule a dose and make it show as UPCOMING in the UI.
    Logic:
      - Always clear administered_date (i.e., undo completion)
      - Set DB status to 'scheduled'
      - Update next_due_date
      - Append optional note
      - NEW: audit who/when did the reschedule if columns exist
    """
    rec = db.query(models.VaccinationRecord).get(payload.record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Record not found")

    # Force the dose back to upcoming/pending in the UI:
    rec.administered_date = None
    rec.status = "scheduled"
    rec.next_due_date = payload.new_date

    # NEW: Audit trail if the table has these columns
    who = f"midwife:{current_midwife.id} ({current_midwife.email})"
    if hasattr(rec, "rescheduled_by"):
        rec.rescheduled_by = who
    if hasattr(rec, "rescheduled_date"):
        rec.rescheduled_date = date.today()

    if hasattr(payload, "note") and payload.note:
        # Prefer a dedicated column if present; otherwise append to doctor_notes
        if hasattr(rec, "rescheduled_note"):
            rec.rescheduled_note = payload.note
        else:
            tag = f"[reschedule by {who}] {payload.note}"
            rec.doctor_notes = (rec.doctor_notes or "") + (f"\n{tag}" if rec.doctor_notes else tag)

    db.add(rec)
    db.commit()
    db.refresh(rec)
    return {
        "ok": True,
        "record_id": rec.id,
        "next_due_date": rec.next_due_date,
        "status": rec.status
    }

# Mount router
app.include_router(vacc_router)

# -----------------------------------------------------------------------------
# Public read-only QR snapshot + rotate/backfill
# -----------------------------------------------------------------------------
@app.get("/public/child/{qr_token}")
def public_child_snapshot(qr_token: str, 
                          db: Session = Depends(get_db),
                          accept: Optional[str] = Header(default=""),
                          user_agent: Optional[str] = Header(default="")):
    child = db.query(models.Child).filter(models.Child.qr_token == qr_token).first()
    if not child:
        raise HTTPException(status_code=404, detail="Invalid or expired QR token")

    rows = (db.query(models.VaccinationRecord, models.VaccineDose, models.Vaccine)
              .join(models.VaccineDose, models.VaccinationRecord.vaccine_dose_id == models.VaccineDose.id, isouter=True)
              .join(models.Vaccine, models.VaccineDose.vaccine_id == models.Vaccine.id, isouter=True)
              .filter(models.VaccinationRecord.child_id == child.id)
              .all())

    today = date.today()
    payload = []
    completed_count = missed_count = upcoming_count = 0
    next_due = None

    for rec, dose, vac in rows:
        due = rec.next_due_date
        if rec.administered_date:
            ui = "Completed"; completed_count += 1
        elif due and due < today:
            ui = "Missed"; missed_count += 1
        else:
            ui = "Upcoming"; upcoming_count += 1
            if due and (next_due is None or due < next_due):
                next_due = due

        payload.append({
            "record_id": rec.id,
            "vaccine_name": (vac.display_name if vac else None),
            "dose_label": (dose.recommended_label if dose else None),
            "dose_number": (dose.dose_number if dose else None),
            "total_doses_in_series": (dose.total_doses_in_series if dose else None),
            "target_age_months": (dose.target_age_months if dose else None),
            "due_date": due,
            "administered_date": rec.administered_date,
            "ui_badge": ui,
            "db_status": rec.status,
            "doctor": rec.doctor,
            "hospital": rec.hospital,
            "doctor_notes": rec.doctor_notes,
        })

    # NEW: compute weight snapshot for the QR page
    weight_snapshot = get_qr_weight_snapshot(db, child.id)

    # If the request looks like a browser (HTML Accept or a typical UA), render a simple page
    wants_html = (accept and "text/html" in accept.lower()) or (user_agent and "mozilla" in user_agent.lower())
    if wants_html:
        def bclass(s):
            return {"Completed":"background:#E8F5E9;color:#1B5E20;",
                    "Missed":"background:#FFEBEE;color:#B71C1C;",
                    "Upcoming":"background:#E3F2FD;color:#0D47A1;"}.get(s, "")
        # NEW: simple formatter for weights
        def fmtkg(v):
            try:
                return f"{float(v):.2f} kg"
            except (TypeError, ValueError):
                return "—"

        rows_html = ""
        for r in sorted(payload, key=lambda x: x["due_date"] or date.max):
            rows_html += f"""
            <tr>
              <td>{escape(r['vaccine_name'] or '-')}</td>
              <td>{escape(r['dose_label'] or '-')}</td>
              <td>{escape(str(r['due_date']) if r['due_date'] else '-')}</td>
              <td><span style="padding:.25rem .5rem;border-radius:999px;{bclass(r['ui_badge'])}">{r['ui_badge']}</span></td>
            </tr>"""

        # NEW: weight snapshot HTML card
        ws = weight_snapshot or {}
        ws_month = ws.get("current_month")
        ws_next = ws.get("next_month")
        ws_actual = fmtkg(ws.get("actual_weight"))
        ws_pred_curr = fmtkg(ws.get("predicted_for_current"))
        ws_pred_next = fmtkg(ws.get("predicted_for_next"))

        html = f"""
        <!doctype html>
        <html>
        <head>
          <meta name="viewport" content="width=device-width, initial-scale=1" />
          <title>Child Vaccinations – {escape(child.full_name)}</title>
          <style>
            body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 16px; }}
            .card {{ border:1px solid #eee; border-radius:12px; padding:16px; margin-bottom:16px; box-shadow:0 1px 2px rgba(0,0,0,.04); }}
            h1 {{ font-size:20px; margin:0 0 8px; }}
            table {{ width:100%; border-collapse:collapse; }}
            th, td {{ text-align:left; padding:10px; border-bottom:1px solid #f0f0f0; font-size:14px; }}
            th {{ background:#fafafa; }}
            .grid2 {{ display:grid; grid-template-columns: 1fr 1fr; gap:8px; }}
            .muted {{ color:#666; font-size:12px; }}
          </style>
        </head>
        <body>
          <div class="card">
            <h1>{escape(child.full_name)}</h1>
            <div>Gender: <strong>{escape(child.gender or '-')}</strong></div>
            <div>DOB: <strong>{escape(str(child.dob))}</strong></div>
          </div>

          <!-- NEW: Monthly Weight Snapshot -->
          <div class="card">
            <div style="margin-bottom:8px;"><strong>Monthly Weight (auto-updates)</strong></div>
            {"".join([
                f'<div class="grid2">'
                f'<div><strong>Month:</strong></div><div>{"M"+str(ws_month) if ws_month is not None else "—"}</div>'
                f'<div><strong>Actual (this month):</strong></div><div>{ws_actual}</div>'
                f'<div><strong>Predicted (this month):</strong></div><div>{ws_pred_curr}</div>'
                f'<div><strong>Predicted (next month{(" M"+str(ws_next)) if ws_next else ""}):</strong></div><div>{ws_pred_next}</div>'
                f'</div>'
            ])}
            <div class="muted" style="margin-top:8px;">Values are read-only and reflect what’s stored in clinic records.</div>
          </div>

          <div class="card">
            <div><strong>Summary</strong></div>
            <div>Total: {len(rows)} &nbsp;•&nbsp; Completed: {completed_count} &nbsp;•&nbsp; Missed: {missed_count} &nbsp;•&nbsp; Upcoming: {upcoming_count}</div>
            <div>Next due: <strong>{escape(str(next_due) if next_due else '-')}</strong></div>
          </div>
          <div class="card">
            <div style="margin-bottom:8px;"><strong>Schedule</strong></div>
            <table>
              <thead><tr><th>Vaccine</th><th>Dose</th><th>Due date</th><th>Status</th></tr></thead>
              <tbody>
                {rows_html}
              </tbody>
            </table>
          </div>
        </body>
        </html>"""
        return HTMLResponse(content=html, status_code=200)

    # Default: JSON (same fields as before) + NEW: weight_snapshot
    payload.sort(key=lambda x: x["due_date"] or date.max)
    return {
        "child": {"id": child.id, "full_name": child.full_name, "dob": child.dob, "gender": child.gender},
        "summary": {"total": len(rows), "completed": completed_count, "missed": missed_count,
                    "upcoming": upcoming_count, "next_due_date": next_due},
        "records": payload,
        "weight_snapshot": weight_snapshot  # NEW
    }

@app.post("/children/{child_id}/qr/rotate")
def rotate_child_qr(child_id: int, db: Session = Depends(get_db)):
    child = db.query(models.Child).filter(models.Child.id == child_id).first()
    if not child:
        raise HTTPException(status_code=404, detail="Child not found")

    child.qr_token = uuid.uuid4().hex
    new_url = build_qr_url(child.qr_token)
    new_path = generate_qr_code(new_url, f"child_{child.id}_qr.png")
    child.qr_code_url = new_path

    db.add(child); db.commit(); db.refresh(child)

    return {
        "ok": True,
        "child_id": child.id,
        "qr_url": new_url,          # URL encoded in the QR
        "qr_code_url": new_path     # path to the PNG you can show in-app
    }

@app.post("/admin/qr/backfill")
def backfill_qr_tokens(db: Session = Depends(get_db)):
    """
    Assign qr_token and regenerate QR images for any existing children missing a token.
    """
    children = db.query(models.Child).filter(models.Child.qr_token.is_(None)).all()
    for ch in children:
        ch.qr_token = uuid.uuid4().hex
        url = build_qr_url(ch.qr_token)
        path = generate_qr_code(url, f"child_{ch.id}_qr.png")
        ch.qr_code_url = path
        db.add(ch)
    db.commit()
    return {"ok": True, "updated": len(children)}

@app.post("/midwives/signup", response_model=schemas.MidwifeResponse, tags=["Midwives"])
def midwife_signup(payload: schemas.MidwifeSignupIn, db: Session = Depends(get_db)):
    # Uniqueness checks
    if db.query(models.Midwife).filter(models.Midwife.email == payload.email).first():
        raise HTTPException(status_code=400, detail="Email already registered.")
    if db.query(models.Midwife).filter(models.Midwife.nic == payload.nic).first():
        raise HTTPException(status_code=400, detail="NIC already registered.")
    if db.query(models.Midwife).filter(models.Midwife.service_id == payload.service_id).first():
        raise HTTPException(status_code=400, detail="Service ID already registered.")

    mw = models.Midwife(
        full_name=payload.full_name,
        email=payload.email,
        phone=payload.phone,
        nic=payload.nic,
        service_id=payload.service_id,
        district=payload.service_area.district,
        ds_division=payload.service_area.ds_division,
        postal_code=payload.service_area.postal_code,
        password_hash=hash_password(payload.password),
    )
    db.add(mw); db.commit(); db.refresh(mw)

    # Build response with nested service_area
    return schemas.MidwifeResponse(
        id=mw.id,
        full_name=mw.full_name,
        email=mw.email,
        phone=mw.phone,
        nic=mw.nic,
        service_id=mw.service_id,
        service_area=schemas.ServiceArea(
            district=mw.district, ds_division=mw.ds_division, postal_code=mw.postal_code
        ),
        created_at=mw.created_at.date() if mw.created_at else None,
    )

# NEW: Midwife login endpoint (added; rest of file unchanged)
@app.post("/auth/login-midwife", response_model=schemas.TokenResponse, tags=["Auth"])
def midwife_login(payload: schemas.MidwifeLoginIn, db: Session = Depends(get_db)):
    mw = db.query(models.Midwife).filter(models.Midwife.email == payload.email).first()
    if not mw or not verify_password(payload.password, mw.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = create_access_token(midwife_id=mw.id, name=mw.full_name)
    return {"access_token": token, "token_type": "bearer"}

@app.get("/midwives/me", response_model=schemas.MidwifeResponse, tags=["Midwives"])
def midwife_me(current: models.Midwife = Depends(require_midwife)):
    return schemas.MidwifeResponse(
        id=current.id,
        full_name=current.full_name,
        email=current.email,
        phone=current.phone,
        nic=current.nic,
        service_id=current.service_id,
        service_area=schemas.ServiceArea(
            district=current.district, ds_division=current.ds_division, postal_code=current.postal_code
        ),
        created_at=current.created_at.date() if current.created_at else None,
    )
# ----------------------------- Midwife Saved Children -----------------------------

@app.post("/midwives/saved/by_qr", tags=["Midwives"])
def midwife_save_child_by_qr(
    qr_token: str = Query(..., description="Child QR token"),
    current_midwife: models.Midwife = Depends(require_midwife),
    db: Session = Depends(get_db),
):
    child = db.query(models.Child).filter(models.Child.qr_token == qr_token).first()
    if not child:
        raise HTTPException(status_code=404, detail="Invalid or expired QR token")

    # upsert relation so it's idempotent
    db.execute(text("""
        INSERT INTO midwife_saved_children (midwife_id, child_id)
        VALUES (:m, :c)
        ON CONFLICT (midwife_id, child_id)
        DO UPDATE SET saved_at = NOW()
    """), {"m": current_midwife.id, "c": child.id})
    db.commit()

    return {
        "ok": True,
        "midwife_id": current_midwife.id,
        "child_id": child.id,
        "child_name": child.full_name,
        "qr_url": build_qr_url(child.qr_token)
    }

@app.get("/midwives/saved", tags=["Midwives"])
def midwife_list_saved_children(
    current_midwife: models.Midwife = Depends(require_midwife),
    db: Session = Depends(get_db),
):
    # basic listing + public URL; always current because we read live from children
    rows = db.execute(text("""
        SELECT c.id, c.full_name, c.dob, c.gender, c.qr_token, c.qr_code_url, msc.saved_at
        FROM midwife_saved_children msc
        JOIN children c ON c.id = msc.child_id
        WHERE msc.midwife_id = :m
        ORDER BY msc.saved_at DESC
    """), {"m": current_midwife.id}).fetchall()

    items = []
    for r in rows:
        qr_url = build_qr_url(r.qr_token) if r.qr_token else None
        items.append({
            "child_id": r.id,
            "full_name": r.full_name,
            "dob": r.dob,
            "gender": r.gender,
            "saved_at": r.saved_at,
            "qr_url": qr_url,
            "qr_code_url": r.qr_code_url,
        })
    return {"midwife_id": current_midwife.id, "items": items}

@app.get("/midwives/saved/{child_id}", tags=["Midwives"])
def midwife_view_saved_child(
    child_id: int,
    current_midwife: models.Midwife = Depends(require_midwife),
    db: Session = Depends(get_db),
):
    # ensure she actually saved this child
    exists = db.execute(text("""
        SELECT 1 FROM midwife_saved_children
        WHERE midwife_id = :m AND child_id = :c
        LIMIT 1
    """), {"m": current_midwife.id, "c": child_id}).fetchone()
    if not exists:
        raise HTTPException(status_code=404, detail="Child not saved by this midwife")

    child = db.query(models.Child).filter(models.Child.id == child_id).first()
    if not child:
        raise HTTPException(status_code=404, detail="Child not found")

    # return the same data shape as public JSON (always fresh)
    return _build_public_snapshot_json(child, db)

@app.delete("/midwives/saved/{child_id}", tags=["Midwives"])
def midwife_remove_saved_child(
    child_id: int,
    current_midwife: models.Midwife = Depends(require_midwife),
    db: Session = Depends(get_db),
):
    res = db.execute(text("""
        DELETE FROM midwife_saved_children
        WHERE midwife_id = :m AND child_id = :c
    """), {"m": current_midwife.id, "c": child_id})
    db.commit()
    return {"ok": True, "removed": res.rowcount == 1, "child_id": child_id}

def get_qr_weight_snapshot(db: Session, child_id: int) -> Dict[str, Any]:
    """
    Show snapshot for the latest ACTUAL month only.
    Predicted rows are excluded (recorded_by='prediction' or is_predicted=True).
    """
    # Latest month with an actual user-entered weight
    last_actual = (
        db.query(BabyWeight)
          .filter(
              BabyWeight.child_id == child_id,
              or_(BabyWeight.recorded_by == "user", BabyWeight.is_predicted.is_(False))
          )
          .order_by(BabyWeight.month.desc())
          .first()
    )

    if not last_actual:
        # No actual data yet
        return {
            "current_month": None,
            "actual_weight": None,
            "predicted_for_current": None,
            "next_month": None,
            "predicted_for_next": None,
            "status_current": None,
        }

    current_month = last_actual.month

    # Row for the current actual month
    row_current = (
        db.query(BabyWeight)
          .filter(BabyWeight.child_id == child_id, BabyWeight.month == current_month)
          .first()
    )

    # Row (likely predicted) for next month
    row_next = (
        db.query(BabyWeight)
          .filter(BabyWeight.child_id == child_id, BabyWeight.month == current_month + 1)
          .first()
    )

    return {
        "current_month": current_month,
        "actual_weight": getattr(row_current, "weight_kg", None),
        "predicted_for_current": getattr(row_current, "predicted_weight", None),
        "next_month": current_month + 1,
        "predicted_for_next": getattr(row_next, "predicted_weight", None),
        "status_current": getattr(row_current, "status", None),
    }
# ---------- Parents: signup / login / me ----------
@app.post("/parents/signup", response_model=schemas.ParentResponse, tags=["Parents"])
def parent_signup(payload: ParentSignupPayload, db: Session = Depends(get_db)):
    # Uniqueness by email
    if db.query(models.Parent).filter(models.Parent.email == payload.parent.email).first():
        raise HTTPException(status_code=400, detail="Email already registered.")

    # 1) read password from parent payload
    pwd = getattr(payload.parent, "password", None)
    if not pwd or not str(pwd).strip():
        raise HTTPException(status_code=422, detail="parent.password is required")

    # 2) hash it once
    pwd_hash = hash_password(str(pwd))

    # 3) build the parent row; store the HASH in parents.password (NOT the plain password)
    parent_data = payload.parent.dict()
    parent_data["password"] = pwd_hash   # satisfy NOT NULL + avoid plain text

    db_parent = models.Parent(**parent_data)
    db.add(db_parent); db.commit(); db.refresh(db_parent)

    # 4) also store hash in parents_auth for login
    db.execute(text("""
        INSERT INTO parents_auth (parent_id, password_hash)
        VALUES (:pid, :ph)
        ON CONFLICT (parent_id) DO UPDATE SET password_hash = EXCLUDED.password_hash
    """), {"pid": db_parent.id, "ph": pwd_hash})
    db.commit()

    return db_parent



@app.post("/auth/login-parent", response_model=schemas.TokenResponse, tags=["Auth"])
def parent_login(payload: ParentLoginIn, db: Session = Depends(get_db)):
    p = db.query(models.Parent).filter(models.Parent.email == payload.email).first()
    if not p:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    row = db.execute(text("SELECT password_hash FROM parents_auth WHERE parent_id = :pid"),
                     {"pid": p.id}).fetchone()
    if not row or not verify_password(payload.password, row.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = create_parent_access_token(parent_id=p.id, name=getattr(p, "full_name", p.email))
    return {"access_token": token, "token_type": "bearer"}

@app.get("/parents/me", response_model=schemas.ParentResponse, tags=["Parents"])
def parent_me(current: models.Parent = Depends(require_parent)):
    return current

@app.post("/parents/children", response_model=schemas.ChildResponse, tags=["Parents"])
def parent_create_child(
    child: ChildCreateForParent,
    current_parent: models.Parent = Depends(require_parent),
    db: Session = Depends(get_db)
):
    """
    Create a child for the logged-in parent, including nic_or_brf.
    Reuses /children/ logic so QR + schedule are generated the same.
    """

    # If your DB enforces NOT NULL, uncomment the guard below:
    # if not child.nic_or_brf or not str(child.nic_or_brf).strip():
    #     raise HTTPException(status_code=422, detail="nic_or_brf is required")

    # Preferred path: use your existing schema & endpoint
    try:
        cc = schemas.ChildCreate(
            full_name=child.full_name,
            dob=child.dob,
            gender=child.gender,
            parent_id=current_parent.id,
            nic_or_brf=child.nic_or_brf,  # <-- pass it through
        )
        return create_child(cc, db)
    except Exception:
        # Fallback in case schemas.ChildCreate doesn't have nic_or_brf or shapes differ
        db_child = models.Child(
            full_name=child.full_name,
            dob=child.dob,
            gender=child.gender,
            parent_id=current_parent.id,
            nic_or_brf=child.nic_or_brf,
        )
        db.add(db_child); db.commit(); db.refresh(db_child)

        # mimic /children/: assign QR + schedule
        if not getattr(db_child, "qr_token", None):
            db_child.qr_token = uuid.uuid4().hex
        qr_url = build_qr_url(db_child.qr_token)
        qr_path = generate_qr_code(qr_url, f"child_{db_child.id}_qr.png")
        db_child.qr_code_url = qr_path
        db.add(db_child); db.commit(); db.refresh(db_child)

        gen_sql = text("""
            INSERT INTO vaccination_records (
                child_id, vaccine_dose_id, status, administered_date, next_due_date,
                reminder_enabled, doctor, doctor_notes, hospital
            )
            SELECT
                :child_id,
                vd.id,
                'scheduled',
                NULL,
                (c.dob + (vd.target_age_months || ' months')::interval)::date,
                TRUE,
                NULL, NULL, NULL
            FROM children c
            JOIN vaccine_doses vd
              ON (vd.gender_requirement = 'any' OR vd.gender_requirement = c.gender)
            WHERE c.id = :child_id
            ON CONFLICT (child_id, vaccine_dose_id) DO NOTHING
        """)
        db.execute(gen_sql, {"child_id": db_child.id})
        db.commit()
        return db_child

# ------------ Minimal /predict for Advice pipeline ------------
class PredictIn(BaseModel):
    age_months: int
    gender: str
    weights: List[float]  # last item should be the current month's actual weight

class PredictOut(BaseModel):
    status: str
    z_score: Optional[float] = None  # keep None for now (not used by advice)

@app.post("/predict", response_model=PredictOut)
def predict_endpoint(inp: PredictIn):
    """
    Returns a growth status for the CURRENT month using the latest actual weight.
    Advice uses this 'status' together with age_months.
    """
    if not inp.weights:
        raise HTTPException(status_code=422, detail="At least one weight is required.")
    last_weight = float(inp.weights[-1])
    status = get_weight_status(inp.age_months, last_weight, inp.gender)
    return PredictOut(status=status, z_score=None)
# --------------------------------------------------------------

# ------------ Advice from DB (no new weights; uses latest actual status) ------------
# Reuse your existing Ollama install to format the parent-friendly message.
_ADVICE_SYSTEM_PROMPT = (
    "You format caregiver guidance from a JSON payload.\n"
    "Allowed: brief greeting and emojis 😊👍\n"
    "Not allowed: writing 'N/A' anywhere.\n"
    "If a section is missing in JSON, simply OMIT it (no placeholder text).\n"
    "Do not invent advice; use only the bullets provided in JSON.\n"
    "End with the disclaimer verbatim."
)


def _render_advice_with_ollama(suggestions_json: Dict[str, Any]) -> str:
    model_name = "llama2"
    prompt = (
        "Format the following JSON STRICTLY per the OUTPUT RULES. "
        "Do not add any text not present in the JSON. "
        "Return markdown only.\n\n"
        f"```json\n{json.dumps(suggestions_json, ensure_ascii=False, indent=2)}\n```"
    )
    resp = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": _ADVICE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0, "top_p": 0.1}
    )
    return resp["message"]["content"]


def _to_dict(pyd):
    return pyd.model_dump() if hasattr(pyd, "model_dump") else pyd.dict()

@app.post("/advice/child/{child_id}")
def advice_from_db(child_id: int, db: Session = Depends(get_db)):
    """
    Build suggestions based on the LATEST *actual* weight already in your DB.
    No new weights are required. Uses the stored status in BabyWeight.
    """
    # 1) Load child
    child = db.query(models.Child).filter(models.Child.id == child_id).first()
    if not child:
        raise HTTPException(status_code=404, detail="Child not found")

    # 2) Find the latest ACTUAL weight row (exclude predictions)
    last_actual = (
        db.query(BabyWeight)
          .filter(
              BabyWeight.child_id == child_id,
              or_(BabyWeight.recorded_by == "user", BabyWeight.is_predicted.is_(False))
          )
          .order_by(BabyWeight.month.desc())
          .first()
    )
    if not last_actual:
        raise HTTPException(status_code=422, detail="No actual weights recorded yet for this child.")

    age_months = int(last_actual.month)
    status = last_actual.status or get_weight_status(age_months, float(last_actual.weight_kg), child.gender)

    # 3) Get suggestions (rule-based, English-only)
    sug = suggest(SuggestRequest(
        age_months=age_months,
        gender=child.gender or "male",
        status=status,
        z_score=None
    ))

    # 4) Format with Ollama; fallback to plain bullets if Ollama fails
    try:
        message = _render_advice_with_ollama(_to_dict(sug))
    except Exception:
        cats = sug.categories
        lines = []
        for k, items in cats.items():
            lines.append(f"**{k.capitalize()}**")
            lines += [f"- {it}" for it in items]
        if sug.followups:
            lines.append("**Next steps**")
            lines += [f"- {x}" for x in sug.followups]
        lines.append(f"\n_{sug.disclaimer}_")
        message = "\n".join(lines)

    return {
        "message": message,
        "raw": {
            "child": {"id": child.id, "full_name": child.full_name, "gender": child.gender, "dob": str(child.dob)},
            "last_actual": {"month": age_months, "weight_kg": float(last_actual.weight_kg), "status": status},
            "suggestions": _to_dict(sug),
        }
    }
# ---------------------------------------------------------------------------
from sqlalchemy import select, func
from fastapi import HTTPException

# ...

@app.post("/auth/mothers/signup", response_model=PregnantMotherOut, status_code=201, tags=["auth"])
def mother_signup(payload: MotherSignupIn, db: Session = Depends(get_db)):
    # email & nic are required by schema; phone optional
    # Uniqueness checks (case-insensitive for email, NIC)
    if db.execute(
        select(PregnantMother).where(func.lower(PregnantMother.email) == func.lower(payload.email))
    ).scalar_one_or_none():
        raise HTTPException(status_code=409, detail="Email already registered")

    if db.execute(
        select(PregnantMother).where(func.lower(PregnantMother.nic) == func.lower(payload.nic))
    ).scalar_one_or_none():
        raise HTTPException(status_code=409, detail="NIC already registered")

    if payload.phone:
        if db.execute(select(PregnantMother).where(PregnantMother.phone == payload.phone)).scalar_one_or_none():
            raise HTTPException(status_code=409, detail="Phone already registered")

    # Hospital must already exist
    q = select(Hospital).where(func.lower(Hospital.name) == func.lower(payload.hospital_name.strip()))
    if payload.district:
        q = q.where(func.lower(Hospital.district) == func.lower(payload.district))
    if payload.province:
        q = q.where(func.lower(Hospital.province) == func.lower(payload.province))
    matches = db.execute(q).scalars().all()
    if not matches:
        raise HTTPException(422, detail=f"Hospital '{payload.hospital_name}' not found in database.")
    if len(matches) > 1:
        raise HTTPException(422, detail="Hospital name is ambiguous. Add district and province.")

    hospital_id = matches[0].id

    mom = PregnantMother(
        name=payload.name,
        email=payload.email,
        nic=payload.nic,
        phone=payload.phone,
        dob=payload.dob,
        address=payload.address,
        province=payload.province,
        district=payload.district,
        hospital_id=hospital_id,
        hashed_password=auth_utils.hash_password(payload.password),
    )
    db.add(mom)
    db.commit()
    db.refresh(mom)

    hospital_name = db.execute(select(Hospital.name).where(Hospital.id == mom.hospital_id)).scalar_one()
    out = PregnantMotherOut.model_validate(mom).model_dump()
    out["hospital_name"] = hospital_name
    return out


# --- LOGIN ---
@app.post("/auth/mothers/login", response_model=TokenOut, tags=["auth"])
def mother_login(payload: MotherLoginIn, db: Session = Depends(get_db)):
    mom = db.execute(
        select(PregnantMother).where(func.lower(PregnantMother.email) == func.lower(payload.email))
    ).scalar_one_or_none()

    # Same 401 for not found or bad password (prevents info leakage)
    if not mom or not auth_utils.verify_password(payload.password, mom.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = auth_utils.create_access_token({"sub": str(mom.id), "role": "mother"})
    return TokenOut(access_token=token)


# --- Get current mother (/me) ---
@app.get("/auth/mothers/me", response_model=PregnantMotherOut, tags=["auth"])
def mother_me(current: PregnantMother = Depends(get_current_mother),
              db: Session = Depends(get_db)):
    hospital_name = None
    if current.hospital_id:
        hospital_name = db.execute(
            select(Hospital.name).where(Hospital.id == current.hospital_id)
        ).scalar_one_or_none()

    out = PregnantMotherOut.model_validate(current).model_dump()
    out["hospital_name"] = hospital_name
    return out



@app.post("/risk/predict", response_model=RiskPredictOut, tags=["risk"])
def predict_risk(payload: RiskPredictIn,
                 current: PregnantMother = Depends(get_current_mother),
                 db: Session = Depends(get_db)):
    try:
        result = risk_predict.predict_risk_one(payload.model_dump())
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    # Save the input + predicted result
    evt = MotherRiskEvent(
        mother_id=current.id,
        age=payload.age,
        systolic_bp=payload.systolicBP,
        diastolic_bp=payload.diastolicBP,
        bs=payload.BS,
        body_temp=payload.BodyTemp,
        heart_rate=payload.heartRate,
        predicted_risk=result["risk"],
        probabilities=result.get("probabilities"),
    )
    db.add(evt)
    db.commit()
    db.refresh(evt)

    return RiskPredictOut(
    risk=result["risk"],
    probabilities=result.get("probabilities"),
    model_version=result.get("model_version", "risk-v1"),
    trained_at=result.get("trained_at"),
    record_id=str(evt.id), 
)

# --- Pregnancies (optional, but helps GA-linked logic) ---
@app.post("/anc/pregnancies/start", response_model=PregnancyOut, tags=["ANC"])
def start_pregnancy(
    payload: PregnancyStartIn,
    replace_existing: bool = Query(False, description="If true, update existing active pregnancy instead of 409"),
    current: PregnantMother = Depends(get_current_mother),
    db: Session = Depends(get_db),
):
    # 1) Is there an active pregnancy already?
    existing = db.execute(
        select(Pregnancy).where(
            Pregnancy.mother_id == current.id,
            Pregnancy.status == "active",
        )
    ).scalar_one_or_none()

    # 2) If yes, either 409 or update in-place
    if existing:
        if not replace_existing:
            # Conflict with details, so the client can decide to call again with replace_existing=true
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "Active pregnancy already exists for this mother.",
                    "pregnancy": PregnancyOut.model_validate(existing).model_dump(),
                },
            )
        # Update LMP/EDD
        existing.lmp_date = payload.lmp_date
        existing.edd = payload.edd or (payload.lmp_date + timedelta(days=280))
        db.add(existing); db.commit(); db.refresh(existing)
        return PregnancyOut.model_validate(existing)

    # 3) Create a fresh active pregnancy
    edd = payload.edd or (payload.lmp_date + timedelta(days=280))
    preg = Pregnancy(
        id=uuid.uuid4(),
        mother_id=current.id,
        lmp_date=payload.lmp_date,
        edd=edd,
        status="active",
    )
    db.add(preg); db.commit(); db.refresh(preg)
    return PregnancyOut.model_validate(preg)

# NEW: show active pregnancy in Swagger
@app.get("/anc/pregnancies/active", response_model=schemas.PregnancyOut, tags=["ANC"])
def get_active_pregnancy(
    current: PregnantMother = Depends(get_current_mother),
    db: Session = Depends(get_db),
):
    preg = db.execute(
        select(Pregnancy).where(
            and_(Pregnancy.mother_id == current.id, Pregnancy.status == "active")
        )
    ).scalar_one_or_none()
    if not preg:
        raise HTTPException(status_code=404, detail="No active pregnancy")
    return preg

@app.post("/anc/pregnancies/close", tags=["ANC"])
def close_pregnancy(current: PregnantMother = Depends(get_current_mother),
                    db: Session = Depends(get_db)):
    # FIX: close by status, not is_active
    cnt = db.query(Pregnancy).filter(
        and_(Pregnancy.mother_id == current.id, Pregnancy.status == "active")
    ).update({"status": "closed"})
    db.commit()
    return {"ok": True, "closed": cnt}

# --- Record a maternal vaccination (Mother) ---
@app.post("/anc/vaccinations/record", response_model=MaternalVaccinationOut, tags=["ANC"])
def record_anc_vaccination(payload: MaternalVaccinationCreate,
                           current: PregnantMother = Depends(get_current_mother),
                           db: Session = Depends(get_db)):
    # catalog check
    if not db.execute(select(MaternalVaccineCatalog).where(MaternalVaccineCatalog.code == payload.vaccine_code)).scalar_one_or_none():
        raise HTTPException(status_code=422, detail="Unknown vaccine_code")

    # Attach to active pregnancy (creates one if none)
    preg = _get_or_create_active_pregnancy(db, current.id)

    # TT rules: enforce TT2 interval >= 6 weeks after TT1 (same pregnancy)
    if payload.vaccine_code == "TT" and payload.dose_label.upper() == "TT2":
        tt1 = db.execute(select(MaternalVaccination).where(and_(
            MaternalVaccination.mother_id == current.id,
            MaternalVaccination.pregnancy_id == preg.id,
            MaternalVaccination.vaccine_code == "TT",
            MaternalVaccination.dose_label.ilike("TT1")
        ))).scalar_one_or_none()
        if not tt1:
            raise HTTPException(status_code=422, detail="TT1 must be recorded before TT2")
        min_date = tt1.given_date + timedelta(days=42)
        if payload.given_date < min_date:
            raise HTTPException(status_code=422, detail=f"TT2 too early; earliest is {min_date.isoformat()}")

    row = MaternalVaccination(
        mother_id=current.id,
        pregnancy_id=preg.id,
        vaccine_code=payload.vaccine_code,
        dose_label=payload.dose_label,
        given_date=payload.given_date,
        gestational_weeks=payload.gestational_weeks,
        hospital_id=payload.hospital_id,
        batch_no=payload.batch_no,
        provider=payload.provider,
        notes=payload.notes
    )
    db.add(row)
    try:
        db.commit()
    except Exception as e:
        db.rollback()
        # could be unique violation (duplicate dose)
        raise HTTPException(status_code=409, detail="Duplicate vaccine/dose for this pregnancy") from e
    db.refresh(row)
    return row

# --- History (Mother) ---
@app.get("/anc/vaccinations/history", response_model=List[MaternalVaccinationOut], tags=["ANC"])
def my_anc_vax_history(limit: int = Query(50, ge=1, le=200),
                       current: PregnantMother = Depends(get_current_mother),
                       db: Session = Depends(get_db)):
    rows = db.execute(
        select(MaternalVaccination)
        .where(MaternalVaccination.mother_id == current.id)
        .order_by(MaternalVaccination.given_date.desc(), MaternalVaccination.created_at.desc())
        .limit(limit)
    ).scalars().all()
    return rows

# --- TT status helper (Mother) ---
@app.get("/anc/tt/status", response_model=TTStatusOut, tags=["ANC"])
def tt_status(current: PregnantMother = Depends(get_current_mother),
              db: Session = Depends(get_db)):
    preg = db.execute(
        select(Pregnancy).where(and_(Pregnancy.mother_id == current.id, Pregnancy.status == "active"))
    ).scalar_one_or_none()
    lifetime, this_preg, tt1_date, tt2_earliest, rec = _tt_status(db, current.id, preg.id if preg else None)
    return TTStatusOut(
        lifetime_tt_count=lifetime,
        this_pregnancy_tt_count=this_preg,
        last_tt1_date=tt1_date,
        tt2_earliest_date=tt2_earliest,
        recommended_next=rec
    )

# --- Midwife endpoints (record/view for a mother) ---
@app.post("/midwives/anc/vaccinations/{mother_id}/record", response_model=MaternalVaccinationOut, tags=["Midwives"])
def midwife_record_anc_vax(mother_id: str,
                           payload: MaternalVaccinationCreate,
                           current_midwife: models.Midwife = Depends(require_midwife),
                           db: Session = Depends(get_db)):
    mom = db.execute(select(PregnantMother).where(PregnantMother.id == mother_id)).scalar_one_or_none()
    if not mom:
        raise HTTPException(404, "Mother not found")

    # (Optional) access guard by district
    if mom.district and current_midwife.district and mom.district.lower() != current_midwife.district.lower():
        raise HTTPException(403, "You can only record for mothers in your district")

    # catalog check
    if not db.execute(select(MaternalVaccineCatalog).where(MaternalVaccineCatalog.code == payload.vaccine_code)).scalar_one_or_none():
        raise HTTPException(status_code=422, detail="Unknown vaccine_code")

    preg = _get_or_create_active_pregnancy(db, mom.id)

    if payload.vaccine_code == "TT" and payload.dose_label.upper() == "TT2":
        tt1 = db.execute(select(MaternalVaccination).where(and_(
            MaternalVaccination.mother_id == mom.id,
            MaternalVaccination.pregnancy_id == preg.id,
            MaternalVaccination.vaccine_code == "TT",
            MaternalVaccination.dose_label.ilike("TT1")
        ))).scalar_one_or_none()
        if not tt1:
            raise HTTPException(status_code=422, detail="TT1 must be recorded before TT2")
        min_date = tt1.given_date + timedelta(days=42)
        if payload.given_date < min_date:
            raise HTTPException(status_code=422, detail=f"TT2 too early; earliest is {min_date.isoformat()}")

    row = MaternalVaccination(
        mother_id=mom.id,
        pregnancy_id=preg.id,
        vaccine_code=payload.vaccine_code,
        dose_label=payload.dose_label,
        given_date=payload.given_date,
        gestational_weeks=payload.gestational_weeks,
        hospital_id=payload.hospital_id,
        batch_no=payload.batch_no,
        provider=payload.provider or f"midwife:{current_midwife.id}",
        notes=payload.notes
    )
    db.add(row)
    try:
        db.commit()
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=409, detail="Duplicate vaccine/dose for this pregnancy") from e
    db.refresh(row)
    return row

@app.get("/midwives/anc/vaccinations/{mother_id}/history", response_model=List[MaternalVaccinationOut], tags=["Midwives"])
def midwife_view_anc_history(mother_id: str,
                             limit: int = Query(100, ge=1, le=500),
                             current_midwife: models.Midwife = Depends(require_midwife),
                             db: Session = Depends(get_db)):
    mom = db.execute(select(PregnantMother).where(PregnantMother.id == mother_id)).scalar_one_or_none()
    if not mom:
        raise HTTPException(404, "Mother not found")
    if mom.district and current_midwife.district and mom.district.lower() != current_midwife.district.lower():
        raise HTTPException(403, "You can only view mothers in your district")

    rows = db.execute(
        select(MaternalVaccination)
        .where(MaternalVaccination.mother_id == mother_id)
        .order_by(MaternalVaccination.given_date.desc(), MaternalVaccination.created_at.desc())
        .limit(limit)
    ).scalars().all()
    return rows
class PregnancyCloseIn(BaseModel):
    delivered_date: date | None = None
    note: str | None = None

@app.post("/anc/pregnancies/close", response_model=schemas.PregnancyOut)
def close_pregnancy(
    pregnancy_id: UUID_t,             # ← not sqlalchemy.dialects.postgresql.UUID
    db: Session = Depends(get_db),
    current: PregnantMother = Depends(get_current_mother),
):
    preg = db.execute(
        select(Pregnancy).where(Pregnancy.id == pregnancy_id, Pregnancy.mother_id == current.id)
    ).scalar_one_or_none()
    if not preg:
        raise HTTPException(404, "Pregnancy not found")

    if preg.status == "closed":
        return PregnancyOut.model_validate(preg)

    preg.status = "closed"
    # If you have columns like delivered_date / notes, set them here
    # preg.delivered_date = payload.delivered_date
    # preg.notes = payload.note
    db.add(preg); db.commit(); db.refresh(preg)
    return PregnancyOut.model_validate(preg)
# -----------------------------------------------------------------------------
# End of combined_main.py
# -----------------------------------------------------------------------------
