# predict.py  (stub only for the editor; runtime uses /predict via HTTP)
import os
from datetime import datetime, timezone
from typing import List, Dict, Any
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

# Where the trained model will be saved
RISK_MODEL_PATH = os.getenv("RISK_MODEL_PATH", "models/risk_model.pkl")

# Feature names the model expects
RISK_FEATURES = ["age", "systolicBP", "diastolicBP", "BS", "BodyTemp", "heartRate"]
RISK_LABEL = "risk_level"

# Allow small variations in CSV column names
_RENAME_CANDIDATES = {
    "Age": "age",
    "SystolicBP": "systolicBP",
    "DiastolicBP": "diastolicBP",
    "BodyTemp": "BodyTemp",
    "HeartRate": "heartRate",
    "RiskLevel": "risk_level",
    "risk": "risk_level",
    "risk level": "risk_level",
    "bodytemp": "BodyTemp",
    "heartrate": "heartRate",
}

def predict_core(age_months: int, gender: str, weights: List[float]) -> Dict[str, Any]:
    # Not used when USE_HTTP_PREDICT=True in advice.py
    return {"status": "within_range", "z_score": None}

def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for src, dst in _RENAME_CANDIDATES.items():
        if src in df.columns:
            rename[src] = dst
    return df.rename(columns=rename)

def train_risk_model(csv_path: str) -> Dict[str, Any]:
    """Train a classifier, save to RISK_MODEL_PATH, and return metrics."""
    df = pd.read_csv(csv_path)
    df = _standardize_columns(df)

    missing = [c for c in RISK_FEATURES + [RISK_LABEL] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    df = df[RISK_FEATURES + [RISK_LABEL]].copy()
    df = df.dropna(subset=[RISK_LABEL])
    if df.empty:
        raise ValueError("No labeled rows after cleaning.")

    # numeric coercion
    for c in RISK_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # --- NEW: auto-convert BodyTemp if looks like Fahrenheit (median > 60) ---
    med_bt = df["BodyTemp"].median(skipna=True)
    if pd.notna(med_bt) and med_bt > 60:
        df["BodyTemp"] = (df["BodyTemp"] - 32.0) * 5.0 / 9.0  # °F -> °C

    # simple plausibility filters (tweakable)
    df = df[
        (df["age"].between(12, 55, inclusive="both")) &
        (df["systolicBP"].between(70, 220)) &
        (df["diastolicBP"].between(40, 140)) &
        # --- CHANGED: allow much lower BS so mmol/L values (e.g., 6–19) aren't dropped ---
        (df["BS"].between(2, 600)) &
        (df["BodyTemp"].between(30, 43)) &
        (df["heartRate"].between(30, 220))
    ].dropna()

    # label encode
    le = LabelEncoder()
    y = le.fit_transform(df[RISK_LABEL].astype(str))
    X = df[RISK_FEATURES]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    pre = ColumnTransformer([("num", num_pipe, RISK_FEATURES)], remainder="drop")

    clf = Pipeline([
        ("pre", pre),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced_subsample",
        )),
    ])

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    f1 = f1_score(y_val, y_pred, average="macro")
    report = classification_report(
        y_val, y_pred, target_names=list(le.classes_), output_dict=True
    )

    os.makedirs(os.path.dirname(RISK_MODEL_PATH), exist_ok=True)
    joblib.dump(
        {
            "pipeline": clf,
            "label_encoder": le,
            "features": RISK_FEATURES,
            "label_name": RISK_LABEL,
            "classes": list(le.classes_),
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "metrics": {"f1_macro": float(f1), "report": report},
            "version": "risk-v1",
        },
        RISK_MODEL_PATH,
    )

    return {"f1_macro": float(f1), "classes": list(le.classes_), "model_path": RISK_MODEL_PATH}

def _load_risk_model():
    if not os.path.exists(RISK_MODEL_PATH):
        raise FileNotFoundError(f"Risk model not found at {RISK_MODEL_PATH}. Train it first.")
    return joblib.load(RISK_MODEL_PATH)

def predict_risk_one(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Predict risk for one sample dict; returns risk label + class probabilities."""
    art = _load_risk_model()
    clf = art["pipeline"]
    le: LabelEncoder = art["label_encoder"]
    features: List[str] = art["features"]

    # normalize keys (accept Age/SystolicBP/etc.)
    s = {**sample}
    for src, dst in _RENAME_CANDIDATES.items():
        if src in s and dst not in s:
            s[dst] = s.pop(src)

    # build a DataFrame so ColumnTransformer can select by column names
    row_df = pd.DataFrame([ {c: float(s.get(c, np.nan)) for c in features} ])

    pred = clf.predict(row_df)[0]
    label = le.inverse_transform([pred])[0]

    probs = None
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(row_df)[0]
        probs = {le.classes_[i]: float(p[i]) for i in range(len(le.classes_))}


    return {
        "risk": str(label),
        "probabilities": probs,
        "model_version": art.get("version", "risk-v1"),
        "trained_at": art.get("trained_at"),
    }
