from pydantic import BaseModel, EmailStr, ConfigDict, field_validator,Field, constr, StringConstraints
from typing import Literal, Optional, List, Dict, Annotated
from datetime import date, datetime
from uuid import UUID
from pydantic import ConfigDict
from typing_extensions import Annotated

PhoneStr = Annotated[str, Field(min_length=9, max_length=15)]
# ---------------- Parent Schemas ----------------
class ParentCreate(BaseModel):
    name: str
    email: EmailStr
    password: str
    phone: Optional[str] = None
    dob: date
    age: int
    address: str
    province: str
    district: str
    hospital: str



class ParentResponse(BaseModel):
    id: int
    name: str
    email: EmailStr
    phone: Optional[str] = None
    dob: date
    age: int
    address: str
    province: str
    district: str
    hospital: str
    created_at: Optional[date] = None

    model_config = {"from_attributes": True}

# ---------------- Child Schemas ----------------
class ChildCreate(BaseModel):
    parent_id: int
    full_name: str
    dob: date
    gender: str
    nic_or_brf: Optional[str] = None

class ChildResponse(BaseModel):
    id: int
    parent_id: int
    full_name: str
    dob: date
    gender: str
    nic_or_brf: Optional[str] = None
    qr_code_url: Optional[str] = None

    model_config = {"from_attributes": True}

# ---------------- Baby Weight Schemas ----------------
class BabyWeightCreate(BaseModel):
    child_id: int
    month: int
    weight_kg: float
    recorded_date: Optional[date] = None
    notes: Optional[str] = None
    recorded_by: Optional[str] = None

class BabyWeightResponse(BaseModel):
    id: int
    child_id: int
    month: int
    weight_kg: float
    predicted_weight: Optional[float] = None
    status: Optional[str] = None
    recorded_date: date
    notes: Optional[str] = None
    recorded_by: Optional[str] = None
    is_predicted: Optional[bool] = None

    model_config = {"from_attributes": True}

class WeightPredictionDetail(BaseModel):
    month: int
    predicted_weight: float
    status: Optional[str] = None

class BabyWeightWithPredictionResponse(BaseModel):
    recorded: Optional[BabyWeightResponse] = None
    next_prediction: Optional[WeightPredictionDetail] = None

    model_config = {"from_attributes": True}

# ---------------- Vaccine Schemas ----------------
class VaccineCreate(BaseModel):
    code: str
    display_name: str
    notes: Optional[str] = None

class VaccineResponse(BaseModel):
    id: int
    code: str
    display_name: str
    notes: Optional[str] = None

    model_config = {"from_attributes": True}

class VaccineDoseResponse(BaseModel):
    id: int
    vaccine_id: Optional[int] = None
    dose_number: int
    target_age_months: int
    total_doses_in_series: int
    recommended_label: Optional[str] = None

    model_config = {"from_attributes": True}

# ---------------- Vaccination Record Schemas ----------------
class VaccinationRecordCreate(BaseModel):
    child_id: int
    vaccine_dose_id: int
    status: str
    administered_date: Optional[date] = None
    next_due_date: Optional[date] = None
    reminder_enabled: Optional[bool] = None
    doctor: Optional[str] = None
    doctor_notes: Optional[str] = None
    hospital: Optional[str] = None

class VaccinationRecordResponse(BaseModel):
    id: int
    child_id: int
    vaccine_dose_id: int
    status: str
    administered_date: Optional[date] = None
    next_due_date: Optional[date] = None
    reminder_enabled: Optional[bool] = None
    doctor: Optional[str] = None
    doctor_notes: Optional[str] = None
    hospital: Optional[str] = None

    model_config = {"from_attributes": True}

# ------------ Vaccination API Schemas (for endpoints) ------------
class VaccinationsGenerateIn(BaseModel):
    child_id: int
    overwrite_existing_uncompleted: bool = False

class VaccinationNextOut(BaseModel):
    record_id: int
    vaccine_name: Optional[str] = None
    dose_label: Optional[str] = None
    effective_due_date: Optional[date] = None
    status: str  # UI-only ("pending" | "due" | "overdue" | "completed")

class VaccinationUpcomingOut(VaccinationNextOut):
    pass

class VaccinationCompleteIn(BaseModel):
    record_id: int
    administered_date: Optional[date] = None
    doctor: Optional[str] = None
    hospital: Optional[str] = None
    note: Optional[str] = None

class VaccinationSkipIn(BaseModel):
    record_id: int
    reason: Optional[str] = None
    note: Optional[str] = None

class VaccinationRescheduleIn(BaseModel):
    # we will implement reschedule by updating next_due_date
    record_id: int
    new_date: date
    note: Optional[str] = None

# ---------- Nested: Service Area ----------
class ServiceArea(BaseModel):
    district: str
    ds_division: Optional[str] = None
    postal_code: Optional[str] = None

# ---------- Midwife Auth Schemas ----------
class MidwifeSignupIn(BaseModel):
    # Matches your list exactly
    full_name: str            # Name
    nic: str                  # NIC
    phone: str                # Mobile number
    email: EmailStr           # Email
    service_id: str           # Service ID
    service_area: ServiceArea # District / DSD / Postal
    password: str             # Needed for login/JWT

    @field_validator("nic")
    @classmethod
    def validate_nic(cls, v: str) -> str:
        # Sri Lanka NIC: 9 digits + V/X (old), or 12 digits (new)
        import re
        if not re.fullmatch(r"(?:\d{9}[VvXx]|\d{12})", v.strip()):
            raise ValueError("NIC must be 9 digits + V/X or 12 digits (e.g., 200012345678)")
        return v.strip()

    @field_validator("phone")
    @classmethod
    def normalize_phone(cls, v: str) -> str:
        # Keep simple: digits + optional leading +; strip spaces/hyphens
        p = "".join(ch for ch in v if ch.isdigit() or ch == "+")
        if len(p.replace("+", "")) < 9:
            raise ValueError("Mobile number looks too short")
        return p

class MidwifeResponse(BaseModel):
    id: int
    full_name: str
    email: EmailStr
    phone: Optional[str] = None
    nic: str
    service_id: str
    service_area: ServiceArea
    created_at: Optional[date] = None
    model_config = ConfigDict(from_attributes=True)

class MidwifeLoginIn(BaseModel):
    email: EmailStr
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"



class MotherSignupIn(BaseModel):
    name: str = Field(min_length=2)
    password: str = Field(min_length=6)
    email: EmailStr                         # REQUIRED now
    nic: str                                # REQUIRED now
    phone: Optional[PhoneStr] = None        # optional
    dob: Optional[str] = None
    address: Optional[str] = None
    province: Optional[str] = None
    district: Optional[str] = None
    hospital_name: str                      # REQUIRED (must exist in DB)

class MotherLoginIn(BaseModel):
    email: EmailStr                         # email-only login
    password: str

class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"

class PregnantMotherOut(BaseModel):
    id: UUID
    name: str
    phone: Optional[str] = None
    email: Optional[EmailStr] = None
    province: Optional[str] = None
    district: Optional[str] = None
    hospital_id: Optional[int] = None
    hospital_name: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)

class RiskPredictIn(BaseModel):
    age: float = Field(gt=0)
    systolicBP: float
    diastolicBP: float
    BS: float
    BodyTemp: float
    heartRate: float

class RiskPredictOut(BaseModel):
    risk: str
    probabilities: Optional[Dict[str, float]] = None
    model_version: str
    trained_at: Optional[str] = None
    record_id: Optional[str] = None  # if you save to DB, include the new row id

    model_config = ConfigDict(from_attributes=True)

class PregnancyCreate(BaseModel):
    lmp_date: date
    edd: date | None = None

class PregnancyOut(BaseModel):
    id: UUID                 # or: str
    mother_id: UUID          # or: str
    lmp_date: date
    edd: date | None = None
    status: str
    created_at: datetime | None = None
    model_config = ConfigDict(from_attributes=True)  # Pydantic v2: replaces orm_mode

# >>> ADDED <<<
class PregnancyStartIn(BaseModel):
    lmp_date: date
    edd: Optional[date] = None

class PregnancyCloseIn(BaseModel):
    reason: Optional[str] = None
# <<< ADDED <<<

VaccineCode = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
DoseLabel   = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

class MaternalVaccinationCreate(BaseModel):
    vaccine_code: VaccineCode          # 'TT' or 'COVID19'
    dose_label:  DoseLabel             # 'TT1','TT2', etc.
    given_date: date
    gestational_weeks: Optional[int] = Field(None, ge=0, le=45)
    hospital_id: Optional[int] = None
    batch_no: Optional[str] = None
    provider: Optional[str] = None
    notes: Optional[str] = None

class MaternalVaccinationOut(BaseModel):
    id: UUID                       # was str
    vaccine_code: str
    dose_label: str
    given_date: date
    gestational_weeks: Optional[int] = None
    hospital_id: Optional[int] = None
    batch_no: Optional[str] = None
    provider: Optional[str] = None
    notes: Optional[str] = None
    created_at: datetime           # was date

    model_config = ConfigDict(from_attributes=True)

class TTStatusOut(BaseModel):
    lifetime_tt_count: int
    this_pregnancy_tt_count: int
    last_tt1_date: Optional[date] = None
    tt2_earliest_date: Optional[date] = None
    recommended_next: Optional[str] = None  # 'TT1','TT2','Protected'
