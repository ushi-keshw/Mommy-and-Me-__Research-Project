from datetime import date
from sqlalchemy import Column, Integer, String, Date, ForeignKey, Text, Boolean, Float,DateTime, func
from sqlalchemy.orm import relationship
from database import Base
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.schema import UniqueConstraint, CheckConstraint
import uuid




class Parent(Base):
    __tablename__ = "parents"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, nullable=False)
    password = Column(String, nullable=False)
    phone = Column(String, nullable=True)
    dob = Column(Date, nullable=False)
    age = Column(Integer, nullable=False)
    address = Column(String, nullable=False)
    province = Column(String, nullable=False)
    district = Column(String, nullable=False)
    hospital = Column(String, nullable=False)
    created_at = Column(Date, default=date.today)

    children = relationship("Child", back_populates="parent")

class Child(Base):
    __tablename__ = "children"

    id = Column(Integer, primary_key=True, index=True)
    parent_id = Column(Integer, ForeignKey("parents.id"), nullable=False)
    full_name = Column(String, nullable=False)
    dob = Column(Date, nullable=False)
    gender = Column(String, nullable=False)
    nic_or_brf = Column(String, nullable=True)
    qr_code_url = Column(String, nullable=True)
    qr_token    = Column(String(64), unique=True, index=True, nullable=True)

    parent = relationship("Parent", back_populates="children")
    weights = relationship("BabyWeight", back_populates="child")
    vaccination_records = relationship("VaccinationRecord", back_populates="child")

class BabyWeight(Base):
    __tablename__ = "baby_weights"

    id = Column(Integer, primary_key=True, index=True)
    child_id = Column(Integer, ForeignKey("children.id"), nullable=False)
    month = Column(Integer, nullable=False)
    weight_kg = Column(Float, nullable=False)
    predicted_weight = Column(Float, nullable=True)
    status = Column(String, nullable=True)
    recorded_date = Column(Date, default=date.today)
    notes = Column(Text, nullable=True)
    recorded_by = Column(String, nullable=True)  # "user" or "prediction"
    is_predicted = Column(Boolean, default=False)

    child = relationship("Child", back_populates="weights")

class Vaccine(Base):
    __tablename__ = "vaccines"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String, unique=True, nullable=False)
    display_name = Column(String, nullable=False)
    notes = Column(Text, nullable=True)

    doses = relationship("VaccineDose", back_populates="vaccine")

class VaccineDose(Base):
    __tablename__ = "vaccine_doses"
    id = Column(Integer, primary_key=True)
    vaccine_id = Column(Integer, ForeignKey("vaccines.id", ondelete="CASCADE"), nullable=False)
    dose_number = Column(Integer, nullable=False)
    target_age_months = Column(Integer, nullable=False)
    recommended_label = Column(String(100))           # keep if you already have it
    total_doses_in_series = Column(Integer, nullable=False)
    code = Column(String(50))                         # keep if present
    label = Column(String(100))                       # keep if present

    # 👉 ensure this exists in the ORM (DB already has it)
    gender_requirement = Column(String(10), nullable=False, default="any")

    vaccine = relationship("Vaccine", back_populates="doses")

    __table_args__ = (
        UniqueConstraint("vaccine_id", "dose_number"),
        CheckConstraint("gender_requirement IN ('any','male','female')"),
    )


class VaccinationRecord(Base):
    __tablename__ = "vaccination_records"

    id = Column(Integer, primary_key=True, index=True)
    child_id = Column(Integer, ForeignKey("children.id"), nullable=False)
    vaccine_dose_id = Column(Integer, ForeignKey("vaccine_doses.id"), nullable=False)
    status = Column(String, nullable=False)
    administered_date = Column(Date, nullable=True)
    next_due_date = Column(Date, nullable=True)
    reminder_enabled = Column(Boolean, default=True)
    doctor = Column(String, nullable=True)
    doctor_notes = Column(Text, nullable=True)
    hospital = Column(String, nullable=True)

    child = relationship("Child", back_populates="vaccination_records")
    vaccine_dose = relationship("VaccineDose", back_populates=None)

class Midwife(Base):
    __tablename__ = "midwives"
    id = Column(Integer, primary_key=True, index=True)

    # Identity & contact
    full_name = Column(String(100), nullable=False)
    email = Column(String(255), unique=True, nullable=False, index=True)
    phone = Column(String(30))  # mobile number

    # New fields from your requirements
    nic = Column(String(12), nullable=False, unique=True, index=True)
    service_id = Column(String(50), nullable=False, unique=True, index=True)

    # Service area
    district = Column(String(100), nullable=False)
    ds_division = Column(String(150))      # Divisional Secretariat Division
    postal_code = Column(String(10))

    # Security
    password_hash = Column(String(255), nullable=False)

    created_at = Column(DateTime, server_default=func.now())

class PregnantMother(Base):
    __tablename__ = "pregnant_mothers"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String, nullable=False)
    phone = Column(String, unique=True)
    email = Column(String, unique=True)
    nic = Column(String)
    address = Column(String)
    province = Column(String)
    district = Column(String)
    hospital_id = Column(Integer, ForeignKey("hospitals.id", ondelete="SET NULL"))
    hashed_password = Column(String, nullable=False)
    dob = Column(Date)

class Hospital(Base):
    __tablename__ = "hospitals"
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    province = Column(String, nullable=False)
    district = Column(String, nullable=False)

class MotherRiskEvent(Base):
    __tablename__ = "mother_risk_events"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    mother_id = Column(
        UUID(as_uuid=True),
        ForeignKey("pregnant_mothers.id", ondelete="CASCADE"),
        nullable=False
    )

    # inputs captured at prediction time
    age = Column(Integer)
    systolic_bp = Column(Float)
    diastolic_bp = Column(Float)
    bs = Column(Float)
    body_temp = Column(Float)
    heart_rate = Column(Float)

    # model output
    predicted_risk = Column(String, nullable=False)
    probabilities = Column(JSONB)  # stores class→prob map as JSON

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # optional: ORM relation back to the mother
    mother = relationship("PregnantMother", backref="risk_events")

class Pregnancy(Base):
    __tablename__ = "pregnancies"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    mother_id = Column(UUID(as_uuid=True), ForeignKey("pregnant_mothers.id"), nullable=False)
    lmp_date = Column(Date, nullable=False)
    edd = Column(Date, nullable=False)
    status = Column(String(20), nullable=False, default="active")  # <-- ensure this exists
    created_at = Column(DateTime, server_default=func.now())

class MaternalVaccineCatalog(Base):
    __tablename__ = "maternal_vaccines_catalog"
    code = Column(String, primary_key=True)                 # 'TT', 'COVID19'
    display_name = Column(String, nullable=False)
    program = Column(String, nullable=False, default="ANC")
    notes = Column(Text)

class MaternalVaccination(Base):
    __tablename__ = "maternal_vaccinations"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    mother_id = Column(UUID(as_uuid=True), ForeignKey("pregnant_mothers.id", ondelete="CASCADE"), nullable=False)
    pregnancy_id = Column(UUID(as_uuid=True), ForeignKey("pregnancies.id", ondelete="SET NULL"))
    vaccine_code = Column(String, ForeignKey("maternal_vaccines_catalog.code"), nullable=False)
    dose_label = Column(String, nullable=False)             # 'TT1','TT2','TT3','TT4','TT5','Booster','Primary'
    given_date = Column(Date, nullable=False)
    gestational_weeks = Column(Integer)
    hospital_id = Column(Integer, ForeignKey("hospitals.id", ondelete="SET NULL"))
    batch_no = Column(String)
    provider = Column(String)
    notes = Column(Text)
    created_at = Column(DateTime, server_default=func.now())
