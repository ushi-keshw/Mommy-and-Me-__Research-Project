import pandas as pd
from typing import Tuple
from passlib.context import CryptContext
import os
from datetime import datetime, timedelta, timezone
from jose import jwt

# --- password hashing ---
_pwd = CryptContext(schemes=["bcrypt"], deprecated="auto")
def hash_password(password: str) -> str: return _pwd.hash(password)
def verify_password(plain_password: str, hashed_password: str) -> bool: return _pwd.verify(plain_password, hashed_password)

# --- JWT settings ---
JWT_SECRET = os.getenv("JWT_SECRET", "change-me")
JWT_ALG = "HS256"
ACCESS_TOKEN_EXPIRE_MIN = int(os.getenv("ACCESS_TOKEN_EXPIRE_MIN", "1440"))

def create_access_token(data: dict, expires_minutes: int = ACCESS_TOKEN_EXPIRE_MIN) -> str:
    """Create a JWT. Pass payload like {'sub': user_id, 'role': 'mother'}."""
    to_encode = data.copy()
    now = datetime.now(timezone.utc)
    to_encode.update({
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
    })
    return jwt.encode(to_encode, JWT_SECRET, algorithm=JWT_ALG)

def decode_token(token: str) -> dict:
    return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])

# Load WHO data once
WHO_MALE_CSV = "who_male.csv"
WHO_FEMALE_CSV = "who_female.csv"

who_male = pd.read_csv(WHO_MALE_CSV)
who_female = pd.read_csv(WHO_FEMALE_CSV)

def interpolate_who(month: int, who_df: pd.DataFrame) -> Tuple[float, float]:
    if month in who_df['month'].values:
        row = who_df[who_df['month'] == month]
        return row['min_weight'].values[0], row['max_weight'].values[0]

    before = who_df[who_df['month'] < month].sort_values('month').tail(1)
    after = who_df[who_df['month'] > month].sort_values('month').head(1)

    if before.empty or after.empty:
        return None, None

    m1, min1, max1 = before['month'].values[0], before['min_weight'].values[0], before['max_weight'].values[0]
    m2, min2, max2 = after['month'].values[0], after['min_weight'].values[0], after['max_weight'].values[0]

    min_interp = min1 + ((min2 - min1) / (m2 - m1)) * (month - m1)
    max_interp = max1 + ((max2 - max1) / (m2 - m1)) * (month - m1)

    return round(min_interp, 2), round(max_interp, 2)

def get_weight_status(month: int, weight: float, gender: str) -> str:
    who_df = who_male if gender.lower() == "male" else who_female
    min_w, max_w = interpolate_who(month, who_df)

    if min_w is None or max_w is None:
        return "unknown"
    elif weight < min_w:
        return "underweight"
    elif weight > max_w:
        return "overweight"
    else:
        return "within_range"
