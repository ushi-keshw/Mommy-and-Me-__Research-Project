# app/suggestions.py
from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import Dict, List

router = APIRouter()

class SuggestRequest(BaseModel):
    age_months: int = Field(ge=0, le=60)
    gender: str                 # "male" | "female"
    status: str                 # "underweight" | "within_range" | "overweight"
    z_score: float | None = None

class SuggestResponse(BaseModel):
    age_bucket: str
    status: str
    categories: Dict[str, List[str]]
    followups: List[str]
    disclaimer: str

def bucket(m: int) -> str:
    if m <= 5:  return "0-5m"
    if m <= 8:  return "6-8m"
    if m <= 11: return "9-11m"
    if m <= 23: return "12-23m"
    return "24-59m"

RULES: Dict[str, Dict[str, Dict[str, List[str]]]] = {
    "0-5m": {
        "underweight": {
            "feeding": [
                "Breastfeed on demand; check latch/positioning if feeds are short or painful.",
                "Track output (about 6+ wet diapers/day is reassuring).",
                "Arrange a weight recheck within 1–2 weeks; offer feeds more frequently if needed."
            ],
            "avoid": [
                "No water, juices, or solids at this age.",
                "Do not delay feeds to ‘stretch’ intervals."
            ],
            "seek_care_if": [
                "Lethargy, fever, poor suck, fewer wet diapers, or weight loss."
            ]
        },
        "overweight": {
            "notes": [
                "Do not restrict human milk or formula at this age.",
                "Confirm correct measurements; keep routine follow-ups."
            ],
            "avoid": ["No cereals in bottles; no juices/sugary drinks."]
        },
        "within_range": {
            "monitor": ["Continue exclusive breastfeeding/formula on demand; routine growth checks."]
        }
    },
    "6-8m": {
        "underweight": {
            "feeding": [
                "Start complementary foods: 2–3 meals/day + breastfeeds/formula.",
                "Include iron-rich foods daily (meat, fish, pulses, iron-fortified cereal).",
                "Increase energy density (add a little oil/ghee to purees); offer one extra snack if appetite allows."
            ]
        },
        "overweight": {
            "feeding": [
                "Offer vegetables, pulses, fruits; avoid juices and sugary drinks.",
                "Use responsive feeding—stop when baby turns away; avoid pressuring to finish."
            ]
        },
        "within_range": { "monitor": ["Stay on schedule; vary textures; keep iron-rich foods in rotation."] }
    },
    "9-11m": {
        "underweight": {
            "feeding": [
                "3–4 meals/day + 1–2 snacks; include energy-dense options (nut/seed pastes if tolerated).",
                "During illness: extra fluids and favourite soft foods; add an extra feed while recovering."
            ]
        },
        "overweight": {
            "feeding": [
                "Avoid juice/sugary snacks; water and milk are the main drinks.",
                "Keep calm, device-free meals; regular meal and snack times."
            ]
        },
        "within_range": { "monitor": ["Balanced variety; encourage self-feeding and textures."] }
    },
    "12-23m": {
        "underweight": {
            "feeding": [
                "Family foods: 3 meals + 2 nutritious snacks; include pulses, eggs, dairy if tolerated.",
                "Continue breastfeeding if applicable; consider fortified foods where available."
            ],
            "activity": ["Plenty of active play each day; outdoor time when possible."]
        },
        "overweight": {
            "feeding": [
                "Water and milk as main drinks; avoid sugar-sweetened beverages.",
                "Serve child-sized portions; avoid force-feeding or grazing all day."
            ],
            "activity": ["Active play daily; limit sedentary time and screens."]
        },
        "within_range": { "monitor": ["Balanced family meals; routine growth checks."] }
    },
    "24-59m": {
        "underweight": {
            "feeding": [
                "3 meals + 2 healthy snacks; prioritize nutrient-dense foods.",
                "If weight z-score is very low (e.g., < -3), arrange prompt clinical review."
            ],
            "activity": ["~180 minutes/day of varied physical activity across the day."]
        },
        "overweight": {
            "feeding": [
                "No sugar-sweetened beverages; offer fruits/veg first; avoid constant snacking.",
                "Stick to regular meal/snack times; avoid eating in front of screens."
            ],
            "activity": ["Aim for ~180 min/day activity (including energetic play)."],
            "screens": ["Keep recreational screen time low (often ≤ ~1 hour/day for ages 2–4)."]
        },
        "within_range": { "monitor": ["Keep consistent routines for meals, sleep, and play."] }
    }
}

DISCLAIMER = ("General information only, not a diagnosis. "
              "If warning signs appear or growth trends outside the healthy range continue, "
              "please consult a pediatric professional.")

@router.post("/suggest", response_model=SuggestResponse)
def suggest(req: SuggestRequest):
    b = bucket(req.age_months)
    block = RULES[b].get(req.status, {})
    followups = []
    if req.status == "underweight" and (req.z_score is not None and req.z_score < -3):
        followups.append("This may be severe underweight; please seek urgent clinical review.")
    return SuggestResponse(
        age_bucket=b,
        status=req.status,
        categories=block or {"monitor": ["Keep routine growth monitoring."]},
        followups=followups,
        disclaimer=DISCLAIMER
    )
