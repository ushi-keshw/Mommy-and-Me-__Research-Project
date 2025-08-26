# app/advice.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Any, Dict
import json, httpx, ollama
import re

# === Your predictor integration ===
USE_HTTP_PREDICT = True
PREDICT_URL = "http://localhost:8000/predict"  # if you call your /predict via HTTP

try:
    # Prefer direct import if you have a local function
    from predict import predict_core  # optional local function; not used when USE_HTTP_PREDICT=True
except Exception:
    predict_core = None

# === Suggestions (from step 3) ===
from suggestions import SuggestRequest, suggest

router = APIRouter()
MODEL_NAME = "llama2"  # <<<<<<<<<< use your installed model here

class AdviceRequest(BaseModel):
    age_months: int
    gender: str
    weights: list[float]  # or whatever your predict needs

class AdviceResponse(BaseModel):
    message: str
    raw: Dict[str, Any]

SYSTEM_PROMPT = (
    "You format caregiver guidance from a JSON payload.\n"
    "Allowed: brief greeting and emojis 😊👍\n"
    "Not allowed: writing 'N/A' anywhere.\n"
    "If a section is missing in JSON, simply OMIT it (no placeholder text).\n"
    "Do not invent advice; use only the bullets provided in JSON.\n"
    "End with the disclaimer verbatim."
)


def render_with_ollama(suggestions_json: Dict[str, Any]) -> str:
    user_prompt = (
        "Format the following JSON STRICTLY per the OUTPUT RULES. "
        "Do not add any text not present in the JSON. "
        "Return markdown only.\n\n"
        f"```json\n{json.dumps(suggestions_json, ensure_ascii=False, indent=2)}\n```"
    )
    resp = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0, "top_p": 0.1}
    )
    return resp["message"]["content"]


async def run_predict(age_months:int, gender:str, weights:list[float]) -> Dict[str, Any]:
    if not USE_HTTP_PREDICT and predict_core is not None:
        return predict_core(age_months=age_months, gender=gender, weights=weights)
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.post(PREDICT_URL, json={
            "age_months": age_months, "gender": gender, "weights": weights
        })
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"/predict failed: {r.text}")
            return r.json()
    
    def _remove_na_lines(text: str) -> str:
        lines = text.splitlines()
        keep = []
        na_pattern = re.compile(r'^\s*(?:[*_]{0,2})\s*n\s*/?\s*a\s*(?:[*_]{0,2})\s*$', re.IGNORECASE)
        for ln in lines:
            if na_pattern.match(ln):
                continue
            keep.append(ln)
        # collapse runs of >1 blank lines
        out = []
        prev_blank = False
        for ln in keep:
            blank = (ln.strip() == "")
            if blank and prev_blank:
                continue
            out.append(ln)
            prev_blank = blank
        return "\n".join(out).strip()

@router.post("/advice", response_model=AdviceResponse)
async def advice(req: AdviceRequest):
    pred = await run_predict(req.age_months, req.gender, req.weights)
    status = pred.get("status")
    if not status:
        raise HTTPException(status_code=500, detail="Prediction missing 'status'")

    sug = suggest(SuggestRequest(
        age_months=req.age_months,
        gender=req.gender,
        status=status,
        z_score=pred.get("z_score")
    ))

    # Try Ollama; fallback to plain bullets if Ollama fails
    try:
        final_text = render_with_ollama(sug.model_dump())
    except Exception as e:
        cats = sug.categories
        lines = []
        for k, items in cats.items():
            lines.append(f"**{k.capitalize()}**")
            lines += [f"- {it}" for it in items]
        if sug.followups:
            lines.append("**Next steps**")
            lines += [f"- {x}" for x in sug.followups]
        lines.append(f"\n_{sug.disclaimer}_")
        final_text = "\n".join(lines)

    return AdviceResponse(
        message=final_text,
        raw={"prediction": pred, "suggestions": sug.model_dump()}
    )

