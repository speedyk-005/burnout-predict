import json
import os
from typing import Literal

import joblib
from fastapi import Body, FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

app = FastAPI()

# Load the trained pipeline (DictVectorizer + XGBClassifier/XGBRegressor)
pipeline = joblib.load("pipeline.bin")

THRESHOLD = 0.47  # Keep in sync with THRESHOLD in train.py


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe for container and platform health checks."""
    return {"status": "ok"}


class StudentFeatures(BaseModel):
    """Enforces the exact feature schema"""

    age: int
    gender: Literal["male", "female"]
    study_hours: float
    class_attendance: float
    tuition: Literal["Yes", "No"]
    assignment_load: float
    sleep_hours: float
    physical_exercise: Literal["Yes", "No"]
    social_media_use: float
    screen_time: float
    family_income_level: Literal["low", "medium", "high"]
    peer_pressure: float
    family_support: float
    university_type: Literal["national", "private", "public"]
    model_config = ConfigDict(extra="forbid")


@app.post("/predict")
def predict(payload: StudentFeatures | list[StudentFeatures] = Body(...)) -> StreamingResponse:
    """Runs inference via an XGBoost pipeline and streams JSONL predictions.

    Args:
        payload: Single student record or batch of records.

    Returns:
        Stream of JSONL records containing prediction and probability.
    """
    if isinstance(payload, StudentFeatures):
        payload = [payload]

    # Convert validated Pydantic models to plain dictionaries for DictVectorizer
    data_dicts = [item.model_dump() for item in payload]

    # Predict probabilities for the positive class (at_risk)
    probabilities = pipeline.predict_proba(data_dicts)[:, 1]

    def generate():
        for prob in probabilities:
            prob = float(prob)
            record = {
                "at_risk": prob >= THRESHOLD,
                "probability": round(prob, 3),
            }
            yield json.dumps(record) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    # Hosting platforms route traffic to the port they inject (Render, Railway, and
    # Cloud Run all set PORT); fall back to 8000 for local runs.
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("predict:app", host="0.0.0.0", port=port)
