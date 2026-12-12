"""Find-similar-tracks API.

Run:  uvicorn app.main:app --reload
Model file is read from MODEL_PATH (default models/bundle.joblib).
"""
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.bundle import load_bundle, predict_one

MODEL_PATH = os.environ.get("MODEL_PATH", "models/bundle.joblib")

app = FastAPI(title="Music Mood Map", version="1.0")
state = {"bundle": None}


def get_bundle():
    if state["bundle"] is None and os.path.exists(MODEL_PATH):
        state["bundle"] = load_bundle(MODEL_PATH)
    return state["bundle"]


class Track(BaseModel):
    acousticness: float = Field(ge=0, le=1)
    danceability: float = Field(ge=0, le=1)
    energy: float = Field(ge=0, le=1)
    instrumentalness: float = Field(ge=0, le=1)
    liveness: float = Field(ge=0, le=1)
    speechiness: float = Field(ge=0, le=1)
    tempo: float = Field(gt=0, le=300)
    valence: float = Field(ge=0, le=1)
    k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": get_bundle() is not None}


@app.post("/predict")
def predict(track: Track):
    bundle = get_bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail="model file not found")
    values = track.model_dump()
    k = values.pop("k")
    result = predict_one(bundle, values, k_similar=k)
    result["note"] = ("Similarity is by sound only. Popularity is not used, "
                      "so results can differ from a normal recommender.")
    return result
