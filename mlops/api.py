"""FastAPI inference service with health and readiness endpoints."""
from __future__ import annotations
import json
import os
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.mlops.data import FEATURES

MODEL_PATH=Path(os.getenv("MODEL_PATH","artifacts/model.joblib"))
META_PATH=Path(os.getenv("MODEL_METADATA_PATH","artifacts/model_metadata.json"))
app=FastAPI(title="Enterprise MLOps Inference API",version="1.0.0",description="Synthetic retention-risk model serving demonstration.")
class CustomerSnapshot(BaseModel):
    tenure_months:int=Field(ge=1,le=240)
    monthly_charges:float=Field(gt=0,le=1000)
    support_tickets_90d:int=Field(ge=0,le=50)
    payment_failures_90d:int=Field(ge=0,le=20)
    usage_change_pct:float=Field(ge=-100,le=200)
    contract_type:str=Field(pattern="^(monthly|annual|two_year)$")
    payment_method:str=Field(pattern="^(card|bank_transfer|wallet)$")
    region:str=Field(pattern="^(north|south|east|west)$")

_model=None
_metadata={}
def load_model():
    global _model,_metadata
    if _model is None:
        if not MODEL_PATH.exists(): raise FileNotFoundError("Model artefact missing. Run python -m mlops.train first.")
        _model=joblib.load(MODEL_PATH)
        if META_PATH.exists(): _metadata=json.loads(META_PATH.read_text(encoding="utf-8"))
    return _model
@app.get("/health")
def health(): return {"status":"ok"}
@app.get("/ready")
def ready():
    try: load_model(); return {"ready":True,"model_version":"1.0.0"}
    except Exception as exc: raise HTTPException(status_code=503,detail=str(exc)) from exc
@app.post("/predict")
def predict(snapshot:CustomerSnapshot):
    try: model=load_model()
    except Exception as exc: raise HTTPException(status_code=503,detail=str(exc)) from exc
    frame=pd.DataFrame([{k:getattr(snapshot,k) for k in FEATURES}])
    probability=float(model.predict_proba(frame)[0,1])
    return {"risk_probability":probability,"model_version":"1.0.0","decision":"human_review_required","notice":"Synthetic demo output; not a decision or evidence of customer behaviour."}
