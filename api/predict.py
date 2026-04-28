from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from src.predict import predict

app = FastAPI(
    title="🌸 Iris Flower Classifier API",
    description="Predict iris flower type using ML model",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    features: list[float]
    
    class Config:
        json_schema_extra = {
            "example": {
                "features": [5.1, 3.5, 1.4, 0.2]
            }
        }

class PredictResponse(BaseModel):
    label_id: int
    flower_name: str
    probabilities: dict

@app.get("/")
def home():
    return {"message": "🌸 Iris Classifier API is running!"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    try:
        result = predict(req.features)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))