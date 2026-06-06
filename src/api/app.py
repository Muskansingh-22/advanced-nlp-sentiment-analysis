from fastapi import FastAPI
from pydantic import BaseModel

from src.inference.predictor import predict_sentiment

app = FastAPI()

class ReviewRequest(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Sentiment Analysis API Running"}

@app.post("/predict")
def predict(data: ReviewRequest):
    result = predict_sentiment(data.text)
    return result

@app.get("/health")
def health():
    return {"status": "healthy"}