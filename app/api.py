# app/api.py
import os, json, joblib
from fastapi import FastAPI
from pydantic import BaseModel
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from app.preprocess import clean_review

ART_DIR = os.getenv("ART_DIR", "artifacts")
MAX_LEN = int(os.getenv("MAX_LEN", "100"))  # must match training

model = load_model(os.path.join(ART_DIR, "sentiment_model.h5"))
tokenizer = joblib.load(os.path.join(ART_DIR, "tokenizer.pkl"))
label_map = json.load(open(os.path.join(ART_DIR, "label_map.json")))

app = FastAPI(title="LSTM + Word2Vec Sentiment API", version="1.0.0")


class ReviewIn(BaseModel):
    text: str


class SentimentOut(BaseModel):
    sentiment: str
    prob_positive: float


@app.get("/health")
def health():
    return {"status": "ok", "artifacts_loaded": True}


@app.post("/predict", response_model=SentimentOut)
def predict(payload: ReviewIn):
    cleaned = clean_review(payload.text)
    seq = tokenizer.texts_to_sequences([cleaned])
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    proba_pos = float(model.predict(pad)[0, 1])
    label = "positive" if proba_pos >= 0.5 else "negative"
    return {"sentiment": label, "prob_positive": proba_pos}
