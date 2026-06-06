import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("models/sentiment_model.h5")

with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

def predict_sentiment(text):

    seq = tokenizer.texts_to_sequences([text])

    padded = pad_sequences(
        seq,
        maxlen=100,
        padding='post'
    )

    prediction = model.predict(padded)

    class_id = np.argmax(prediction)

    confidence = float(np.max(prediction))

    return {
        "sentiment": LABELS[class_id],
        "confidence": confidence
    }