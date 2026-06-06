import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.callbacks import EarlyStopping
from src.data_processing.preprocess import load_and_preprocess
from src.data_processing.tokenizer_utils import tokenize_text
from src.models.lstm_model import build_model

def train():

    df = load_and_preprocess(
        "dataset/raw/supermarket_sales.csv"
    )

    X, tokenizer = tokenize_text(df['clean_text'])

    y = df['sentiment']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = build_model(10000)

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=3
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[early_stop]
    )

    model.save("models/sentiment_model.h5")

    predictions = model.predict(X_test)

    print(classification_report(
        y_test,
        predictions.argmax(axis=1)
    ))

if __name__ == "__main__":
    train()