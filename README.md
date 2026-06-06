# Advanced Deep Learning Sales Forecasting

## Objective

Predict future supermarket sales using LSTM Deep Learning.

## Features

- Data preprocessing pipeline
- LSTM forecasting model
- FastAPI deployment
- Docker containerization
- Monitoring and logging
- Unit testing

## Run

pip install -r requirements.txt

python src/training/train.py

uvicorn src.api.main:app --reload