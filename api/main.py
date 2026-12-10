from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import joblib

from fastapi import FastAPI
from pydantic import BaseModel

# Create FastAPI application
app = FastAPI(title="Dota 2 Match Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://127.0.0.1:8001",
    "http://localhost:8001"
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model = joblib.load("models/logistic_regression_tuned.pkl")

# Get the original feature column names
feature_columns = list(
    pd.read_csv("data/dota2Train.csv", nrows=0)
    .drop(columns=["win"]).columns
)

# Input format
class MatchData(BaseModel):
    clusterid: int
    gamemode: int
    gametype: int
    heroes: list[int]


# Home route
@app.get("/")
def home():
    return {"message": "Dota 2 Prediction API is working!"}


# Prediction route
@app.post("/predict")
def predict(data: MatchData):

    if len(data.heroes) != 113:
        return {
            "error": "Please provide exactly 113 hero values."
        }

    # Prepare input in the correct column order
    values = [
        data.clusterid,
        data.gamemode,
        data.gametype
    ] + data.heroes

    input_data = pd.DataFrame(
        [values],
        columns=feature_columns
    )

    # Make prediction
   
    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    probability_by_class = dict(zip(model.classes_, probabilities))

    radiant_chance = round(float(probability_by_class[1]) * 100, 2)
    dire_chance = round(float(probability_by_class[-1]) * 100, 2)

    if prediction == 1:
        result = "Radiant Wins"
    else:
        result = "Dire Wins"

    return {
    "prediction": prediction,
    "result": result,
    "radiant_probability": radiant_chance,
    "dire_probability": dire_chance
}

