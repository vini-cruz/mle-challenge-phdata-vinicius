from fastapi import FastAPI
from datetime import datetime, timezone
import json
import pickle
import pandas as pd
from pathlib import Path

from app.schemas import HouseFeatures

app = FastAPI(title="House Price Prediction API")

# load models and data
MODEL_PATH = Path("model/model.pkl")
FEATURES_PATH = Path("model/model_features.json")
DEMOGRAPHICS_PATH = Path("data/zipcode_demographics.csv")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(FEATURES_PATH, "r") as f:
    model_features = json.load(f)

demographics_df = pd.read_csv(DEMOGRAPHICS_PATH, dtype={"zipcode": str})


# test if inputs are being loaded
@app.get("/debug")
def debug():
    return {"model_loaded": model is not None, "features_count": len(model_features), "demographics_rows": len(demographics_df)}


# API
@app.get("/")
def root():
    return {"message": "API is running"}


@app.post("/predict")
def predict(features: HouseFeatures):
    # converting pydantic model to dictionary
    input_dict = features.model_dump()

    # create a df with only one row
    input_df = pd.DataFrame([input_dict])

    # make sure that the zipcode is string for the merge
    input_df["zipcode"] = input_df["zipcode"].astype(str)

    # merge with demographics and drop zipcode just like in the training data
    df_merged = input_df.merge(demographics_df, how="left", on="zipcode").drop(columns="zipcode")

    # reorder columns so it mathces the training data
    df_merged = df_merged[model_features]

    # run prediction
    prediction = model.predict(df_merged)[0]
    
    return {
        "predicted_price": float(prediction),
        "zipcode": features.zipcode,
        "model_version": "1.0",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }
