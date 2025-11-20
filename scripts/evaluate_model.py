import pandas as pd
import pickle
import json
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import numpy as np

# paths
MODEL_PATH = Path("model/model.pkl")
FEATURES_PATH = Path("model/model_features.json")
DEMOGRAPHICS_PATH = Path("data/zipcode_demographics.csv")
DATA_PATH = Path("data/kc_house_data.csv")

# load artifacts
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(FEATURES_PATH, "r") as f:
    model_features = json.load(f)

# load data
df = pd.read_csv(DATA_PATH, dtype={"zipcode": str})
demographics_df = pd.read_csv(DEMOGRAPHICS_PATH, dtype={"zipcode": str})

# merge with demographics again
df = df.merge(demographics_df, how="left", on="zipcode")

# model training and predictions
X = df[model_features]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

y_pred = model.predict(X_test)

# metrics analysis
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"MAE :  {mae:,.2f}")
print(f"RMSE:  {rmse:,.2f}")
print(f"R²  :  {r2:.4f}")

# error analysis
errors = y_pred - y_test
print("\n")
print("Mean error :", np.mean(errors))
print("Median error:", np.median(errors))
print("Std error   :", np.std(errors))

