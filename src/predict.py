import pandas as pd
import os
import joblib

# Load model
base_path = os.path.dirname(__file__)
model_path = os.path.join(base_path, "..", "models", "xgb_model.pkl")

model = joblib.load(model_path)

# Sample new input (you can change values)
data = {
    "reservoir_level": [60],
    "temperature": [33],
    "rainfall": [1],
    "day_of_week": [2],
    "month": [1],
    "lag_1": [1450],
    "lag_3": [1400],
    "rolling_mean_3": [1420]
}

df = pd.DataFrame(data)

prediction = model.predict(df)

print("Predicted Water Demand:", prediction[0])