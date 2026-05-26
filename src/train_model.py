import pandas as pd
import os
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
import joblib

# Load data
base_path = os.path.dirname(__file__)
file_path = os.path.join(base_path, "..", "data", "water_data.csv")

df = pd.read_csv(file_path)

# Convert date
df['date'] = pd.to_datetime(df['date'])

# Sort data
df = df.sort_values(by=['region', 'date'])

# Create models folder
model_dir = os.path.join(base_path, "..", "models")
os.makedirs(model_dir, exist_ok=True)

# Get unique regions
regions = df['region'].unique()

for region in regions:
    print(f"\n🔹 Training for region: {region}")

    region_df = df[df['region'] == region].copy()

    # =========================
    # 🔥 FEATURE ENGINEERING
    # =========================

    # Time features
    region_df['day_of_week'] = region_df['date'].dt.dayofweek
    region_df['month'] = region_df['date'].dt.month
    region_df['day'] = region_df['date'].dt.day
    region_df['week_of_year'] = region_df['date'].dt.isocalendar().week.astype(int)

    # Weekend indicator
    region_df['is_weekend'] = region_df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

    # Lag features (memory)
    region_df['lag_1'] = region_df['consumption_liters'].shift(1)
    region_df['lag_2'] = region_df['consumption_liters'].shift(2)
    region_df['lag_3'] = region_df['consumption_liters'].shift(3)
    region_df['lag_7'] = region_df['consumption_liters'].shift(7)

    # Rolling averages (trend)
    region_df['rolling_mean_3'] = region_df['consumption_liters'].rolling(3).mean()
    region_df['rolling_mean_7'] = region_df['consumption_liters'].rolling(7).mean()

    # Drop missing values
    region_df = region_df.dropna()

    # =========================
    # 🎯 FEATURES & TARGET
    # =========================
    X = region_df.drop(['date', 'region', 'consumption_liters'], axis=1)
    y = region_df['consumption_liters']

    # Time-based split (no shuffle)
    split_index = int(len(region_df) * 0.8)

    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    # =========================
    # 🤖 MODEL (UPGRADED)
    # =========================
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, y_pred)
    print(f"MAE for {region}: {mae:.2f}")

    # Save model
    model_path = os.path.join(model_dir, f"model_{region}.pkl")
    joblib.dump(model, model_path)

print("\n✅ All region models trained and saved!")