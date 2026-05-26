import pandas as pd
import os

# Load data
base_path = os.path.dirname(__file__)
file_path = os.path.join(base_path, "..", "data", "water_data.csv")

df = pd.read_csv(file_path)

# Convert date
df['date'] = pd.to_datetime(df['date'])

# Sort by region and date (VERY IMPORTANT)
df = df.sort_values(by=['region', 'date'])

# 🔹 Time features
df['day_of_week'] = df['date'].dt.dayofweek
df['month'] = df['date'].dt.month

# 🔹 Group-wise lag features (FIXED)
df['lag_1'] = df.groupby('region')['consumption_liters'].shift(1)
df['lag_7'] = df.groupby('region')['consumption_liters'].shift(7)

# 🔹 Group-wise rolling mean
df['rolling_mean_7'] = (
    df.groupby('region')['consumption_liters']
      .rolling(7)
      .mean()
      .reset_index(level=0, drop=True)
)

# 🔹 Encode region
df = pd.get_dummies(df, columns=['region'], drop_first=True)

# Drop missing values
df = df.dropna()

print(df.head())