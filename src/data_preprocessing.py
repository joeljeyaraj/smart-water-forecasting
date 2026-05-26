import pandas as pd
import os

base_path = os.path.dirname(__file__)
file_path = os.path.join(base_path, "..", "data", "water_data.csv")

df = pd.read_csv(file_path)

print("📊 Columns:", df.columns)
print("\n🔍 First 5 rows:")
print(df.head())

print("\n🧪 Info:")
print(df.info())