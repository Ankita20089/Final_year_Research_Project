from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -----------------------------------------
# LOAD DATA
# -----------------------------------------

df = pd.read_csv("ndvi_data.csv")

# -----------------------------------------
# PREPROCESSING
# -----------------------------------------
# Convert date
df['date'] = pd.to_datetime(df['date'])

# Time Features
df['days'] = (
    df['date'] - df['date'].min()
).dt.days

df['month'] = df['date'].dt.month

df['year'] = df['date'].dt.year

# Remove abnormal values
df = df[df['NDVI'] > 0]
df = df[df['NDVI'] < 1]

# Sort by date
df = df.sort_values('date')

# ----------------------------------------
# ADVANCED FEATURES
# ----------------------------------------

# Previous NDVI values (Lag Features)
df['lag1'] = df['NDVI'].shift(1)

df['lag2'] = df['NDVI'].shift(2)

# Rolling Mean
df['rolling_mean'] = (
    df['NDVI']
    .rolling(window=3)
    .mean()
)

# Remove null values
df = df.dropna()

# ----------------------------------------
# INPUT FEATURES
# ----------------------------------------

X = df[[
    'days',
    'month',
    'year',
    'lag1',
    'lag2',
    'rolling_mean'
]]

# TARGET
y = df['NDVI']

# -----------------------------------------
# FEATURE SCALING
# -----------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
# -----------------------------------------
# TRAIN TEST SPLIT
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.15,
    random_state=42
)

# -----------------------------------------
# MODEL
# -----------------------------------------

model = XGBRegressor(
    n_estimators=2000,
    learning_rate=0.01,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='reg:squarederror',
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# -----------------------------------------
# TEST PREDICTION
# -----------------------------------------

y_pred = model.predict(X_test)

# -----------------------------------------
# ACCURACY METRICS
# -----------------------------------------

r2 = r2_score(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n========== MODEL PERFORMANCE ==========")

print(f"R2 Score (Accuracy): {r2:.2f}")

print(f"RMSE Error: {rmse:.4f}")

# Confidence approximation
confidence = r2 * 100

print(f"Model Confidence: {confidence:.2f}%")

print("=======================================\n")

# -----------------------------------------
# FUTURE PREDICTION
# -----------------------------------------

future_days = np.arange(
    df['days'].max(),
    df['days'].max() + 365
)

future_months = [
    (i % 12) + 1
    for i in range(len(future_days))
]

future_df = pd.DataFrame({
    'days': future_days,
    'month': future_months,
    'year': [2026] * len(future_days),
    'lag1': [df['NDVI'].iloc[-1]] * len(future_days),
    'lag2': [df['NDVI'].iloc[-2]] * len(future_days),
    'rolling_mean': [df['NDVI'].mean()] * len(future_days)
})

future_scaled = scaler.transform(future_df)

predictions = model.predict(future_scaled)

# -----------------------------------------
# VISUALIZATION
# -----------------------------------------

plt.figure(figsize=(12, 6))

# Actual Data
plt.scatter(
    df['days'],
    y,
    label="Actual NDVI"
)

# Prediction Line
plt.plot(
    future_days,
    predictions,
    color='red',
    linewidth=2,
    label="Future Prediction"
)

plt.title(
    "NDVI Future Prediction using Random Forest"
)

plt.xlabel("Days")

plt.ylabel("NDVI")

plt.legend()

plt.grid(True)

plt.show()