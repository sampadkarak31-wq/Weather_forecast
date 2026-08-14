import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==============================
# SETTINGS
# ==============================

DATASET_PATH = "/content/drive/MyDrive/weatherHistory.csv"
DATE_COLUMN = "Formatted Date"
TARGET_COLUMN = "Temperature (C)"

FORECAST_DAYS = 7
LAG_DAYS = 5


# ==============================
# 1. LOAD DATA
# ==============================

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())


# Convert date column
df[DATE_COLUMN] = pd.to_datetime(
    df[DATE_COLUMN],
    errors="coerce",
    utc=True
)

# Remove invalid dates
df = df.dropna(subset=[DATE_COLUMN, TARGET_COLUMN])

# Sort by date
df = df.sort_values(DATE_COLUMN)


# ==============================
# 2. CONVERT HOURLY DATA
#    INTO DAILY DATA
# ==============================

df["Date"] = df[DATE_COLUMN].dt.date

daily_data = (
    df.groupby("Date")[TARGET_COLUMN]
    .mean()
    .reset_index()
)

daily_data["Date"] = pd.to_datetime(daily_data["Date"])

print("\nDaily data created!")
print(daily_data.head())


# ==============================
# 3. CREATE FEATURES
# ==============================

data = daily_data.copy()

# Calendar features
data["dayofyear"] = data["Date"].dt.dayofyear
data["month"] = data["Date"].dt.month

# Previous temperature values
for lag in range(1, LAG_DAYS + 1):
    data[f"lag_{lag}"] = data[TARGET_COLUMN].shift(lag)

# Rolling average of previous 3 days
data["rolling_mean_3"] = (
    data[TARGET_COLUMN]
    .shift(1)
    .rolling(3)
    .mean()
)

# Remove missing values
data = data.dropna().reset_index(drop=True)

print("\nFeatures created!")
print(data.head())


# ==============================
# 4. SELECT FEATURES
# ==============================

features = [
    "dayofyear",
    "month",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_5",
    "rolling_mean_3"
]

X = data[features]
y = data[TARGET_COLUMN]


# ==============================
# 5. TRAIN-TEST SPLIT
# ==============================

# Keep time order
split = int(len(data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]


# ==============================
# 6. TRAIN RANDOM FOREST
# ==============================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel training completed!")


# ==============================
# 7. MODEL EVALUATION
# ==============================

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")
print("MAE  :", round(mae, 3))
print("RMSE :", round(rmse, 3))
print("R²   :", round(r2, 3))


# ==============================
# 8. FORECAST NEXT 7 DAYS
# ==============================

history = data[TARGET_COLUMN].tolist()

last_date = data["Date"].iloc[-1]

future_dates = []
future_predictions = []

for i in range(1, FORECAST_DAYS + 1):

    future_date = last_date + pd.Timedelta(days=i)

    row = {
        "dayofyear": future_date.dayofyear,
        "month": future_date.month,
        "lag_1": history[-1],
        "lag_2": history[-2],
        "lag_3": history[-3],
        "lag_4": history[-4],
        "lag_5": history[-5],
        "rolling_mean_3": np.mean(history[-3:])
    }

    X_future = pd.DataFrame([row])[features]

    prediction = model.predict(X_future)[0]

    future_dates.append(future_date)
    future_predictions.append(prediction)

    # Add prediction to history
    history.append(prediction)


# ==============================
# 9. DISPLAY FORECAST
# ==============================

forecast = pd.DataFrame({
    "Date": future_dates,
    "Predicted Temperature (C)": future_predictions
})

print("\n========== 7 DAY WEATHER FORECAST ==========")
print(forecast.to_string(index=False))


# ==============================
# 10. SAVE FORECAST
# ==============================

forecast.to_csv(
    "weather_forecast_output.csv",
    index=False
)

print("\nForecast saved as:")
print("weather_forecast_output.csv")


# ==============================
# 11. PLOT RESULTS
# ==============================

plt.figure(figsize=(12, 6))

plt.plot(
    data["Date"],
    data[TARGET_COLUMN],
    label="Historical Temperature"
)

plt.plot(
    forecast["Date"],
    forecast["Predicted Temperature (C)"],
    marker="o",
    label="7-Day Forecast"
)

plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.title("Weather Temperature Forecast")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "weather_forecast_plot.png",
    dpi=150
)

plt.show()

print("\nPlot saved as:")
print("weather_forecast_plot.png")
