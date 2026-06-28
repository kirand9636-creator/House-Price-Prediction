
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================
# Load Dataset
# ============================

df = pd.read_csv("train.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Shape:", df.shape)

# ============================
# Select Features
# ============================

features = [
    "GrLivArea",
    "BedroomAbvGr",
    "FullBath",
    "Neighborhood"
]

X = df[features]
y = df["SalePrice"]

# ============================
# Handle Missing Values
# ============================

X["GrLivArea"] = X["GrLivArea"].fillna(X["GrLivArea"].median())
X["BedroomAbvGr"] = X["BedroomAbvGr"].fillna(X["BedroomAbvGr"].median())
X["FullBath"] = X["FullBath"].fillna(X["FullBath"].median())
X["Neighborhood"] = X["Neighborhood"].fillna("Unknown")

# ============================
# Preprocessing
# ============================

categorical_features = ["Neighborhood"]
numeric_features = ["GrLivArea", "BedroomAbvGr", "FullBath"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

# ============================
# Create Model Pipeline
# ============================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# ============================
# Split Dataset
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================
# Train Model
# ============================

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# ============================
# Predictions
# ============================

predictions = model.predict(X_test)

# ============================
# Evaluation
# ============================

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("-" * 30)
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R² Score : {r2:.4f}")

# ============================
# Actual vs Predicted Table
# ============================

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": predictions.round(2)
})

print("\nFirst 10 Predictions")
print(comparison.head(10))

# ============================
# Predict New House
# ============================

print("\nPredict House Price")

size = float(input("Enter Living Area (sq ft): "))
bedrooms = int(input("Enter Number of Bedrooms: "))
bathrooms = int(input("Enter Number of Bathrooms: "))
location = input("Enter Neighborhood (Example: NAmes, CollgCr, OldTown): ")

new_house = pd.DataFrame({
    "GrLivArea": [size],
    "BedroomAbvGr": [bedrooms],
    "FullBath": [bathrooms],
    "Neighborhood": [location]
})

predicted_price = model.predict(new_house)

print(f"\nEstimated House Price: ${predicted_price[0]:,.2f}")

# ============================
# Visualization
# ============================

plt.figure(figsize=(8,6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.7,
    label="Predicted Prices"
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linewidth=2,
    label="Perfect Prediction"
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.legend()
plt.grid(True)

plt.show()

# ============================
# Save Model
# ============================

with open("house_price_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel Saved Successfully!")