# ============================================================
# AI & ML TASK 1
# House Price Prediction using Linear Regression
# ============================================================

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# Load California Housing Dataset
# ============================================================

housing = fetch_california_housing()

df = pd.DataFrame(housing.data, columns=housing.feature_names)

df["HousePrice"] = housing.target

# ============================================================
# Display First Five Rows
# ============================================================

print("First Five Rows")
print(df.head())

# ============================================================
# Dataset Information
# ============================================================

print("\nDataset Information")
print(df.info())

# ============================================================
# Dataset Shape
# ============================================================

print("\nDataset Shape")
print(df.shape)

# ============================================================
# Statistical Summary
# ============================================================

print("\nStatistical Summary")
print(df.describe())

# ============================================================
# Check Missing Values
# ============================================================

print("\nMissing Values")
print(df.isnull().sum())

# ============================================================
# Correlation Heatmap
# ============================================================

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ============================================================
# Distribution of House Prices
# ============================================================

plt.figure(figsize=(8,5))
sns.histplot(df["HousePrice"], bins=30, kde=True)
plt.title("Distribution of House Prices")
plt.xlabel("House Price")
plt.ylabel("Count")
plt.show()

# ============================================================
# Pair Plot
# ============================================================

sns.pairplot(df[["MedInc","AveRooms","HouseAge","HousePrice"]])
plt.show()

# ============================================================
# Feature Selection
# ============================================================

X = df.drop("HousePrice", axis=1)

y = df["HousePrice"]

# ============================================================
# Split Dataset
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

# ============================================================
# Train Linear Regression Model
# ============================================================

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# ============================================================
# Predict House Prices
# ============================================================

y_pred = model.predict(X_test)

# ============================================================
# Evaluation Metrics
# ============================================================

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("----------------------------")
print("Mean Absolute Error :", round(mae,3))
print("Root Mean Squared Error :", round(rmse,3))
print("R2 Score :", round(r2,3))

# ============================================================
# Actual vs Predicted Scatter Plot
# ============================================================

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred, alpha=0.6)

plt.xlabel("Actual Prices")

plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted House Prices")

plt.show()

# ============================================================
# Residual Plot
# ============================================================

residuals = y_test - y_pred

plt.figure(figsize=(8,6))

plt.scatter(y_pred, residuals, alpha=0.6)

plt.axhline(y=0, color="red", linestyle="--")

plt.xlabel("Predicted Prices")

plt.ylabel("Residuals")

plt.title("Residual Plot")

plt.show()

# ============================================================
# Model Coefficients
# ============================================================

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\nModel Coefficients")
print(coefficients)

# ============================================================
# Compare Actual vs Predicted Values
# ============================================================

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nSample Predictions")
print(results.head(10))

# ============================================================
# Save Model
# ============================================================

joblib.dump(model, "house_price_model.pkl")

print("\nModel Saved Successfully as house_price_model.pkl")

# ============================================================
# Conclusion
# ============================================================

print("\n===================================")
print("PROJECT COMPLETED SUCCESSFULLY")
print("===================================")
print("✔ Loaded California Housing Dataset")
print("✔ Performed Exploratory Data Analysis")
print("✔ Checked Missing Values")
print("✔ Trained Linear Regression Model")
print("✔ Predicted House Prices")
print("✔ Evaluated using MAE, RMSE and R²")
print("✔ Visualized Results")
print("✔ Saved the Trained Model")
print("===================================")