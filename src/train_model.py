"""
Step 4: Machine Learning Model Development
Sales Prediction Using Python

This script loads the cleaned advertising dataset, splits it into training and
testing sets, trains Linear Regression and Random Forest Regressor models,
evaluates them, generates performance plots, and saves the best model.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set visual style
sns.set_theme(style="whitegrid")

# Ensure output directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

# ---------------------------------------------------------
# 1. Prepare the data
# ---------------------------------------------------------
df = pd.read_csv("dataset/Advertising_cleaned.csv")

# Input features (X) and target variable (y)
feature_names = ["TV", "Radio", "Newspaper"]
X = df[feature_names]
y = df["Sales"]

# Split into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}\n")

# ---------------------------------------------------------
# 2. Train regression models
# ---------------------------------------------------------
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, y_train)

# Make predictions on the test set
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

# ---------------------------------------------------------
# 3. Evaluate both models
# ---------------------------------------------------------
def evaluate_model(name, y_true, y_pred):
    """Calculate MAE, MSE, RMSE, and R2 Score for a model."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {
        "Model": name,
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2_Score": round(r2, 4),
    }

results = [
    evaluate_model("Linear Regression", y_test, lr_pred),
    evaluate_model("Random Forest Regressor", y_test, rf_pred),
]
comparison_df = pd.DataFrame(results)

print("=== MODEL COMPARISON TABLE ===")
print(comparison_df.to_string(index=False), "\n")

# Select the best-performing model (highest R2_Score, lowest RMSE as tiebreaker)
best_row = comparison_df.sort_values(by=["R2_Score", "RMSE"], ascending=[False, True]).iloc[0]
best_model_name = best_row["Model"]

if best_model_name == "Random Forest Regressor":
    best_model = rf_model
    best_pred = rf_pred
else:
    best_model = lr_model
    best_pred = lr_pred

print(f"Selected Best Model: {best_model_name} (R2 = {best_row['R2_Score']}, RMSE = {best_row['RMSE']})\n")

# ---------------------------------------------------------
# 4. Visualize model performance
# ---------------------------------------------------------
def plot_actual_vs_predicted(y_true, y_pred, title, filepath, point_color):
    """Plot Actual vs Predicted Sales with an ideal 45-degree reference line."""
    plt.figure(figsize=(7, 5))
    plt.scatter(y_true, y_pred, color=point_color, alpha=0.75, edgecolors="white", s=65)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], color="#333333", linestyle="--", linewidth=1.5, label="Ideal Fit (Actual = Predicted)")
    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Actual Sales")
    plt.ylabel("Predicted Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()

# Actual vs Predicted for Linear Regression
plot_actual_vs_predicted(
    y_test,
    lr_pred,
    "Linear Regression: Actual vs Predicted Sales",
    "visualizations/linear_regression_actual_vs_predicted.png",
    "#1f77b4",
)

# Actual vs Predicted for Random Forest Regressor
plot_actual_vs_predicted(
    y_test,
    rf_pred,
    "Random Forest Regressor: Actual vs Predicted Sales",
    "visualizations/random_forest_actual_vs_predicted.png",
    "#2ca02c",
)

# Residual plot for the selected best model
residuals = y_test - best_pred
plt.figure(figsize=(7, 5))
plt.scatter(best_pred, residuals, color="#55a868", alpha=0.75, edgecolors="white", s=65)
plt.axhline(y=0, color="#333333", linestyle="--", linewidth=1.5)
plt.title(f"Residual Plot ({best_model_name})", fontsize=13, fontweight="bold")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals (Actual - Predicted)")
plt.tight_layout()
plt.savefig("visualizations/best_model_residuals.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 5. Save model outputs
# ---------------------------------------------------------
joblib.dump(best_model, "models/best_sales_model.pkl")
comparison_df.to_csv("model_comparison.csv", index=False)

predictions_df = X_test.copy()
predictions_df["Actual_Sales"] = y_test.values
predictions_df["Linear_Regression_Pred"] = np.round(lr_pred, 4)
predictions_df["Random_Forest_Pred"] = np.round(rf_pred, 4)
predictions_df["Best_Model_Pred"] = np.round(best_pred, 4)
predictions_df["Best_Model_Residual"] = np.round(residuals.values, 4)
predictions_df.to_csv("predictions.csv", index=False)

print("Saved:")
print("- models/best_sales_model.pkl")
print("- model_comparison.csv")
print("- predictions.csv")
print("- visualizations/linear_regression_actual_vs_predicted.png")
print("- visualizations/random_forest_actual_vs_predicted.png")
print("- visualizations/best_model_residuals.png")
