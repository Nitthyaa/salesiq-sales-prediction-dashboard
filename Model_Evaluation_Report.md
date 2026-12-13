# Model Evaluation Report — Sales Prediction Using Python

## 1. Purpose of This Step
In Step 4, we trained two regression models on the cleaned dataset (`dataset/Advertising_cleaned.csv`) to predict **Sales** from advertising budgets (**TV**, **Radio**, **Newspaper**). We split the 200 records into **80% training (160 rows)** and **20% testing (40 rows)** using `random_state=42` so the evaluation is fair and reproducible.

---

## 2. Evaluation Metrics Explained (Beginner-Friendly)
- **MAE (Mean Absolute Error):** The average absolute difference between actual sales and predicted sales. *Lower is better.*
- **MSE (Mean Squared Error):** The average of squared differences between actual and predicted sales. It penalizes larger errors more heavily. *Lower is better.*
- **RMSE (Root Mean Squared Error):** The square root of MSE, which brings the error back into the same unit as `Sales`. *Lower is better.*
- **R² Score (Coefficient of Determination):** Measures how much of the variation in `Sales` the model explains (from `0` to `1` for good fits, where `1.0` is a perfect fit). *Higher is better.*

---

## 3. Model Comparison Results (Test Set: 40 Markets)

| Model | MAE | MSE | RMSE | R² Score |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression | 1.4608 | 3.1741 | 1.7816 | 0.8994 |
| **Random Forest Regressor** | **0.6203** | **0.5909** | **0.7687** | **0.9813** |

---

## 4. Selected Best Model & Why
- **Selected Model:** **Random Forest Regressor** (saved to `models/best_sales_model.pkl`)
- **Why it won:**
  - It achieved a much higher **R² Score** (`0.9813` vs. `0.8994`), explaining about **98.1%** of the variance in test sales.
  - Its **MAE** (`0.6203`) and **RMSE** (`0.7687`) are less than half of Linear Regression's errors (`1.4608` and `1.7816`), meaning its predictions are much closer to the actual sales values.
  - Random Forest captures non-linear interactions between `TV`, `Radio`, and `Newspaper` spending that a straight-line Linear Regression model cannot capture.

---

## 5. Performance Visualizations
All plots are saved in `visualizations/`:
1. **Linear Regression Actual vs Predicted (`visualizations/linear_regression_actual_vs_predicted.png`):** Shows points following the diagonal trend, with some noticeable spread away from the ideal line.
2. **Random Forest Actual vs Predicted (`visualizations/random_forest_actual_vs_predicted.png`):** Shows points tightly clustered along the diagonal ideal-fit line, confirming high accuracy.
3. **Residual Plot for Random Forest (`visualizations/best_model_residuals.png`):** Shows the prediction errors (`Actual - Predicted`) centered closely around `0` without a strong bias pattern.
