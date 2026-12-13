# Exploratory Data Analysis (EDA) Report — Sales Prediction Using Python

## 1. Purpose of This Step
Exploratory Data Analysis (EDA) helps us understand the patterns, relationships, and distributions in our cleaned dataset (`dataset/Advertising_cleaned.csv`) before we build any machine learning model.

---

## 2. Dataset Overview
- **Shape:** `200` rows and `4` columns
- **Columns & Data Types:**
  - `TV` (`float64`): Advertising budget spent on TV
  - `Radio` (`float64`): Advertising budget spent on Radio
  - `Newspaper` (`float64`): Advertising budget spent on Newspaper
  - `Sales` (`float64`): Product sales (target variable)
- **Summary Statistics:**
  - `TV`: Mean = `147.04`, Min = `0.70`, Max = `296.40`
  - `Radio`: Mean = `23.26`, Min = `0.00`, Max = `49.60`
  - `Newspaper`: Mean = `30.55`, Min = `0.30`, Max = `114.00`
  - `Sales`: Mean = `14.02`, Median = `12.90`, Min = `1.60`, Max = `27.00`

---

## 3. Correlation with Sales
Correlation measures how strongly two numeric variables move together, on a scale from `-1` to `+1`. Values closer to `+1` mean a stronger positive linear relationship (as spending goes up, sales tend to go up).

| Advertising Channel | Correlation with Sales | Strength |
| :--- | :---: | :--- |
| **TV** | **0.782** | Strong positive relationship |
| **Radio** | **0.576** | Moderate positive relationship |
| **Newspaper** | **0.228** | Weak positive relationship |

- **Strongest Positive Relationship:** **`TV`** has the strongest positive correlation with `Sales` (`0.782`).

---

## 4. Observations from Each Visualization

### 4.1 Histogram of Sales Distribution (`visualizations/sales_distribution.png`)
- **What it shows:** How frequently different sales values occur across the 200 markets.
- **Observation:** Sales values range from `1.6` to `27.0`, with most markets clustered around `10` to `18`. The distribution is roughly bell-shaped with a slight right skew (skewness = `0.408`), meaning there are a few markets with higher sales above `22`, while the median (`12.90`) is slightly below the mean (`14.02`).

### 4.2 Scatter Plots: Advertising Channels vs Sales (`visualizations/advertising_vs_sales_scatter.png`)
- **TV vs Sales:** Shows a clear upward pattern—as TV advertising spending increases, Sales generally increase steadily. The points follow the upward trend line fairly closely.
- **Radio vs Sales:** Also shows an upward trend, though the points are more spread out than TV. Higher Radio budgets tend to correspond to higher Sales, especially when combined with other channels.
- **Newspaper vs Sales:** The points are widely scattered with only a slight upward slope. High Newspaper spending does not consistently lead to high Sales.

### 4.3 Correlation Heatmap (`visualizations/correlation_heatmap.png`)
- **What it shows:** A color-coded grid of correlation values between every pair of columns.
- **Observation:**
  - `TV` and `Sales` have the highest correlation (`0.782`).
  - `Radio` and `Sales` have a moderate correlation (`0.576`).
  - `Newspaper` and `Sales` have a weak correlation (`0.228`).
  - Among the input channels themselves, `Radio` and `Newspaper` have a mild positive correlation (`0.354`), while `TV` has very low correlation with both `Radio` (`0.055`) and `Newspaper` (`0.057`).

### 4.4 Boxplots for Outlier Inspection (`visualizations/boxplots.png`)
- **What it shows:** The spread (middle 50% box, median line, whiskers, and any extreme points) for `TV`, `Radio`, `Newspaper`, and `Sales`.
- **Observation:**
  - `TV`, `Radio`, and `Sales` have **0 outliers** using the standard IQR rule.
  - `Newspaper` has **2 high-end outliers** (`114.0` and `100.9`), which appear as dots above the upper whisker. Since these are valid advertising budget amounts (not negative or impossible values), we can keep them for now unless modeling later shows they cause issues.

---

## 5. Key Business Insights
1. **TV is the primary driver of Sales:** With a `0.782` correlation, increasing TV ad spend shows the most consistent and strongest link to higher sales.
2. **Radio is a solid supporting channel:** Radio has a moderate positive correlation (`0.576`) and can meaningfully boost sales alongside TV.
3. **Newspaper has the weakest return:** With a correlation of only `0.228` and wide scatter, Newspaper advertising has a much weaker relationship with sales compared to TV and Radio.
4. **Data is well-suited for regression modeling:** All features are numeric, there are no extreme data errors, and clear linear trends exist—especially for `TV` and `Radio`.
