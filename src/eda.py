"""
Step 3: Exploratory Data Analysis (EDA)
Sales Prediction Using Python

This script loads the cleaned advertising dataset, displays basic summaries,
calculates correlations, and saves visualizations to the `visualizations/` folder.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set a clean visual style for all plots
sns.set_theme(style="whitegrid")

# Create the output folder for visualizations if it does not exist
os.makedirs("visualizations", exist_ok=True)

# ---------------------------------------------------------
# 1. Load the cleaned dataset
# ---------------------------------------------------------
df = pd.read_csv("dataset/Advertising_cleaned.csv")

# ---------------------------------------------------------
# 2. Display basic dataset information
# ---------------------------------------------------------
print("=== DATASET SHAPE ===")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")

print("=== COLUMN NAMES ===")
print(list(df.columns), "\n")

print("=== FIRST 10 ROWS ===")
print(df.head(10).to_string(), "\n")

print("=== DATA TYPES ===")
print(df.dtypes, "\n")

print("=== DESCRIPTIVE STATISTICS ===")
print(df.describe().to_string(), "\n")

# ---------------------------------------------------------
# 3. Create Visualizations
# ---------------------------------------------------------

# 3a. Histogram of Sales distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Sales"], bins=15, kde=True, color="#2b7bba")
plt.title("Distribution of Sales", fontsize=14, fontweight="bold")
plt.xlabel("Sales (in thousands of units)")
plt.ylabel("Frequency (Number of Markets)")
plt.tight_layout()
plt.savefig("visualizations/sales_distribution.png", dpi=150)
plt.close()

# 3b. Scatter plots: TV vs Sales, Radio vs Sales, Newspaper vs Sales
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
channels = ["TV", "Radio", "Newspaper"]
colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]

for ax, channel, color in zip(axes, channels, colors):
    sns.regplot(
        data=df,
        x=channel,
        y="Sales",
        ax=ax,
        scatter_kws={"alpha": 0.7, "color": color},
        line_kws={"color": "#333333", "linewidth": 1.5},
    )
    ax.set_title(f"{channel} vs Sales", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"{channel} Budget")
    ax.set_ylabel("Sales")

plt.suptitle("Advertising Channels vs Sales", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("visualizations/advertising_vs_sales_scatter.png", dpi=150, bbox_inches="tight")
plt.close()

# 3c. Correlation heatmap for all four columns
corr_matrix = df.corr()
plt.figure(figsize=(7, 5))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    linewidths=0.5,
)
plt.title("Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("visualizations/correlation_heatmap.png", dpi=150)
plt.close()

# 3d. Boxplots for TV, Radio, Newspaper, and Sales to inspect outliers
fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
all_cols = ["TV", "Radio", "Newspaper", "Sales"]
box_colors = ["#4c72b0", "#55a868", "#dd8452", "#c44e52"]

for ax, col, color in zip(axes, all_cols, box_colors):
    sns.boxplot(y=df[col], ax=ax, color=color)
    ax.set_title(col, fontsize=13, fontweight="bold")
    ax.set_ylabel("Value")

plt.suptitle("Boxplots of Advertising Budgets and Sales", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("visualizations/boxplots.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 4. Calculate and save correlation with Sales
# ---------------------------------------------------------
sales_corr = corr_matrix[["Sales"]].drop(index="Sales").rename(columns={"Sales": "Correlation_with_Sales"})
sales_corr = sales_corr.sort_values(by="Correlation_with_Sales", ascending=False)
sales_corr.index.name = "Channel"
sales_corr.to_csv("eda_correlation.csv")

print("=== CORRELATION WITH SALES ===")
print(sales_corr.to_string(), "\n")

# ---------------------------------------------------------
# 5. Print outlier summary (IQR method) for accurate reporting
# ---------------------------------------------------------
print("=== OUTLIER CHECK (IQR METHOD) ===")
for col in all_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = df[(df[col] < lower) | (df[col] > upper)][col].tolist()
    print(f"{col}: {len(outliers)} outlier(s) -> {outliers}")

print("\nSales skewness:", round(df["Sales"].skew(), 3))
print("EDA complete! Plots saved in visualizations/ and correlations saved in eda_correlation.csv.")
