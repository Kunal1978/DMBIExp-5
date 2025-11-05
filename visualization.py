# --------------------------------------------
# Practical: To Perform Data Visualization using Python
# --------------------------------------------
# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load your CLEANED dataset
file_path = "./data/cleaned_dataset.csv"  # Change this to your file name
df = pd.read_csv(file_path)

print("Dataset Loaded Successfully!")
print("Shape of dataset:", df.shape)
print("\nColumn Names:", df.columns.tolist())

# Separate numeric and categorical columns
numeric_cols = df.select_dtypes(include=np.number).columns
categorical_cols = df.select_dtypes(exclude=np.number).columns

print("\nNumeric Columns:", list(numeric_cols))
print("Categorical Columns:", list(categorical_cols))

# -------------------------------
# 1. BAR PLOT (for categorical columns)
# -------------------------------
for col in categorical_cols[:3]:  # limit to first 3 categorical columns
    if df[col].nunique() < 20:  # only plot if categories are not too many
        plt.figure(figsize=(6, 4))
        df[col].value_counts().plot(kind='bar', color='skyblue', edgecolor='black')
        plt.title(f"Bar Plot of {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.show()

# -------------------------------
# 2. HISTOGRAM (for numeric columns)
# -------------------------------
for col in numeric_cols[:3]:  # limit to first 3 numeric columns
    plt.figure(figsize=(6, 4))
    plt.hist(df[col].dropna(), bins=20, color='lightgreen', edgecolor='black')
    plt.title(f"Histogram of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# -------------------------------
# 3. BOX PLOT (to check outliers)
# -------------------------------
for col in numeric_cols[:3]:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x=df[col], color='salmon')
    plt.title(f"Box Plot of {col}")
    plt.tight_layout()
    plt.show()

# -------------------------------
# 4. SCATTER PLOT (for first 2 numeric columns)
# -------------------------------
if len(numeric_cols) >= 2:
    plt.figure(figsize=(6, 4))
    sns.scatterplot(x=df[numeric_cols[0]], y=df[numeric_cols[1]], color='purple')
    plt.title(f"Scatter Plot: {numeric_cols[0]} vs {numeric_cols[1]}")
    plt.xlabel(numeric_cols[0])
    plt.ylabel(numeric_cols[1])
    plt.tight_layout()
    plt.show()

# -------------------------------
# 5. HEATMAP (for correlation between numeric features)
# -------------------------------
if len(numeric_cols) > 1:
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Heatmap of Numeric Correlations")
    plt.tight_layout()
    plt.show()

print("Visualization Completed Successfully!")
