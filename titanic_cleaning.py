
# ==========================================
# TITANIC SURVIVAL PREDICTION
# DATA CLEANING MINI PROJECT
# ==========================================

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# STEP 1: CREATE OUTPUT FOLDER

os.makedirs("outputs", exist_ok=True)

# STEP 2: LOAD DATASET

df = pd.read_csv("dataset/train.csv")

print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

# STEP 3: EXPLORE DATASET

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# STEP 4: CHECK MISSING VALUES

print("\n========== MISSING VALUES BEFORE CLEANING ==========")
print(df.isnull().sum())

# STEP 5: HANDLE MISSING VALUES

# Fill Age using median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill Fare using median
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Fill Embarked using mode
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

# Drop Cabin column because many values are missing
df = df.drop("Cabin", axis=1)

print("\n========== MISSING VALUES AFTER CLEANING ==========")
print(df.isnull().sum())

# STEP 6: LABEL ENCODING

le = LabelEncoder()

df["Sex"] = le.fit_transform(df["Sex"])

print("\n========== LABEL ENCODED SEX ==========")
print(df[["Sex"]].head())

# STEP 7: ONE HOT ENCODING

encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

encoded = encoder.fit_transform(df[["Embarked"]])

encoded_df = pd.DataFrame(
    encoded,
    columns=encoder.get_feature_names_out(["Embarked"]),
    index=df.index
)

df = pd.concat(
    [df.drop("Embarked", axis=1), encoded_df],
    axis=1
)

print("\n========== ENCODED DATASET ==========")
print(df.head())

print("\n========== NEW COLUMN NAMES ==========")
print(df.columns.tolist())

# STEP 8: DATA VISUALIZATION

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Age"],
    bins=20,
    kde=True
)

plt.title("Titanic Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.tight_layout()

# Save graph
# Save graph
plt.savefig("outputs/age_distribution.png")
print("Age distribution graph saved successfully!")

# Save cleaned dataset
df.to_csv("outputs/titanic_cleaned.csv", index=False)
print("CSV FILE SAVED SUCCESSFULLY!")

print("Final dataset shape:", df.shape)

# Display graph
plt.show()
# Save cleaned dataset
df.to_csv("outputs/titanic_cleaned.csv", index=False)

print("Cleaned dataset saved successfully!")
print("Final dataset shape:", df.shape)

# STEP 9: SAVE CLEANED DATASET

df.to_csv(
    "outputs/titanic_cleaned.csv",
    index=False
)

print("\nCleaned Titanic dataset saved successfully!")

# STEP 10: FINAL PROJECT SUMMARY

print("\n========== PROJECT COMPLETED ==========")

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

print("\nRemaining Missing Values:")
print(df.isnull().sum().sum())

print("\nAll project outputs are saved in the outputs folder.")
# Save cleaned dataset
df.to_csv("outputs/titanic_cleaned.csv", index=False)

print("Cleaned dataset saved successfully!")
print("Final dataset shape:", df.shape)