import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
import os

# Load Boston Housing dataset from original source
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)

# Process dataset into features (X) and target (y)
X = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
y = raw_df.values[1::2, 2]

# Create a DataFrame for easier handling
columns = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", 
    "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
]
df = pd.DataFrame(X, columns=columns)
df["MEDV"] = y

# Save dataset to CSV
os.makedirs("../data", exist_ok=True)
df.to_csv("../data/boston.csv", index=False)

# Train a model
X_train, X_test, y_train, y_test = train_test_split(df.drop("MEDV", axis=1), df["MEDV"], test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# Save trained model
os.makedirs("../model", exist_ok=True)
joblib.dump(model, "../model/boston_model.pkl")

print("✅ Boston Housing dataset saved to data/boston.csv")
print("✅ Trained model saved to model/boston_model.pkl")
