# =========================================================
# File Name: end_to_end_ml_pipeline.py
# Project: End-to-End Machine Learning Pipeline
# Dataset: titanic.csv
# Model Output: titanic_pipeline.pkl
# =========================================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ---------------------------------------------------------
# 2. Load Dataset
# ---------------------------------------------------------
file_name = "titanic.csv"   # Dataset file name
df = pd.read_csv(file_name)

# ---------------------------------------------------------
# 3. Separate Features and Target
# ---------------------------------------------------------
X = df.drop("Survived", axis=1)
y = df["Survived"]

# ---------------------------------------------------------
# 4. Identify Numerical and Categorical Columns
# ---------------------------------------------------------
num_features = X.select_dtypes(include=["int64", "float64"]).columns
cat_features = X.select_dtypes(include=["object"]).columns

# ---------------------------------------------------------
# 5. Create Preprocessing Pipelines
# ---------------------------------------------------------

# Numerical preprocessing
num_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

# Categorical preprocessing
cat_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_transformer, num_features),
        ("cat", cat_transformer, cat_features)
    ]
)

# ---------------------------------------------------------
# 6. Create Full ML Pipeline
# ---------------------------------------------------------
model_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# ---------------------------------------------------------
# 7. Train-Test Split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------------
# 8. Train Model
# ---------------------------------------------------------
model_pipeline.fit(X_train, y_train)

# ---------------------------------------------------------
# 9. Make Predictions
# ---------------------------------------------------------
y_pred = model_pipeline.predict(X_test)

# ---------------------------------------------------------
# 10. Evaluation Metrics
# ---------------------------------------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("===== Model Evaluation =====")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

# ---------------------------------------------------------
# 11. Save Pipeline Model
# ---------------------------------------------------------
model_file_name = "titanic_pipeline.pkl"
joblib.dump(model_pipeline, model_file_name)

print(f"\nModel saved successfully as '{model_file_name}'")
