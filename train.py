## train.py
import argparse
import joblib
import os
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# -------------------------
# Read command-line arguments
# -------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--input_data",
    type=str,
    required=True
)

parser.add_argument(
    "--model_output",
    type=str,
    required=True
)

args = parser.parse_args()

# -------------------------
# Load training dataset
# -------------------------

df = pd.read_csv(
    args.input_data,
    sep=";"
)

# -------------------------
# Prepare features and target
# -------------------------

df["y"] = df["y"].map({
    "yes": 1,
    "no": 0
})

X = df.drop("y", axis=1)
y = df["y"]

# -------------------------
# Preprocessing
# -------------------------

categorical_columns = X.select_dtypes(include="object").columns

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)

# -------------------------
# Create and train model
# -------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(random_state=42)
        )
    ]
)

model.fit(X, y)

# -------------------------
# Save trained model
# -------------------------

os.makedirs(args.model_output, exist_ok=True)

joblib.dump(
    model,
    os.path.join(args.model_output, "bank_model.pkl")
)

print("Training complete.")
