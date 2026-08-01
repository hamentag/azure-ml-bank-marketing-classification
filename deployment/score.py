## score.py
import os
import glob
import joblib
import pandas as pd
from pathlib import Path
from typing import List


def init():
    global model
    global output_path

    model_dir = os.environ["AZUREML_MODEL_DIR"]
    model_file = glob.glob(f"{model_dir}/*/*.pkl")[0]

    model = joblib.load(model_file)

    # Azure ML output folder
    output_path = os.environ["AZUREML_BI_OUTPUT_PATH"]


def run(mini_batch: List[str]):

    processed = []

    for file in mini_batch:

        df = pd.read_csv(
            file,
            sep=";"
        )

        # Remove target column if present
        if "y" in df.columns:
            features = df.drop(columns=["y"])
        else:
            features = df

        #t,,
        print(df.columns.tolist())
        
        predictions = model.predict(features)

        result = df.copy()
        result["prediction"] = predictions

        output_file = os.path.join(
            output_path,
            Path(file).stem + "_predictions.csv"
        )

        result.to_csv(
            output_file,
            index=False
        )

        processed.append(file)

    return processed