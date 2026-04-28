import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix
)
from pathlib import Path
from src.data_preprocessing import load_data, split_data

MODEL_PATH = Path(__file__).parent.parent / "models" / "iris_classifier.pkl"

LABELS = ["Setosa", "Versicolor", "Virginica"]

def evaluate():
    model = joblib.load(MODEL_PATH)
    df = load_data()
    _, X_test, _, y_test = split_data(df)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, average="weighted")

    print("=" * 40)
    print("       MODEL EVALUATION REPORT")
    print("=" * 40)
    print(f"  Accuracy  : {acc:.4f} ({acc*100:.1f}%)")
    print(f"  F1 Score  : {f1:.4f}")
    print("=" * 40)
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=LABELS))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
    print("\nRows = Actual | Columns = Predicted")

if __name__ == "__main__":
    evaluate()