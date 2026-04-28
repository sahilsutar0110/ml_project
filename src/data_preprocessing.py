import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from pathlib import Path

def load_data():
    iris = load_iris(as_frame=True)
    df = iris.frame
    df.columns = [
        "sepal_length", "sepal_width",
        "petal_length", "petal_width", "target"
    ]
    processed_path = Path(__file__).parent.parent / "data" / "processed"
    processed_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path / "iris.csv", index=False)
    print(f"✅ Data saved! Shape: {df.shape}")
    print(df.head())
    return df

def split_data(df):
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"✅ Train size: {X_train.shape}, Test size: {X_test.shape}")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    df = load_data()
    split_data(df)