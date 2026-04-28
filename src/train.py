import mlflow
import mlflow.sklearn
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from pathlib import Path
from src.data_preprocessing import load_data, split_data

MODEL_DIR = Path(__file__).parent.parent / "models"
MLFLOW_TRACKING_URI = "./mlruns"
MODEL_NAME = "iris_classifier"

def train(n_estimators=100, max_depth=5):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MODEL_NAME)

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    with mlflow.start_run():
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1  = f1_score(y_test, preds, average="weighted")

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        mlflow.sklearn.log_model(model, "model")

        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_DIR / f"{MODEL_NAME}.pkl")

        print(f"✅ Model trained!")
        print(f"   Accuracy : {acc:.4f}")
        print(f"   F1 Score : {f1:.4f}")
        print(classification_report(y_test, preds))

if __name__ == "__main__":
    train()