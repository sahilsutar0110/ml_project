import joblib
import numpy as np
from pathlib import Path

MODEL_PATH = Path(__file__).parent.parent / "models" / "iris_classifier.pkl"

LABELS = {
    0: "Setosa",
    1: "Versicolor", 
    2: "Virginica"
}

_model = None

def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        print("✅ Model loaded!")
    return _model

def predict(features: list[float]) -> dict:
    model = get_model()
    arr = np.array(features).reshape(1, -1)
    label_id = int(model.predict(arr)[0])
    proba = model.predict_proba(arr)[0].tolist()
    return {
        "label_id": label_id,
        "flower_name": LABELS[label_id],
        "probabilities": {
            "Setosa": round(proba[0], 4),
            "Versicolor": round(proba[1], 4),
            "Virginica": round(proba[2], 4)
        }
    }

if __name__ == "__main__":
    test_input = [5.1, 3.5, 1.4, 0.2]
    result = predict(test_input)
    print(f"Input   : {test_input}")
    print(f"Flower  : {result['flower_name']}")
    print(f"Probabilities: {result['probabilities']}")