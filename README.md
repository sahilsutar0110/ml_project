# 🌸 Iris Flower Classifier — ML Project

A complete end-to-end Machine Learning project that trains a **Random Forest classifier** on the Iris dataset and serves predictions via a **FastAPI** REST API, with experiment tracking via **MLflow** and containerization via **Docker**.

---

## 📁 Project Structure

```
ml_project/
├── api/
│   ├── __init__.py
│   └── predict.py          # FastAPI web server
├── src/
│   ├── __init__.py
│   ├── config.py           # Central config & paths
│   ├── data_preprocessing.py  # Load & split data
│   ├── train.py            # Train model + MLflow logging
│   ├── predict.py          # Inference logic
│   └── evaluate.py         # Model evaluation
├── data/
│   ├── raw/                # Original untouched data
│   └── processed/          # Cleaned data (iris.csv)
├── models/                 # Saved model artifacts (.pkl)
├── mlruns/                 # MLflow experiment tracking
├── notebooks/              # Jupyter notebooks for EDA
├── .env.example            # Environment variable template
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker container config
├── docker-compose.yml      # Multi-service Docker setup
└── README.md
```

---

## 🚀 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.14 | Core programming language |
| scikit-learn | ML model (Random Forest) |
| MLflow | Experiment tracking & model registry |
| FastAPI | REST API framework |
| Uvicorn | ASGI web server |
| Pydantic | Input validation |
| Joblib | Model serialization |
| Docker | Containerization |
| Git + GitHub | Version control |

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/sahilsutar0110/ml_project.git
cd ml_project
```

### 2. Create virtual environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\Activate.ps1

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up environment variables
```bash
# Copy the example file and fill in your values
cp .env.example .env
```

`.env` contents:
```
MODEL_NAME=iris_classifier
MLFLOW_TRACKING_URI=./mlruns
API_HOST=0.0.0.0
API_PORT=8000
```

---

## 🧠 Train the Model

```bash
# Step 1 — Preprocess data
python -m src.data_preprocessing

# Step 2 — Train the model (logs to MLflow automatically)
python -m src.train
```

**Output:**
```
✅ Data saved! Shape: (150, 5)
✅ Train size: (120, 4), Test size: (30, 4)
✅ Model trained!
   Accuracy : 0.9333
   F1 Score : 0.9333
```

---

## 📊 View MLflow Experiments

```bash
mlflow ui --port 5000
```

Open your browser at **http://localhost:5000** to compare all training runs, parameters, and metrics side by side.

---

## 🌐 Run the API

```bash
uvicorn api.predict:app --reload --port 8000
```

API will be live at **http://localhost:8000**

### Interactive API docs
Open **http://localhost:8000/docs** in your browser for the auto-generated Swagger UI.

---

## 📡 API Endpoints

### `GET /`
Health check — confirms the API is running.

**Response:**
```json
{
  "message": "🌸 Iris Classifier API is running!"
}
```

---

### `GET /health`
Service status check.

**Response:**
```json
{
  "status": "ok"
}
```

---

### `POST /predict`
Predict the iris flower type from measurements.

**Request body:**
```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

> Features: `[sepal_length, sepal_width, petal_length, petal_width]` (all in cm)

**Response:**
```json
{
  "label_id": 0,
  "flower_name": "Setosa",
  "probabilities": {
    "Setosa": 1.0,
    "Versicolor": 0.0,
    "Virginica": 0.0
  }
}
```

### Example inputs for each flower type

| Flower | Input |
|--------|-------|
| Setosa | `[5.1, 3.5, 1.4, 0.2]` |
| Versicolor | `[6.0, 2.9, 4.5, 1.5]` |
| Virginica | `[6.7, 3.3, 5.7, 2.1]` |

---

## 🐳 Run with Docker

```bash
# Build the Docker image
docker build -t iris-ml-api:latest .

# Run the container
docker run -p 8000:8000 iris-ml-api:latest

# Or use Docker Compose (API + MLflow UI together)
docker compose up --build
```

---

## 🧪 Test the API with curl

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

---

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 93.33% |
| F1 Score (weighted) | 93.33% |
| Algorithm | Random Forest (100 trees) |
| Dataset | Iris (150 samples, 3 classes) |

---

## 🌸 About the Dataset

The **Iris dataset** contains 150 flower samples across 3 species:
- **Setosa** — small petals, easy to distinguish
- **Versicolor** — medium sized
- **Virginica** — large petals

Each sample has 4 measurements (in cm):
- Sepal length, Sepal width
- Petal length, Petal width

---

## 📌 How It Works

```
Training Phase (run once):
Raw Data → Preprocess → Train Random Forest → Save .pkl + Log to MLflow

Prediction Phase (every API request):
User Input → FastAPI → Load .pkl → Predict → Return JSON
```

---

## 👤 Author

**Sahil Sutar**
- GitHub: [@sahilsutar0110](https://github.com/sahilsutar0110)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).