# Bank Customer Churn Analytics Dashboard

A  modern banking analytics dashboard built on top of `bank_customer_churn.csv` and `Bank_Customer_Churn_Prediction.ipynb`, powered by **FastAPI**, **XGBoost**, **Chart.js**, and **Vanilla JavaScript**.

## Features

- **Overview:** Displays actual dataset statistics (`10,000` customers, `8,108` stayed, `1,892` churned, `18.92%` churn rate) and an interactive churn distribution chart.
- **Customer Prediction:** 15-feature customer input form with dropdowns, numerical inputs, sample presets, and real-time churn probability predictions via the FastAPI XGBoost backend.
- **Model Performance:** Compares **Random Forest**, **KNN**, and **XGBoost** using the exact evaluation metrics (Accuracy, Precision, Recall, F1-Score) from the notebook.

## Project Structure

```text
Bank-Customer-Churn-Dashboard/
├── bank_customer_churn.csv
├── Bank_Customer_Churn_Prediction.ipynb
├── backend/
│   ├── main.py              # FastAPI REST API
│   ├── ml_pipeline.py       # Notebook preprocessing + XGBoost pipeline
│   ├── requirements.txt     # Backend Python dependencies
│   └── artifacts/           # Saved joblib pipeline (auto-generated on first run)
└── frontend/
    ├── index.html           # Dashboard UI
    ├── styles.css           # Dark-mode responsive styles
    └── app.js               # Vanilla JS + Chart.js + REST API integration
```

## Getting Started (Run Locally)

### 1. Clone the Repository

```bash
git clone <your-github-repo-url>
cd Bank-Customer-Churn-Dashboard
```

### 2. Set Up & Start the Backend (Terminal 1)

Create a virtual environment inside `backend/`, install the dependencies, and start the FastAPI server:

#### On Windows (PowerShell)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

#### On macOS / Linux

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

> **Note:** On the first run, the backend automatically runs the preprocessing and XGBoost training pipeline from `bank_customer_churn.csv` and saves `backend/artifacts/churn_pipeline.joblib`. Subsequent startups load the saved model immediately.

### 3. Start the Frontend (Terminal 2)

Open a **second terminal** in the project root folder and serve the `frontend/` directory:

```bash
cd frontend
python -m http.server 5500 --bind 127.0.0.1
```

*(On macOS/Linux, use `python3` if `python` is not mapped to Python 3.)*

### 4. Open the Dashboard

Open your browser and go to:

**http://127.0.0.1:5500**

You should see **API Connected** in the top-right corner.

## API Endpoints

- `GET /api/health` — Backend health check
- `GET /api/overview` — Dataset summary counts and churn rate
- `GET /api/model-performance` — Random Forest, KNN, and XGBoost evaluation metrics
- `POST /api/predict` — Predicts customer churn class and probability from 15 input features
