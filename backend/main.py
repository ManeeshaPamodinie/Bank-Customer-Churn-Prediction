"""FastAPI backend for the Bank Customer Churn Analytics Dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ml_pipeline import get_dataset_overview, load_pipeline, predict_customer

PIPELINE_BUNDLE: dict | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global PIPELINE_BUNDLE
    PIPELINE_BUNDLE = load_pipeline()
    yield


app = FastAPI(
    title="Bank Customer Churn Prediction API",
    description="REST API serving dataset statistics, model comparison metrics, and XGBoost churn predictions.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CustomerFeatures(BaseModel):
    Age: float = Field(..., ge=18, le=100, description="Customer age in years")
    Gender: Literal["Female", "Male"]
    Marital_Status: Literal["Divorced", "Married", "Single"]
    Education_Level: Literal["O/L", "A/L", "Diploma", "Degree", "Masters"]
    Branch_City: Literal["Colombo", "Galle", "Jaffna", "Kandy"]
    Account_Type: Literal["Current", "Fixed Deposit", "Savings"]
    Card_Type: Literal["Silver", "Gold", "Platinum", "Diamond"]
    Tenure_Years: float = Field(..., ge=0, le=50, description="Years with the bank")
    Num_Of_Products: int = Field(..., ge=1, le=10, description="Number of bank products held")
    Credit_Score: float = Field(..., ge=300, le=900, description="Customer credit score")
    Balance_LKR: float = Field(..., ge=0, description="Account balance in LKR")
    Monthly_Salary_LKR: float = Field(..., ge=0, description="Estimated monthly salary in LKR")
    Has_Loan: Literal["No", "Yes"]
    Complaints_Last_Year: int = Field(..., ge=0, le=20, description="Number of complaints in the last year")
    Is_Active_Member: Literal["No", "Yes"]


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "model": "XGBoost"}


@app.get("/api/overview")
def overview() -> dict:
    return get_dataset_overview()


NOTEBOOK_EVALUATION_RESULTS = [
    {
        "model": "Random Forest",
        "accuracy": 0.8225,
        "precision_churn": 0.709091,
        "recall_churn": 0.103175,
        "f1_churn": 0.180139,
        "confusion_matrix": [[1606, 16], [339, 39]],
        "selected": False,
    },
    {
        "model": "KNN",
        "accuracy": 0.8130,
        "precision_churn": 0.518182,
        "recall_churn": 0.150794,
        "f1_churn": 0.233607,
        "confusion_matrix": [[1569, 53], [321, 57]],
        "selected": False,
    },
    {
        "model": "XGBoost",
        "accuracy": 0.7470,
        "precision_churn": 0.394737,
        "recall_churn": 0.634921,
        "f1_churn": 0.486815,
        "confusion_matrix": [[1254, 368], [138, 240]],
        "selected": True,
    },
]


@app.get("/api/model-performance")
def model_performance() -> dict:
    return {
        "selected_model": "XGBoost",
        "selection_reason": (
            "Although Random Forest achieved higher overall accuracy (82.25%), the dataset is imbalanced "
            "(18.92% churn). XGBoost achieved the highest churn recall (63.49%) and churn F1-score (48.68%), "
            "making it the best model for identifying customers likely to leave."
        ),
        "test_samples": 2000,
        "models": NOTEBOOK_EVALUATION_RESULTS,
    }


@app.post("/api/predict")
def predict(customer: CustomerFeatures) -> dict:
    bundle = PIPELINE_BUNDLE if PIPELINE_BUNDLE is not None else load_pipeline()
    return predict_customer(customer.model_dump(), bundle)
