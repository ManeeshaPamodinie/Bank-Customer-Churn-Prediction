"""ML pipeline reproducing Bank_Customer_Churn_Prediction.ipynb preprocessing and XGBoost model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "bank_customer_churn.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
PIPELINE_PATH = ARTIFACTS_DIR / "churn_pipeline.joblib"

FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Marital_Status",
    "Education_Level",
    "Branch_City",
    "Account_Type",
    "Card_Type",
    "Tenure_Years",
    "Num_Of_Products",
    "Credit_Score",
    "Balance_LKR",
    "Monthly_Salary_LKR",
    "Has_Loan",
    "Complaints_Last_Year",
    "Is_Active_Member",
]

NUMERIC_IMPUTE_IDX = [0, 7, 9, 10, 11]
TEXT_IMPUTE_IDX = [2, 3, 4, 6]
BINARY_ENCODE_IDX = [1, 12, 14]
ORDINAL_ENCODE_IDX = [3, 6]
ONEHOT_ENCODE_IDX = [2, 4, 5]

EDUCATION_CATEGORIES = ["O/L", "A/L", "Diploma", "Degree", "Masters"]
CARD_CATEGORIES = ["Silver", "Gold", "Platinum", "Diamond"]


def train_and_save_pipeline(save: bool = True) -> dict[str, Any]:
    """Train preprocessing transformers and classifiers using the exact notebook methodology."""
    dataset = pd.read_csv(DATASET_PATH)
    X = dataset.iloc[:, :-1].values
    y = dataset.iloc[:, -1].values

    # Step 3: Handle missing values
    imputer_num = SimpleImputer(missing_values=np.nan, strategy="mean")
    X[:, NUMERIC_IMPUTE_IDX] = imputer_num.fit_transform(X[:, NUMERIC_IMPUTE_IDX])

    imputer_text = SimpleImputer(missing_values=np.nan, strategy="most_frequent")
    X[:, TEXT_IMPUTE_IDX] = imputer_text.fit_transform(X[:, TEXT_IMPUTE_IDX])

    # Step 4: Encode categorical data
    binary_encoder = OneHotEncoder(sparse_output=False, drop="if_binary")
    X[:, BINARY_ENCODE_IDX] = binary_encoder.fit_transform(X[:, BINARY_ENCODE_IDX])

    ordinal_encoder = OrdinalEncoder(categories=[EDUCATION_CATEGORIES, CARD_CATEGORIES])
    X[:, ORDINAL_ENCODE_IDX] = ordinal_encoder.fit_transform(X[:, ORDINAL_ENCODE_IDX])

    ct_onehot = ColumnTransformer(
        transformers=[("encoder", OneHotEncoder(), ONEHOT_ENCODE_IDX)],
        remainder="passthrough",
    )
    X = np.array(ct_onehot.fit_transform(X))

    # Step 5: Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=0, stratify=y
    )

    # Step 6: Feature scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Step 7: Train classification models
    classifier_rf = RandomForestClassifier(
        n_estimators=300,
        random_state=0,
        class_weight="balanced",
    )
    classifier_rf.fit(X_train, y_train)

    classifier_knn = KNeighborsClassifier(n_neighbors=5)
    classifier_knn.fit(X_train, y_train)

    number_of_stayed = np.sum(y_train == 0)
    number_of_churned = np.sum(y_train == 1)

    classifier_xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=number_of_stayed / number_of_churned,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=0,
    )
    classifier_xgb.fit(X_train, y_train)

    # Step 8: Model Evaluation
    models = {
        "Random Forest": classifier_rf,
        "KNN": classifier_knn,
        "XGBoost": classifier_xgb,
    }

    evaluation_results = []
    for model_name, classifier in models.items():
        y_pred = classifier.predict(X_test)
        cm = confusion_matrix(y_test, y_pred).tolist()
        evaluation_results.append(
            {
                "model": model_name,
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision_churn": round(
                    float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 6
                ),
                "recall_churn": round(
                    float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 6
                ),
                "f1_churn": round(
                    float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 6
                ),
                "confusion_matrix": cm,
                "selected": model_name == "XGBoost",
            }
        )

    bundle = {
        "feature_columns": FEATURE_COLUMNS,
        "imputer_num": imputer_num,
        "imputer_text": imputer_text,
        "binary_encoder": binary_encoder,
        "ordinal_encoder": ordinal_encoder,
        "ct_onehot": ct_onehot,
        "scaler": scaler,
        "model_xgb": classifier_xgb,
        "evaluation_results": evaluation_results,
    }

    if save:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, PIPELINE_PATH)

    return bundle


def load_pipeline() -> dict[str, Any]:
    """Load the saved pipeline bundle, or train and save it if not present."""
    if PIPELINE_PATH.exists():
        return joblib.load(PIPELINE_PATH)
    return train_and_save_pipeline(save=True)


def preprocess_single_customer(customer_data: dict[str, Any], bundle: dict[str, Any]) -> np.ndarray:
    """Apply exact notebook preprocessing steps to a single customer record."""
    row = np.array([[customer_data[col] for col in FEATURE_COLUMNS]], dtype=object)

    row[:, NUMERIC_IMPUTE_IDX] = bundle["imputer_num"].transform(row[:, NUMERIC_IMPUTE_IDX])
    row[:, TEXT_IMPUTE_IDX] = bundle["imputer_text"].transform(row[:, TEXT_IMPUTE_IDX])
    row[:, BINARY_ENCODE_IDX] = bundle["binary_encoder"].transform(row[:, BINARY_ENCODE_IDX])
    row[:, ORDINAL_ENCODE_IDX] = bundle["ordinal_encoder"].transform(row[:, ORDINAL_ENCODE_IDX])
    row = np.array(bundle["ct_onehot"].transform(row))
    row = bundle["scaler"].transform(row)
    return row


def predict_customer(customer_data: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Predict churn class and probability for a single customer using the XGBoost model."""
    processed = preprocess_single_customer(customer_data, bundle)
    model = bundle["model_xgb"]
    prediction = int(model.predict(processed)[0])
    probabilities = model.predict_proba(processed)[0]
    churn_probability = float(probabilities[1])
    stay_probability = float(probabilities[0])

    return {
        "prediction": prediction,
        "prediction_label": "Likely to Churn" if prediction == 1 else "Likely to Stay",
        "churn_probability": round(churn_probability, 4),
        "stay_probability": round(stay_probability, 4),
        "churn_percentage": round(churn_probability * 100, 2),
        "model_used": "XGBoost",
    }


def get_dataset_overview() -> dict[str, Any]:
    """Compute overview statistics directly from bank_customer_churn.csv."""
    dataset = pd.read_csv(DATASET_PATH)
    total_customers = int(len(dataset))
    churned_customers = int((dataset["Exited"] == 1).sum())
    stayed_customers = int((dataset["Exited"] == 0).sum())
    churn_rate = round((churned_customers / total_customers) * 100, 2)
    stayed_rate = round((stayed_customers / total_customers) * 100, 2)

    return {
        "total_customers": total_customers,
        "stayed_customers": stayed_customers,
        "churned_customers": churned_customers,
        "churn_rate": churn_rate,
        "stayed_rate": stayed_rate,
    }


if __name__ == "__main__":
    trained_bundle = train_and_save_pipeline(save=True)
    print("Saved pipeline to:", PIPELINE_PATH)
    print("Overview:", get_dataset_overview())
    print("Evaluation Results:")
    for item in trained_bundle["evaluation_results"]:
        print(item)
