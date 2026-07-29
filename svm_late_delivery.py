"""
SVM Model - Late Delivery Risk Classification
Practical Assignment: Machine Learning Models & Version Control (Part A)

Dataset: DataCo Smart Supply Chain Dataset
Source: https://data.mendeley.com/datasets/8gx2fvg2k6/5
(Also mirrored on Kaggle as "DataCo Smart Supply Chain for Big Data Analysis")

USAGE:
    1. Download "DataCoSupplyChainDataset.csv" from the Mendeley link above
       and place it in this same folder.
    2. pip install pandas numpy scikit-learn matplotlib seaborn
    3. python svm_late_delivery.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import time
import os

DATA_PATH = "DataCoSupplyChainDataset.csv"
TARGET_COL = "Late_delivery_risk"
SAMPLE_SIZE = 20000
RANDOM_STATE = 42


def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Download the dataset from "
            "https://data.mendeley.com/datasets/8gx2fvg2k6/5 and place the "
            "CSV in this folder (rename it to match DATA_PATH if needed)."
        )
    df = pd.read_csv(path, encoding="latin-1")
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def prepare_features(df):
    drop_cols = [
        "Delivery Status",
        "Late_delivery_risk",
        "Days for shipping (real)",
        "Customer Email", "Customer Fname", "Customer Lname", "Customer Password",
        "Order Zipcode", "Product Description", "Product Image",
        "Order Id", "Order Item Id", "Order Item Cardprod Id", "Product Card Id",
        "order date (DateOrders)", "shipping date (DateOrders)",
        "Customer Street", "Customer Id",
    ]
    y = df[TARGET_COL]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    for col in X.select_dtypes(include=["object"]).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    X = X.fillna(X.median(numeric_only=True))
    X = X.select_dtypes(include=[np.number])

    return X, y


def main():
    df = load_data(DATA_PATH)

    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)
        print(f"Subsampled to {SAMPLE_SIZE} rows for tractable SVM training time")

    X, y = prepare_features(df)
    print(f"Feature matrix: {X.shape}, target distribution:\n{y.value_counts(normalize=True)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nTraining SVM (RBF kernel)...")
    start = time.time()
    model = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)
    train_time = time.time() - start
    print(f"Training completed in {train_time:.2f} seconds")

    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n===== SVM Performance Metrics =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"Training time: {train_time:.2f}s")
    print("\nFull classification report:")
    print(classification_report(y_test, y_pred))

    with open("svm_metrics_summary.txt", "w") as f:
        f.write("SVM Late Delivery Risk Classification - Performance Summary\n")
        f.write("=" * 60 + "\n")
        f.write(f"Rows used: {len(df)}\n")
        f.write(f"Train/test split: 80/20 (stratified)\n")
        f.write(f"Training time: {train_time:.2f} seconds\n\n")
        f.write(f"Accuracy : {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall   : {rec:.4f}\n")
        f.write(f"F1-score : {f1:.4f}\n\n")
        f.write(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["On Time", "Late"], yticklabels=["On Time", "Late"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("SVM Confusion Matrix - Late Delivery Risk")
    plt.tight_layout()
    plt.savefig("svm_confusion_matrix.png", dpi=150)
    print("\nSaved: svm_metrics_summary.txt and svm_confusion_matrix.png")
    print("Screenshot your terminal output + open the PNG for your report.")


if __name__ == "__main__":
    main()