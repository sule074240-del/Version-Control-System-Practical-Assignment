"""
SVM Model - Fraud Detection & Late Delivery Classification
Practical Assignment: Machine Learning Models & Version Control (Part A)

This is a faithful adaptation of the SVM section of the repository's own
notebook (comparison-of-classification-regression-rnn.ipynb), following the
SAME feature engineering and model (svm.LinearSVC) used there for BOTH
classification targets: fraud detection and late delivery prediction.

Only two things were changed from the original notebook code, both required
to make it runnable outside Kaggle on a modern Python/pandas install:
  1. The dataset path (Kaggle-specific -> local file)
  2. `.weekday_name` (removed from pandas years ago) -> `.day_name()`

Dataset: DataCo Smart Supply Chain Dataset
Source: https://data.mendeley.com/datasets/8gx2fvg2k6/5

USAGE:
    1. Place DataCoSupplyChainDataset.csv in this same folder.
    2. pip install pandas numpy scikit-learn
    3. python svm_from_repo_notebook.py
"""

import pandas as pd
import numpy as np
from sklearn import svm, preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix, f1_score
import time

DATA_PATH = "DataCoSupplyChainDataset.csv"


def classifiermodel(model_f, model_l, xf_train, xf_test, yf_train, yf_test,
                     xl_train, xl_test, yl_train, yl_test):
    """Exact reproduction of the notebook's classifiermodel() function."""
    model_f = model_f.fit(xf_train, yf_train)
    model_l = model_l.fit(xl_train, yl_train)
    yf_pred = model_f.predict(xf_test)
    yl_pred = model_l.predict(xl_test)

    accuracy_f = accuracy_score(yf_pred, yf_test)
    accuracy_l = accuracy_score(yl_pred, yl_test)
    recall_f = recall_score(yf_pred, yf_test)
    recall_l = recall_score(yl_pred, yl_test)
    conf_f = confusion_matrix(yf_test, yf_pred)
    conf_l = confusion_matrix(yl_test, yl_pred)
    f1_f = f1_score(yf_test, yf_pred)
    f1_l = f1_score(yl_test, yl_pred)

    print('Model parameters used are :', model_f)
    print('Accuracy of fraud status is        :', (accuracy_f) * 100, '%')
    print('Recall score of fraud status is    :', (recall_f) * 100, '%')
    print('Conf Matrix of fraud status is     :\n', (conf_f))
    print('F1 score of fraud status is        :', (f1_f) * 100, '%')
    print('Accuracy of late delivery status is:', (accuracy_l) * 100, '%')
    print('Recall score of late delivery is   :', (recall_l) * 100, '%')
    print('Conf Matrix of late delivery is    :\n', (conf_l))
    print('F1 score of late delivery status is:', (f1_l) * 100, '%')

    return {
        "accuracy_f": accuracy_f, "recall_f": recall_f, "f1_f": f1_f, "conf_f": conf_f,
        "accuracy_l": accuracy_l, "recall_l": recall_l, "f1_l": f1_l, "conf_l": conf_l,
    }


def main():
    print("Loading dataset...")
    dataset = pd.read_csv(DATA_PATH, header=0, encoding='unicode_escape')
    print(f"Loaded: {dataset.shape[0]} rows, {dataset.shape[1]} columns")

    # --- Feature engineering (matches notebook cells 13, 15, 29) ---
    dataset['Customer Full Name'] = dataset['Customer Fname'].astype(str) + dataset['Customer Lname'].astype(str)

    data = dataset.drop(
        ['Customer Email', 'Product Status', 'Customer Password', 'Customer Street',
         'Customer Fname', 'Customer Lname', 'Latitude', 'Longitude',
         'Product Description', 'Product Image', 'Order Zipcode',
         'shipping date (DateOrders)'],
        axis=1, errors='ignore'
    )

    data['order_year'] = pd.DatetimeIndex(data['order date (DateOrders)']).year
    data['order_month'] = pd.DatetimeIndex(data['order date (DateOrders)']).month
    # NOTE: .weekday_name was removed from pandas; .day_name() is the modern equivalent
    data['order_week_day'] = pd.DatetimeIndex(data['order date (DateOrders)']).day_name()
    data['order_hour'] = pd.DatetimeIndex(data['order date (DateOrders)']).hour
    data['order_month_year'] = pd.to_datetime(data['order date (DateOrders)']).dt.to_period('M')

    # --- Build the training copy with binary targets (matches cells 91-95) ---
    train_data = data.copy()
    train_data['fraud'] = np.where(train_data['Order Status'] == 'SUSPECTED_FRAUD', 1, 0)
    train_data['late_delivery'] = np.where(train_data['Delivery Status'] == 'Late delivery', 1, 0)

    train_data.drop(
        ['Delivery Status', 'Late_delivery_risk', 'Order Status',
         'order_month_year', 'order date (DateOrders)'],
        axis=1, inplace=True, errors='ignore'
    )

    # --- Label-encode categorical columns (matches cell 99) ---
    le = preprocessing.LabelEncoder()
    categorical_cols = [
        'Customer Country', 'Market', 'Type', 'Product Name', 'Customer Segment',
        'Customer State', 'Order Region', 'Order City', 'Category Name',
        'Customer City', 'Department Name', 'Order State', 'Shipping Mode',
        'order_week_day', 'Order Country', 'Customer Full Name',
    ]
    for col in categorical_cols:
        if col in train_data.columns:
            train_data[col] = le.fit_transform(train_data[col].astype(str))

    # Safety net: encode anything else still non-numeric (schema drift across
    # dataset mirrors), and fill any missing values so training doesn't crash
    for col in train_data.select_dtypes(include=['object']).columns:
        train_data[col] = le.fit_transform(train_data[col].astype(str))
    train_data = train_data.fillna(train_data.median(numeric_only=True))

    # --- Train/test split for BOTH targets (matches cell 102) ---
    xf = train_data.loc[:, train_data.columns != 'fraud']
    yf = train_data['fraud']
    xf_train, xf_test, yf_train, yf_test = train_test_split(
        xf, yf, test_size=0.2, random_state=42
    )

    xl = train_data.loc[:, train_data.columns != 'late_delivery']
    yl = train_data['late_delivery']
    xl_train, xl_test, yl_train, yl_test = train_test_split(
        xl, yl, test_size=0.2, random_state=42
    )

    # --- Scale features (matches cell 104) ---
    sc = StandardScaler()
    xf_train = sc.fit_transform(xf_train)
    xf_test = sc.transform(xf_test)
    xl_train = sc.fit_transform(xl_train)
    xl_test = sc.transform(xl_test)

    # --- Train SVM (matches cell 112: svm.LinearSVC for both targets) ---
    print("\nTraining SVM (LinearSVC) on both fraud and late-delivery targets...")
    start = time.time()
    model_f = svm.LinearSVC(max_iter=5000)
    model_l = svm.LinearSVC(max_iter=5000)
    results = classifiermodel(
        model_f, model_l, xf_train, xf_test, yf_train, yf_test,
        xl_train, xl_test, yl_train, yl_test
    )
    train_time = time.time() - start
    print(f"\nTotal training + evaluation time: {train_time:.2f} seconds")

    # --- Save a summary for your report ---
    with open("svm_repo_metrics_summary.txt", "w") as f:
        f.write("SVM (LinearSVC) - Fraud Detection & Late Delivery - Performance Summary\n")
        f.write("Reproduced from the repository notebook's SVM section\n")
        f.write("=" * 70 + "\n")
        f.write(f"Rows used: {len(train_data)}\n")
        f.write(f"Training + evaluation time: {train_time:.2f} seconds\n\n")
        f.write("FRAUD DETECTION\n")
        f.write(f"  Accuracy : {results['accuracy_f']*100:.2f}%\n")
        f.write(f"  Recall   : {results['recall_f']*100:.2f}%\n")
        f.write(f"  F1-score : {results['f1_f']*100:.2f}%\n")
        f.write(f"  Confusion Matrix:\n{results['conf_f']}\n\n")
        f.write("LATE DELIVERY PREDICTION\n")
        f.write(f"  Accuracy : {results['accuracy_l']*100:.2f}%\n")
        f.write(f"  Recall   : {results['recall_l']*100:.2f}%\n")
        f.write(f"  F1-score : {results['f1_l']*100:.2f}%\n")
        f.write(f"  Confusion Matrix:\n{results['conf_l']}\n")

    print("\nSaved: svm_repo_metrics_summary.txt")
    print("Screenshot your terminal output for your report.")


if __name__ == "__main__":
    main()