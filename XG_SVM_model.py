"""
XGBOOST REGRESSION + SVM CLASSIFICATION — Merged Model
Practical Assignment: Machine Learning Models & Version Control (Parts A & B)

This file merges two independently developed models:
  - SVM Classification (svm_late_delivery.py): Late-delivery prediction via RBF-kernel SVC
  - XGBoost Regression (XG_boost_model.py): Sales & order-quantity prediction via XGBRegressor

Merge approach: XGBoost's preprocessing pipeline (one-hot encoding, full dataset) is used
as the shared foundation. The SVM classifier operates on a 20k-row subsample of the same
preprocessed feature matrix, using its own StandardScaler. Both sections produce independent
output files and visualizations.

Dataset: DataCo Smart Supply Chain Dataset
Source: https://data.mendeley.com/datasets/8gx2fvg2k6/5

USAGE:
    1. Place DataCoSupplyChainDataset.csv in this same folder.
    2. pip install pandas numpy scikit-learn matplotlib seaborn xgboost
    3. python XG_SVM_model.py
"""

# ============================================================
# MERGED IMPORTS (combined from both original files, deduplicated)
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import datetime as dt
import calendar
import warnings
import itertools
import shutil
import time
import os
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict
from sklearn import svm, metrics, tree, preprocessing, linear_model
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge, LinearRegression, LogisticRegression, ElasticNet, Lasso
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              GradientBoostingRegressor, BaggingClassifier, ExtraTreesClassifier)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report,
                             mean_squared_error, roc_curve, auc)
from sklearn.svm import SVC
from sklearn.datasets import load_iris, make_regression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.kernel_ridge import KernelRidge

warnings.filterwarnings('ignore')

# ============================================================
# CONSTANTS
# ============================================================
DATA_PATH = "DataCoSupplyChainDataset.csv"
SVM_SAMPLE_SIZE = 20000      # RBF SVM is O(n²); subsample for tractability
RANDOM_STATE = 42


# ============================================================
# SECTION 1 — DATA LOADING
# ============================================================
print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Could not find '{DATA_PATH}'. Download the dataset from "
        "https://data.mendeley.com/datasets/8gx2fvg2k6/5 and place the "
        "CSV in this folder."
    )

dataset = pd.read_csv(DATA_PATH, header=0, encoding='unicode_escape')
print(f"Loaded: {dataset.shape[0]} rows, {dataset.shape[1]} columns")
print("\nFirst 5 rows of dataset:")
print(dataset.head(5))

# ============================================================
# SECTION 2 — DATA CLEANING  (from XG_boost_model.py)
# ============================================================
print("\n" + "=" * 60)
print("DATA CLEANING")
print("=" * 60)

print("\nMissing values per column:")
print(dataset.apply(lambda x: sum(x.isnull())))

# Combine first + last name
dataset['Customer Full Name'] = (
    dataset['Customer Fname'].astype(str) + dataset['Customer Lname'].astype(str)
)

# Drop unimportant columns
data = dataset.drop([
    'Customer Email', 'Product Status', 'Customer Password', 'Customer Street',
    'Customer Fname', 'Customer Lname', 'Latitude', 'Longitude',
    'Product Description', 'Product Image', 'Order Zipcode',
    'shipping date (DateOrders)'
], axis=1)
print("\nShape after dropping columns:", data.shape)

# Fill missing zipcodes
data['Customer Zipcode'] = data['Customer Zipcode'].fillna(0)
print("Filled missing Customer Zipcode values with 0.")

# ============================================================
# SECTION 3 — EXPLORATORY DATA ANALYSIS  (from XG_boost_model.py)
# ============================================================
print("\n" + "=" * 60)
print("DATA ANALYSIS")
print("=" * 60)

# Correlation with Sales
print("\n--- Correlation with Sales ---")
numeric_cols = data.select_dtypes(include=np.number)
corr_with_sales = numeric_cols.corr()['Sales'].sort_values(ascending=False)
print(corr_with_sales.head(10))

# Market & Region
market = data.groupby('Market')
region = data.groupby('Order Region')
print("\nTotal sales by Market:")
print(market['Sales per customer'].sum().sort_values(ascending=False))
print("\nTotal sales by Region:")
print(region['Sales per customer'].sum().sort_values(ascending=False))

# Category
cat = data.groupby('Category Name')
print("\nTotal sales by Category (top 10):")
print(cat['Sales per customer'].sum().sort_values(ascending=False).head(10))
print("\nAverage sales by Category (top 10):")
print(cat['Sales per customer'].mean().sort_values(ascending=False).head(10))
print("\nAverage price by Category (top 10):")
print(cat['Product Price'].mean().sort_values(ascending=False).head(10))

print("\n--- Product Price vs Sales ---")
print("Correlation between Product Price and Sales per customer:",
      data['Product Price'].corr(data['Sales per customer']))

# Time features
data['order_year'] = pd.DatetimeIndex(data['order date (DateOrders)']).year
data['order_month'] = pd.DatetimeIndex(data['order date (DateOrders)']).month
# NOTE: .day_name (NOT .weekday_name removed from pandas)
data['order_week_day'] = pd.DatetimeIndex(data['order date (DateOrders)']).day_name
data['order_hour'] = pd.DatetimeIndex(data['order date (DateOrders)']).hour
data['order_month_year'] = pd.to_datetime(data['order date (DateOrders)']).dt.to_period('M')

# Quarterly sales
quater = data.groupby('order_month_year')
quartersales = quater['Sales'].sum().resample('Q').mean()
print("\nAverage quarterly sales:")
print(quartersales)

# Sales trends
print("\nAverage sales per year:")
print(data.groupby('order_year')['Sales'].mean())
print("\nAverage sales per week day:")
print(data.groupby('order_week_day')['Sales'].mean())
print("\nAverage sales per hour:")
print(data.groupby('order_hour')['Sales'].mean())
print("\nAverage sales per month:")
print(data.groupby('order_month')['Sales'].mean())

# Payment types
print("\n--- Payment Types ---")
print("Unique payment types:", data['Type'].unique())
print("\nPayment method counts by region:")
for pmt in ['TRANSFER', 'CASH', 'PAYMENT', 'DEBIT']:
    print(f"\n{pmt}:")
    print(data[data['Type'] == pmt]['Order Region'].value_counts())

# Loss analysis
loss = data[(data['Benefit per order'] < 0)]
print("\n--- Loss Analysis ---")
print("Total revenue lost with orders:", loss['Benefit per order'].sum())
print("\nTop 10 products with most loss:")
print(loss['Category Name'].value_counts().nlargest(10))
print("\nTop 10 regions with most loss:")
print(loss['Order Region'].value_counts().nlargest(10))

# Fraud analysis
print("\n--- Fraud Analysis ---")
xyz = data[(data['Type'] != 'TRANSFER') & (data['Order Status'] == 'SUSPECTED_FRAUD')]
print("Fraud by region (non-TRANSFER types):")
print(xyz['Order Region'].value_counts())
high_fraud = data[(data['Order Status'] == 'SUSPECTED_FRAUD') & (data['Type'] == 'TRANSFER')]
print("\nRegions with highest fraud (TRANSFER):")
print(high_fraud['Order Region'].value_counts())
high_fraud1 = data[(data['Order Status'] == 'SUSPECTED_FRAUD')]
high_fraud2 = data[(data['Order Status'] == 'SUSPECTED_FRAUD') & (data['Order Region'] == 'Western Europe')]
print("\nTop 10 fraud categories (all regions):")
print(high_fraud1['Category Name'].value_counts().nlargest(10))
print("\nTop 10 fraud categories (Western Europe):")
print(high_fraud2['Category Name'].value_counts().nlargest(10))
cus = data[(data['Order Status'] == 'SUSPECTED_FRAUD')]
print("\nTop 10 customers with most fraud:")
print(cus['Customer Full Name'].value_counts().nlargest(10))
amount = data[(data['Customer Full Name'] == 'MarySmith') & (data['Order Status'] == 'SUSPECTED_FRAUD')]
print("\nMary Smith total fraud amount:", amount['Sales'].sum())

# Late delivery
print("\n--- Late Delivery Analysis ---")
late_del = data[(data['Delivery Status'] == 'Late delivery')]
print("Top 10 products with most late deliveries:")
print(late_del['Category Name'].value_counts().nlargest(10))
xyz1 = data[(data['Late_delivery_risk'] == 1)]
xyz2 = data[(data['Delivery Status'] == 'Late delivery')]
print("\nLate delivery risk vs actual late delivery by region:")
for region_name in data['Order Region'].value_counts().keys():
    risk_count = xyz1[xyz1['Order Region'] == region_name].shape[0]
    late_count = xyz2[xyz2['Order Region'] == region_name].shape[0]
    if risk_count > 0 or late_count > 0:
        print(f"  {region_name}: Risk={risk_count}, Actual Late={late_count}")
print("\nLate deliveries by shipping method:")
for mode in ['Standard Class', 'First Class', 'Second Class', 'Same Day']:
    count = data[(data['Delivery Status'] == 'Late delivery') & (data['Shipping Mode'] == mode)].shape[0]
    print(f"  {mode}: {count}")

# ============================================================
# SECTION 4 — CUSTOMER SEGMENTATION (RFM ANALYSIS)
# ============================================================
print("\n" + "=" * 60)
print("CUSTOMER SEGMENTATION (RFM ANALYSIS)")
print("=" * 60)

data['TotalPrice'] = data['Order Item Quantity'] * data['Order Item Total']
print("Last order date in dataset:", data['order date (DateOrders)'].max())

present = dt.datetime(2018, 2, 1)
data['order date (DateOrders)'] = pd.to_datetime(data['order date (DateOrders)'])

Customer_seg = data.groupby('Order Customer Id').agg({
    'order date (DateOrders)': lambda x: (present - x.max()).days,
    'Order Id': lambda x: len(x),
    'TotalPrice': lambda x: x.sum()
})
Customer_seg['order date (DateOrders)'] = Customer_seg['order date (DateOrders)'].astype(int)
Customer_seg.rename(columns={
    'order date (DateOrders)': 'R_Value',
    'Order Id': 'F_Value',
    'TotalPrice': 'M_Value'
}, inplace=True)
print("\nRFM table (first 5 rows):")
print(Customer_seg.head())

quantiles = Customer_seg.quantile(q=[0.25, 0.5, 0.75])
quantiles = quantiles.to_dict()
print("\nRFM Quantiles:")
print(Customer_seg.quantile(q=[0.25, 0.5, 0.75]))


def R_Score(a, b, c):
    if a <= c[b][0.25]:
        return 1
    elif a <= c[b][0.50]:
        return 2
    elif a <= c[b][0.75]:
        return 3
    else:
        return 4


def FM_Score(x, y, z):
    if x <= z[y][0.25]:
        return 4
    elif x <= z[y][0.50]:
        return 3
    elif x <= z[y][0.75]:
        return 2
    else:
        return 1


Customer_seg['R_Score'] = Customer_seg['R_Value'].apply(R_Score, args=('R_Value', quantiles))
Customer_seg['F_Score'] = Customer_seg['F_Value'].apply(FM_Score, args=('F_Value', quantiles))
Customer_seg['M_Score'] = Customer_seg['M_Value'].apply(FM_Score, args=('M_Value', quantiles))
print("\nRFM with scores (first 5 rows):")
print(Customer_seg.head())

Customer_seg['RFM_Score'] = (Customer_seg.R_Score.astype(str) +
                             Customer_seg.F_Score.astype(str) +
                             Customer_seg.M_Score.astype(str))
print("\nRFM with combined score (first 5 rows):")
print(Customer_seg.head())

count = Customer_seg['RFM_Score'].unique()
print("\nUnique RFM segments:", sorted(count))
print("Total unique segments:", len(count))

Customer_seg['RFM_Total_Score'] = Customer_seg[['R_Score', 'F_Score', 'M_Score']].sum(axis=1)
print("Unique RFM total scores:", sorted(Customer_seg['RFM_Total_Score'].unique()))


def RFM_Total_Score(df):
    if df['RFM_Total_Score'] >= 11:
        return 'Champions'
    elif df['RFM_Total_Score'] == 10:
        return 'Loyal Customers'
    elif df['RFM_Total_Score'] == 9:
        return 'Recent Customers'
    elif df['RFM_Total_Score'] == 8:
        return 'Promising'
    elif df['RFM_Total_Score'] == 7:
        return 'Customers Needing Attention'
    elif df['RFM_Total_Score'] == 6:
        return 'Cant lose them'
    elif df['RFM_Total_Score'] == 5:
        return 'At Risk'
    else:
        return 'Lost'


Customer_seg['Customer_Segmentation'] = Customer_seg.apply(RFM_Total_Score, axis=1)
print("\nCustomer segmentation (first 5 rows):")
print(Customer_seg.head())
print("\nCustomer segmentation distribution:")
print(Customer_seg['Customer_Segmentation'].value_counts())

print("\nTop 10 churned best customers (RFM 411):")
churned = Customer_seg[(Customer_seg['RFM_Score'] == '411')].sort_values('M_Value', ascending=False).head(10)
print(churned)

print("\nTop 10 new best customers (RFM 144/143):")
new_best = Customer_seg[(Customer_seg['RFM_Score'] == '144') | (Customer_seg['RFM_Score'] == '143')].sort_values('M_Value', ascending=False).head(10)
print(new_best)


# ============================================================
# SECTION 5 — SHARED PREPROCESSING  (XGBoost pipeline)
# ============================================================
print("\n" + "=" * 60)
print("DATA MODELLING — Shared Preprocessing")
print("=" * 60)

train_data = data.copy()

# Create binary targets
train_data['fraud'] = np.where(train_data['Order Status'] == 'SUSPECTED_FRAUD', 1, 0)
train_data['late_delivery'] = np.where(train_data['Delivery Status'] == 'Late delivery', 1, 0)

# Drop columns: repeated values, leaky features, high-cardinality categoricals
train_data.drop([
    'Delivery Status', 'Late_delivery_risk', 'Order Status', 'order_month_year',
    'order date (DateOrders)',
    # Leaky (derived from Sales)
    'Sales per customer', 'Benefit per order', 'Order Item Total', 'TotalPrice',
    # High-cardinality categoricals
    'Customer Full Name', 'Product Name', 'Customer City', 'Order City',
    'Customer State', 'Order State', 'Order Country', 'Customer Country',
    'Customer Zipcode'
], axis=1, inplace=True)

print("\nData types after cleanup:")
print(train_data.dtypes)

# One-hot encode low-cardinality categoricals
low_card_cols = ['Type', 'Customer Segment', 'Shipping Mode', 'Market',
                 'Department Name', 'Order Region', 'order_week_day', 'Category Name']
train_data = pd.get_dummies(train_data, columns=low_card_cols, drop_first=True)

print("\nFirst 5 rows after encoding:")
print(train_data.head())
print('New feature count:', train_data.shape[1])


# ============================================================
# SECTION 6 — SVM CLASSIFICATION  (from svm_late_delivery.py, adapted)
# ============================================================
print("\n" + "=" * 60)
print("CLASSIFICATION MODEL — SVM (RBF Kernel)")
print("=" * 60)

# Build feature matrix and target for SVM
svm_target_cols = ['late_delivery', 'fraud', 'Sales', 'Order Item Quantity']
X_svm = train_data.loc[:, ~train_data.columns.isin(svm_target_cols)]
y_svm = train_data['late_delivery']

print(f"SVM target distribution (late_delivery):\n{y_svm.value_counts(normalize=True)}")

# Subsample for tractable RBF SVM training (original svm_late_delivery used 20k)
if len(X_svm) > SVM_SAMPLE_SIZE:
    # Use train_data's index for consistent subsampling
    idx = np.random.RandomState(RANDOM_STATE).choice(
        X_svm.index, size=SVM_SAMPLE_SIZE, replace=False
    )
    X_svm = X_svm.loc[idx]
    y_svm = y_svm.loc[idx]
    print(f"Subsampled to {SVM_SAMPLE_SIZE} rows for tractable RBF-SVM training")

print(f"SVM feature matrix: {X_svm.shape}")

# Train/test split
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_svm, y_svm, test_size=0.2, random_state=RANDOM_STATE, stratify=y_svm
)

# StandardScaler (SVM requires it; kept separate from XGBoost's MinMaxScaler)
scaler_svm = StandardScaler()
X_train_s_scaled = scaler_svm.fit_transform(X_train_s)
X_test_s_scaled = scaler_svm.transform(X_test_s)

# Train SVM
print("\nTraining SVM (RBF kernel)...")
start_svm = time.time()
svm_model = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE)
svm_model.fit(X_train_s_scaled, y_train_s)
svm_train_time = time.time() - start_svm
print(f"Training completed in {svm_train_time:.2f} seconds")

# Predict & evaluate
y_svm_pred = svm_model.predict(X_test_s_scaled)

svm_acc = accuracy_score(y_test_s, y_svm_pred)
svm_prec = precision_score(y_test_s, y_svm_pred)
svm_rec = recall_score(y_test_s, y_svm_pred)
svm_f1 = f1_score(y_test_s, y_svm_pred)

print("\n===== SVM Performance Metrics =====")
print(f"Accuracy : {svm_acc:.4f}")
print(f"Precision: {svm_prec:.4f}")
print(f"Recall   : {svm_rec:.4f}")
print(f"F1-score : {svm_f1:.4f}")
print(f"Training time: {svm_train_time:.2f}s")
print("\nFull classification report:")
print(classification_report(y_test_s, y_svm_pred))

# Save metrics
with open("svm_metrics_summary.txt", "w") as f:
    f.write("SVM Late Delivery Risk Classification - Performance Summary\n")
    f.write("=" * 60 + "\n")
    f.write(f"Rows used: {len(y_svm)}\n")
    f.write(f"Train/test split: 80/20 (stratified)\n")
    f.write(f"Training time: {svm_train_time:.2f} seconds\n\n")
    f.write(f"Accuracy : {svm_acc:.4f}\n")
    f.write(f"Precision: {svm_prec:.4f}\n")
    f.write(f"Recall   : {svm_rec:.4f}\n")
    f.write(f"F1-score : {svm_f1:.4f}\n\n")
    f.write(classification_report(y_test_s, y_svm_pred))

# Confusion matrix heatmap
cm_svm = confusion_matrix(y_test_s, y_svm_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_svm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["On Time", "Late"], yticklabels=["On Time", "Late"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("SVM Confusion Matrix - Late Delivery Risk")
plt.tight_layout()
plt.savefig("svm_confusion_matrix.png", dpi=150)
print("\nSaved: svm_metrics_summary.txt and svm_confusion_matrix.png")


# ============================================================
# SECTION 7 — XGBOOST REGRESSION  (from XG_boost_model.py)
# ============================================================
print("\n" + "=" * 60)
print("REGRESSION MODEL — XGBoost")
print("=" * 60)

# Split for Sales prediction
xs = train_data.loc[:, ~train_data.columns.isin(['Sales', 'Order Item Quantity'])]
ys = train_data['Sales']
xs_train, xs_test, ys_train, ys_test = train_test_split(
    xs, ys, test_size=0.3, random_state=RANDOM_STATE
)

# Split for Order Quantity prediction
xq = train_data.loc[:, ~train_data.columns.isin(['Order Item Quantity', 'Sales'])]
yq = train_data['Order Item Quantity']
xq_train, xq_test, yq_train, yq_test = train_test_split(
    xq, yq, test_size=0.3, random_state=RANDOM_STATE
)

# MinMax scaling (suited for regression)
scaler_xgb = MinMaxScaler()
xs_train = scaler_xgb.fit_transform(xs_train)
xs_test = scaler_xgb.transform(xs_test)
xq_train = scaler_xgb.fit_transform(xq_train)
xq_test = scaler_xgb.transform(xq_test)


def regressionmodel(model_s, model_q,
                    xs_train, xs_test, ys_train, ys_test,
                    xq_train, xq_test, yq_train, yq_test):
    """Fit and evaluate regression models for Sales and Order Quantity."""
    model_s = model_s.fit(xs_train, ys_train)
    model_q = model_q.fit(xq_train, yq_train)
    ys_pred = model_s.predict(xs_test)
    yq_pred = model_q.predict(xq_test)
    print('Model parameters used:', model_s)
    print("MAE of sales         :", metrics.mean_absolute_error(ys_test, ys_pred))
    print("RMSE of sales        :", np.sqrt(metrics.mean_squared_error(ys_test, ys_pred)))
    print("MAE of order quantity:", metrics.mean_absolute_error(yq_test, yq_pred))
    print("RMSE of order quantity:", np.sqrt(metrics.mean_squared_error(yq_test, yq_pred)))

    return {
        "mae_sales": metrics.mean_absolute_error(ys_test, ys_pred),
        "rmse_sales": np.sqrt(metrics.mean_squared_error(ys_test, ys_pred)),
        "mae_qty": metrics.mean_absolute_error(yq_test, yq_pred),
        "rmse_qty": np.sqrt(metrics.mean_squared_error(yq_test, yq_pred)),
    }


# --- XGBoost Regression ---
print("\n--- XGBoost Regression ---")
model_s = xgb.XGBRegressor()
model_q = xgb.XGBRegressor()
xgb_results = regressionmodel(
    model_s, model_q,
    xs_train, xs_test, ys_train, ys_test,
    xq_train, xq_test, yq_train, yq_test
)

# Save XGBoost metrics
with open("xgb_metrics_summary.txt", "w") as f:
    f.write("XGBoost Regression - Performance Summary\n")
    f.write("=" * 60 + "\n")
    f.write(f"Rows used: {len(train_data)}\n")
    f.write(f"Train/test split: 70/30\n\n")
    f.write("SALES PREDICTION\n")
    f.write(f"  MAE  : {xgb_results['mae_sales']:.4f}\n")
    f.write(f"  RMSE : {xgb_results['rmse_sales']:.4f}\n\n")
    f.write("ORDER QUANTITY PREDICTION\n")
    f.write(f"  MAE  : {xgb_results['mae_qty']:.4f}\n")
    f.write(f"  RMSE : {xgb_results['rmse_qty']:.4f}\n")

print("Saved: xgb_metrics_summary.txt")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("MERGED MODEL PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 60)
print(f"""
Summary of results:
  SVM (RBF) — Late Delivery Classification:
    Accuracy: {svm_acc:.4f} | Precision: {svm_prec:.4f} | Recall: {svm_rec:.4f} | F1: {svm_f1:.4f}
    Rows used: {len(y_svm)} | Training time: {svm_train_time:.2f}s

  XGBoost — Sales & Quantity Regression:
    Sales  -> MAE: {xgb_results['mae_sales']:.4f} | RMSE: {xgb_results['rmse_sales']:.4f}
    Qty    -> MAE: {xgb_results['mae_qty']:.4f} | RMSE: {xgb_results['rmse_qty']:.4f}
    Rows used: {len(train_data)}

Output files:
  svm_metrics_summary.txt     — SVM classification metrics
  svm_confusion_matrix.png    — SVM confusion matrix heatmap
  xgb_metrics_summary.txt     — XGBoost regression metrics
""")
