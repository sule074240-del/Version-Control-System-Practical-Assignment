"""
XGBOOST FOR SALES PREDICTION AND FRAUD DETECTION IN SUPPLY CHAIN DATA.

This script is a Python-file version of the XG_boost_model.ipynb notebook.
All data processing, modeling, and metric computation is preserved.
Visual charts (matplotlib/seaborn plots) have been removed.
"""

# ============================================================
# Importing all required libraries
# ============================================================
import pandas as pd
import numpy as np
import xgboost as xgb
import datetime as dt
import calendar, warnings, itertools, shutil
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict
from sklearn import svm, metrics, tree, preprocessing, linear_model
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge, LinearRegression, LogisticRegression, ElasticNet, Lasso
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              GradientBoostingRegressor, BaggingClassifier, ExtraTreesClassifier)
from sklearn.metrics import (accuracy_score, mean_squared_error, recall_score,
                             confusion_matrix, f1_score, roc_curve, auc)
from sklearn.datasets import load_iris, make_regression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.kernel_ridge import KernelRidge

# Hiding the warnings
warnings.filterwarnings('ignore')

# ============================================================
# Data Loading
# ============================================================
print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

dataset = pd.read_csv("DataCoSupplyChainDataset.csv", header=0, encoding='unicode_escape')
print("First 5 rows of dataset:")
print(dataset.head(5))

# ============================================================
# Data Cleaning
# ============================================================
print("\n" + "=" * 60)
print("DATA CLEANING")
print("=" * 60)

print("\nDataset shape:", dataset.shape)
print("The total dataset consists of 180519 records and 53 columns")

print("\nMissing values per column:")
print(dataset.apply(lambda x: sum(x.isnull())))

# Adding first name and last name together to create new column
dataset['Customer Full Name'] = dataset['Customer Fname'].astype(str) + dataset['Customer Lname'].astype(str)

# Drop unimportant columns
data = dataset.drop([
    'Customer Email', 'Product Status', 'Customer Password', 'Customer Street',
    'Customer Fname', 'Customer Lname', 'Latitude', 'Longitude',
    'Product Description', 'Product Image', 'Order Zipcode',
    'shipping date (DateOrders)'
], axis=1)
print("\nShape after dropping columns:", data.shape)

# Fill NaN columns with zero
data['Customer Zipcode'] = data['Customer Zipcode'].fillna(0)
print("Filled missing Customer Zipcode values with 0.")

# ============================================================
# Data Analysis (print-based summaries instead of charts)
# ============================================================
print("\n" + "=" * 60)
print("DATA ANALYSIS")
print("=" * 60)

# Correlation summary
print("\n--- Correlation with Sales ---")
numeric_cols = data.select_dtypes(include=np.number)
corr_with_sales = numeric_cols.corr()['Sales'].sort_values(ascending=False)
print(corr_with_sales.head(10))

# Market & Region sales
market = data.groupby('Market')
region = data.groupby('Order Region')
print("\nTotal sales by Market:")
print(market['Sales per customer'].sum().sort_values(ascending=False))
print("\nTotal sales by Region:")
print(region['Sales per customer'].sum().sort_values(ascending=False))

# Category sales
cat = data.groupby('Category Name')
print("\nTotal sales by Category (top 10):")
print(cat['Sales per customer'].sum().sort_values(ascending=False).head(10))
print("\nAverage sales by Category (top 10):")
print(cat['Sales per customer'].mean().sort_values(ascending=False).head(10))
print("\nAverage price by Category (top 10):")
print(cat['Product Price'].mean().sort_values(ascending=False).head(10))

# Price vs Sales relationship (basic stats)
print("\n--- Product Price vs Sales ---")
print("Correlation between Product Price and Sales per customer:",
      data['Product Price'].corr(data['Sales per customer']))

# Time-based features
data['order_year'] = pd.DatetimeIndex(data['order date (DateOrders)']).year
data['order_month'] = pd.DatetimeIndex(data['order date (DateOrders)']).month
data['order_week_day'] = pd.DatetimeIndex(data['order date (DateOrders)']).day_name
data['order_hour'] = pd.DatetimeIndex(data['order date (DateOrders)']).hour
data['order_month_year'] = pd.to_datetime(data['order date (DateOrders)']).dt.to_period('M')

# Quarterly sales
quater = data.groupby('order_month_year')
quartersales = quater['Sales'].sum().resample('Q').mean()
print("\nAverage quarterly sales:")
print(quartersales)

# Sales trends by year, day, hour, month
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

# Payment methods by region
print("\nPayment method counts by region:")
print("TRANSFER:")
print(data[data['Type'] == 'TRANSFER']['Order Region'].value_counts())
print("\nCASH:")
print(data[data['Type'] == 'CASH']['Order Region'].value_counts())
print("\nPAYMENT:")
print(data[data['Type'] == 'PAYMENT']['Order Region'].value_counts())
print("\nDEBIT:")
print(data[data['Type'] == 'DEBIT']['Order Region'].value_counts())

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

# Top fraud customers
cus = data[(data['Order Status'] == 'SUSPECTED_FRAUD')]
print("\nTop 10 customers with most fraud:")
print(cus['Customer Full Name'].value_counts().nlargest(10))

# Mary Smith fraud amount
amount = data[(data['Customer Full Name'] == 'MarySmith') & (data['Order Status'] == 'SUSPECTED_FRAUD')]
print("\nMary Smith total fraud amount:", amount['Sales'].sum())

# Late delivery analysis
print("\n--- Late Delivery Analysis ---")
late_delivery = data[(data['Delivery Status'] == 'Late delivery')]
print("Top 10 products with most late deliveries:")
print(late_delivery['Category Name'].value_counts().nlargest(10))

# Late delivery risk comparison
xyz1 = data[(data['Late_delivery_risk'] == 1)]
xyz2 = data[(data['Delivery Status'] == 'Late delivery')]
print("\nLate delivery risk vs actual late delivery by region:")
for region_name in data['Order Region'].value_counts().keys():
    risk_count = xyz1[xyz1['Order Region'] == region_name].shape[0]
    late_count = xyz2[xyz2['Order Region'] == region_name].shape[0]
    if risk_count > 0 or late_count > 0:
        print(f"  {region_name}: Risk={risk_count}, Actual Late={late_count}")

# Shipping methods and late delivery
print("\nLate deliveries by shipping method:")
for mode in ['Standard Class', 'First Class', 'Second Class', 'Same Day']:
    count = data[(data['Delivery Status'] == 'Late delivery') & (data['Shipping Mode'] == mode)].shape[0]
    print(f"  {mode}: {count}")

# ============================================================
# Customer Segmentation (RFM Analysis)
# ============================================================
print("\n" + "=" * 60)
print("CUSTOMER SEGMENTATION (RFM ANALYSIS)")
print("=" * 60)

# Calculate total price
data['TotalPrice'] = data['Order Item Quantity'] * data['Order Item Total']

# Last order date
print("Last order date in dataset:", data['order date (DateOrders)'].max())

# Present date set to next day of the last order (2018-02-01)
present = dt.datetime(2018, 2, 1)
data['order date (DateOrders)'] = pd.to_datetime(data['order date (DateOrders)'])

# Group into RFM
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

# Quantiles
quantiles = Customer_seg.quantile(q=[0.25, 0.5, 0.75])
quantiles = quantiles.to_dict()
print("\nRFM Quantiles:")
print(Customer_seg.quantile(q=[0.25, 0.5, 0.75]))


# Scoring functions
def R_Score(a, b, c):
    """R_Score should be minimum so 1st quantile is set as 1."""
    if a <= c[b][0.25]:
        return 1
    elif a <= c[b][0.50]:
        return 2
    elif a <= c[b][0.75]:
        return 3
    else:
        return 4


def FM_Score(x, y, z):
    """The higher the F_Score, M_Score the better so 1st quantile is set as 4."""
    if x <= z[y][0.25]:
        return 4
    elif x <= z[y][0.50]:
        return 3
    elif x <= z[y][0.75]:
        return 2
    else:
        return 1


# Apply scores
Customer_seg['R_Score'] = Customer_seg['R_Value'].apply(R_Score, args=('R_Value', quantiles))
Customer_seg['F_Score'] = Customer_seg['F_Value'].apply(FM_Score, args=('F_Value', quantiles))
Customer_seg['M_Score'] = Customer_seg['M_Value'].apply(FM_Score, args=('M_Value', quantiles))
print("\nRFM with scores (first 5 rows):")
print(Customer_seg.head())

# Combined RFM score
Customer_seg['RFM_Score'] = (Customer_seg.R_Score.astype(str) +
                             Customer_seg.F_Score.astype(str) +
                             Customer_seg.M_Score.astype(str))
print("\nRFM with combined score (first 5 rows):")
print(Customer_seg.head())

# Unique RFM segments
count = Customer_seg['RFM_Score'].unique()
print("\nUnique RFM segments:", sorted(count))
print("Total unique segments:", len(count))

# Total RFM score
Customer_seg['RFM_Total_Score'] = Customer_seg[['R_Score', 'F_Score', 'M_Score']].sum(axis=1)
print("Unique RFM total scores:", sorted(Customer_seg['RFM_Total_Score'].unique()))


# Customer segmentation labeling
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

# Segmentation counts
print("\nCustomer segmentation distribution:")
print(Customer_seg['Customer_Segmentation'].value_counts())

# Churned customers (RFM_Score 411 = high monetary, high frequency, but no recency)
print("\nTop 10 churned best customers (RFM 411):")
churned = Customer_seg[(Customer_seg['RFM_Score'] == '411')].sort_values('M_Value', ascending=False).head(10)
print(churned)

# New best customers
print("\nTop 10 new best customers (RFM 144/143):")
new_best = Customer_seg[(Customer_seg['RFM_Score'] == '144') | (Customer_seg['RFM_Score'] == '143')].sort_values('M_Value', ascending=False).head(10)
print(new_best)

# ============================================================
# Data Modelling
# ============================================================
print("\n" + "=" * 60)
print("DATA MODELLING")
print("=" * 60)

# Create training data copy
train_data = data.copy()

# Create binary target columns
train_data['fraud'] = np.where(train_data['Order Status'] == 'SUSPECTED_FRAUD', 1, 0)
train_data['late_delivery'] = np.where(train_data['Delivery Status'] == 'Late delivery', 1, 0)

# Drop columns with repeated values, leaky features, and high-cardinality columns
train_data.drop([
    'Delivery Status', 'Late_delivery_risk', 'Order Status', 'order_month_year',
    'order date (DateOrders)',
    # Leaky features (derived from Sales)
    'Sales per customer', 'Benefit per order', 'Order Item Total', 'TotalPrice',
    # High-cardinality categoricals — too granular for meaningful encoding
    'Customer Full Name', 'Product Name', 'Customer City', 'Order City',
    'Customer State', 'Order State', 'Order Country', 'Customer Country',
    'Customer Zipcode'
], axis=1, inplace=True)

print("\nData types after cleanup:")
print(train_data.dtypes)

# One-hot encode low-cardinality categorical columns
low_card_cols = ['Type', 'Customer Segment', 'Shipping Mode', 'Market',
                 'Department Name', 'Order Region', 'order_week_day', 'Category Name']
train_data = pd.get_dummies(train_data, columns=low_card_cols, drop_first=True)

print("\nFirst 5 rows after encoding:")
print(train_data.head())
print('New feature count:', train_data.shape[1])

# ============================================================
# Regression Model
# ============================================================
print("\n" + "=" * 60)
print("REGRESSION MODEL — XGBoost")
print("=" * 60)

# Split for Sales prediction
xs = train_data.loc[:, ~train_data.columns.isin(['Sales', 'Order Item Quantity'])]
ys = train_data['Sales']
xs_train, xs_test, ys_train, ys_test = train_test_split(xs, ys, test_size=0.3, random_state=42)

# Split for Order Quantity prediction
xq = train_data.loc[:, ~train_data.columns.isin(['Order Item Quantity', 'Sales'])]
yq = train_data['Order Item Quantity']
xq_train, xq_test, yq_train, yq_test = train_test_split(xq, yq, test_size=0.3, random_state=42)

# MinMax scaling
scaler = MinMaxScaler()
xs_train = scaler.fit_transform(xs_train)
xs_test = scaler.transform(xs_test)
xq_train = scaler.fit_transform(xq_train)
xq_test = scaler.transform(xq_test)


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


# --- XGBoost Regression ---
print("\n--- XGBoost Regression ---")
model_s = xgb.XGBRegressor()
model_q = xgb.XGBRegressor()
regressionmodel(model_s, model_q,
                xs_train, xs_test, ys_train, ys_test,
                xq_train, xq_test, yq_train, yq_test)

print("\n" + "=" * 60)
print("SCRIPT COMPLETED SUCCESSFULLY")
print("=" * 60)
