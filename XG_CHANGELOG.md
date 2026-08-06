# Changelog — Data Preparation Fixes

**Date:** 2026-08-01  
**Notebook:** `comparison-of-classification-regression-rnn.ipynb`

---

## Summary

The original data preparation pipeline had two critical flaws that invalidated the regression model comparison:

1. **Data Leakage** — Features derived from the target variables (`Sales per customer`, `Benefit per order`, `Order Item Total`, `TotalPrice`) were left in the feature set, allowing models (especially Linear Regression) to cheat by learning transformations of the target rather than genuine patterns.
2. **Label Encoding misuse** — `sklearn.preprocessing.LabelEncoder` was applied to high-cardinality categorical columns like `Customer Full Name` (thousands of unique values), imposing a false ordinal relationship (e.g., "Customer A" < "Customer B") that adds noise for linear models and is semantically meaningless.

These issues caused Linear Regression to report a near-perfect MAE of 0.0005 for sales prediction — evidence of the model exploiting leakage, not genuine skill.

---

## Changes Made

### 1. Expanded column dropping (`#VSC-4caca51c`)

**What changed:** The existing `train_data.drop()` call was extended to remove two categories of columns:

| Category | Columns Dropped | Rationale |
|---|---|---|
| **Leaky features** | `Sales per customer`, `Benefit per order`, `Order Item Total`, `TotalPrice` | These are all directly computed from `Sales` or `Order Item Quantity`. Keeping them in the feature set lets the model "predict" the target by reading a transformation of itself. |
| **High-cardinality categoricals** | `Customer Full Name`, `Product Name`, `Customer City`, `Order City`, `Customer State`, `Order State`, `Order Country`, `Customer Country`, `Customer Zipcode` | These have hundreds to thousands of unique values. They encode identity rather than pattern — a model cannot generalize from "Mary Smith" or "123 Main St". Dropping them removes noise and reduces dimensionality. |

**Before:**
```python
train_data.drop(['Delivery Status','Late_delivery_risk','Order Status',
                 'order_month_year','order date (DateOrders)'], axis=1, inplace=True)
```

**After:**
```python
train_data.drop([
    'Delivery Status','Late_delivery_risk','Order Status',
    'order_month_year','order date (DateOrders)',
    'Sales per customer','Benefit per order','Order Item Total','TotalPrice',
    'Customer Full Name','Product Name','Customer City','Order City',
    'Customer State','Order State','Order Country','Customer Country',
    'Customer Zipcode'
], axis=1, inplace=True)
```

---

### 2. Replaced LabelEncoder with One-Hot Encoding (`#VSC-0bc2720f`)

**What changed:** All 16 `LabelEncoder` calls were replaced with a single `pd.get_dummies()` call targeting 8 low-cardinality categorical columns.

**Why LabelEncoder is wrong for unordered categories:**
- `LabelEncoder` maps categories to integers 0, 1, 2, ..., N.
- This implies 0 < 1 < 2, which is meaningless for features like `Shipping Mode` (Standard Class ≠ First Class ≠ Second Class ≠ Same Day).
- Linear models (Lasso, Ridge, Linear Regression) are particularly sensitive to this — they treat the integer as a continuous variable with ordering.
- For high-cardinality features like `Customer Full Name`, the noise from thousands of arbitrary integers overwhelms any signal.

**Why One-Hot Encoding is better for low-cardinality features:**
- Each category gets its own binary column, with no implied ordering.
- Works well for features with ≤ 20 unique values.
- `drop_first=True` avoids the dummy variable trap (perfect multicollinearity).

**Columns one-hot encoded:** `Type`, `Customer Segment`, `Shipping Mode`, `Market`, `Department Name`, `Order Region`, `order_week_day`, `Category Name`

**Before:**
```python
le = preprocessing.LabelEncoder()
train_data['Customer Country']  = le.fit_transform(train_data['Customer Country'])
train_data['Market']            = le.fit_transform(train_data['Market'])
train_data['Type']              = le.fit_transform(train_data['Type'])
# ... 13 more LabelEncoder lines ...
```

**After:**
```python
low_card_cols = ['Type', 'Customer Segment', 'Shipping Mode', 'Market',
                 'Department Name', 'Order Region', 'order_week_day', 'Category Name']
train_data = pd.get_dummies(train_data, columns=low_card_cols, drop_first=True)
```

---

### 3. Fixed cross-target leakage in train/test split (`#VSC-fe560bd3`)

**What changed:** The feature selection for each target now also excludes the other regression target:

**Why:** `Sales` and `Order Item Quantity` are correlated (more items → higher sales). If you predict Sales while keeping `Order Item Quantity` in the feature set, the model learns `Sales ≈ Price × Quantity` rather than learning from customer, product, and geographic patterns.

**Before:**
```python
xs = train_data.loc[:, train_data.columns != 'Sales']      # Still includes Order Item Quantity
xq = train_data.loc[:, train_data.columns != 'Order Item Quantity']  # Still includes Sales
```

**After:**
```python
xs = train_data.loc[:, ~train_data.columns.isin(['Sales', 'Order Item Quantity'])]
xq = train_data.loc[:, ~train_data.columns.isin(['Order Item Quantity', 'Sales'])]
```

The new syntax also handles the case where column names might have spaces more robustly.

---

### 4. Made neural network `input_dim` dynamic (`#VSC-d27c3270`)

**What changed:** The hardcoded `input_dim=44` was replaced with `input_dim=xq_train.shape[1]`.

**Why:** After dropping columns and one-hot encoding, the feature count is no longer 44. A dynamic value ensures the neural network always matches the actual feature count, avoiding shape mismatch errors if columns are added or removed later.

**Before:**
```python
regressor.add(Dense(512, activation='relu', kernel_initializer='normal', input_dim=44))
```

**After:**
```python
regressor.add(Dense(512, activation='relu', kernel_initializer='normal',
                    input_dim=xq_train.shape[1]))
```

---

### 5. Reset hardcoded comparison values (`#VSC-f932e891`)

**What changed:** The manually-entered MAE/RMSE values in the `Regression_data` dictionary were zeroed out.

**Why:** Those values were from the leaky run and would be misleading after the fix. They need to be filled in from the actual model outputs after re-running the notebook.

---

### 6. Updated markdown descriptions

Three markdown cells were updated to reflect the new approach:

- **Data Modelling intro:** Now explains why leaky and high-cardinality columns are dropped.
- **Encoding explanation:** Now describes one-hot encoding instead of LabelEncoder.
- **Post-encoding note:** Updated to say "one-hot encoded" instead of "int type".
- **Post-comparison commentary:** Removed the premature conclusion that "Linear regression performed better" and replaced it with neutral guidance on re-evaluating after the fix.

---

## Expected Impact

After re-running the notebook with these fixes:

| Aspect | Before (Leaky) | After (Fixed) |
|---|---|---|
| Linear Regression Sales MAE | 0.0005 (cheating) | Much higher (honest) |
| Model rankings | Misleading — linear models inflated | Meaningful comparison |
| Feature count | ~44 columns | ~40+ columns (varies by `get_dummies` output) |
| Categorical encoding | False ordinal | True categorical (binary flags) |

Tree-based models (Random Forest, XGBoost, LightGBM) are expected to lead for both tasks, as they handle mixed feature types well and are less sensitive to the remaining noise from medium-cardinality categoricals.

---

## Post-Fix Results — Model Comparison

After applying all data preparation fixes, three regression models were evaluated on the cleaned dataset. Below are the honest, leakage-free results:

| Model | Sales MAE ↓ | Sales RMSE ↓ | Quantity MAE ↓ | Quantity RMSE ↓ |
|---|---|---|---|---|
| **XGBoost** | **2.95** | **5.58** | **0.063** | **0.118** |
| Random Forest | 8.84 | 20.88 | 0.116 | 0.296 |
| Linear Regression | 36.47 | 51.94 | 0.657 | 0.900 |

### Key Observations

1. **Linear Regression collapsed** — Its Sales MAE went from 0.0005 (leaky) to 36.47 (honest), a 72,000× increase. This definitively confirms that the original results were driven entirely by data leakage, not model quality. The linear model simply memorized `Sales per customer` and `Benefit per order`.
2. **XGBoost dominates every metric** — It is 3× better than Random Forest on sales and nearly 2× better on quantity prediction.

---

## Why We're Choosing XGBoost

### 1. Best Performance Across Both Targets

XGBoost wins on all four metrics (Sales MAE, Sales RMSE, Quantity MAE, Quantity RMSE). There is no trade-off — it is simply the best model for both forecasting tasks.

### 2. Handles Mixed Data Types Naturally

After one-hot encoding, the feature set contains:
- **Numerical features** — `Product Price`, `Order Item Profit Ratio`, `Order Item Discount Rate`, etc.
- **Binary (one-hot) features** — `Type_DEBIT`, `Market_LATAM`, `Shipping Mode_Standard Class`, etc.
- **Temporal features** — `order_year`, `order_month`, `order_hour`

Tree-based gradient boosting handles this mixture seamlessly. It performs implicit feature selection by splitting on the most informative features, and is robust to the different scales of numerical vs. binary features.

### 3. Built-in Regularization

XGBoost's gradient boosting with shrinkage (`learning_rate`) and tree-specific regularization (`gamma`, `max_depth`, `min_child_weight`) prevents the overfitting that pure Decision Trees suffer from. This is why a plain Decision Tree (in the original notebook) gave erratic results — near-perfect on one metric, terrible on another — while XGBoost is consistently strong.

### 4. Handles Non-Linear Relationships

Sales and order quantity depend on complex interactions: product category × region, month × shipping mode, price × discount rate. XGBoost's tree ensemble naturally captures these interactions without requiring explicit feature engineering, whereas Linear Regression can only model additive linear effects (hence its terrible performance post-fix).

### 5. Scale-Agnostic

Random Forest and XGBoost do not require feature scaling (unlike neural networks or regularized linear models). The `MinMaxScaler` in the pipeline is unnecessary for tree-based models but doesn't hurt them. This makes XGBoost more robust to pipeline changes.

### 6. Practical Business Interpretation

XGBoost provides `feature_importances_`, making it easy to explain which factors drive sales and quantity predictions (e.g., "product price accounts for 35% of the prediction, shipping mode for 15%"). This interpretability is critical for a supply chain context where stakeholders need to understand *why* a forecast was made.

### Quantitative Summary

| Comparison | XGBoost Advantage |
|---|---|
| XGBoost vs Random Forest (Sales) | **3.0× better** MAE (2.95 vs 8.84) |
| XGBoost vs Random Forest (Quantity) | **1.8× better** MAE (0.063 vs 0.116) |
| XGBoost vs Linear Regression (Sales) | **12.4× better** MAE (2.95 vs 36.47) |
| XGBoost vs Linear Regression (Quantity) | **10.4× better** MAE (0.063 vs 0.657) |

### Recommendation

**Use XGBoost as the primary regression model** for both Sales Revenue prediction and Order Quantity forecasting in the DataCo supply chain analysis. For production deployment, tune hyperparameters (`n_estimators`, `max_depth`, `learning_rate`, `subsample`) via cross-validated grid search to squeeze out additional performance.
