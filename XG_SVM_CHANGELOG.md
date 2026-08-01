# XG_SVM_CHANGELOG.md

## Merge: `svm_late_delivery.py` + `XG_boost_model.py` → `XG_SVM_model.py`

**Date:** 2026-08-01
**Purpose:** Combine a classification model (SVM — teammate's modified version) with a regression model (XGBoost — my modified version) into a single pipeline, simulating a real-world git merge.

---

## 1. CONFLICTS IDENTIFIED

### Conflict 1: Categorical Encoding Strategy

| Source | Approach |
|---|---|
| `svm_late_delivery.py` | `LabelEncoder` on every object column |
| `XG_boost_model.py` | `pd.get_dummies` (one-hot) on 8 selected low-cardinality columns |

**Diagnosis:** `LabelEncoder` assigns arbitrary integers (0, 1, 2…) to categories, which implies a false ordinal relationship (e.g., "DEBIT" > "CASH" > "TRANSFER"). `get_dummies` creates binary indicator columns with no such assumption. The two approaches produce incompatible feature matrices — different column counts and different value semantics.

### Conflict 2: Feature Scaling

| Source | Scaler |
|---|---|
| `svm_late_delivery.py` | `StandardScaler` (zero mean, unit variance) |
| `XG_boost_model.py` | `MinMaxScaler` ([0, 1] range) |

**Diagnosis:** SVMs with RBF kernels are distance-based and require `StandardScaler`. Tree-based models like XGBoost are scale-invariant, but `MinMaxScaler` was used for consistency with the original notebook. These cannot share a single scaler — each model needs its own.

### Conflict 3: Feature Set / Column Selection

| Source | Columns dropped |
|---|---|
| `svm_late_delivery.py` | ~17 columns including IDs, emails, names, zipcodes, dates |
| `XG_boost_model.py` | ~25+ columns — additionally drops leaky features (`Sales per customer`, `Benefit per order`, `Order Item Total`, `TotalPrice`) and high-cardinality categoricals (`Customer City`, `Order City`, `Customer State`, `Order State`, `Order Country`, `Customer Country`, `Customer Zipcode`) |

**Diagnosis:** The XGBoost file intentionally drops leaky features (columns derived from the regression target) to prevent data leakage. The SVM file does not. Using the SVM's looser column set would leak target information into the regression model. The XGBoost set is stricter and correct.

### Conflict 4: Target Variable for Late Delivery

| Source | Target column used |
|---|---|
| `svm_late_delivery.py` | `Late_delivery_risk` (pre-existing column in the dataset) |
| `XG_boost_model.py` | `late_delivery` (derived from `Delivery Status == 'Late delivery'`) |

**Diagnosis:** These are not identical. `Late_delivery_risk` is a flag set by the company at order time (predicted risk). The derived `late_delivery` column reflects what *actually* happened. The merged file uses the derived column (actual outcome), since that's what the XGBoost preprocessing creates and what the original notebook used for model evaluation.

### Conflict 5: Dataset Size

| Source | Rows used |
|---|---|
| `svm_late_delivery.py` | 20,000 (subsampled) |
| `XG_boost_model.py` | 180,519 (full dataset) |

**Diagnosis:** RBF-kernel SVM has O(n²) training complexity — 180k rows would be impractically slow (hours). XGBoost handles the full dataset easily. The solution: subsample only within the SVM section, while XGBoost continues to use all rows.

---

## 2. DECISIONS & RESOLUTIONS

### Decision 1: Use XGBoost Preprocessing as Shared Foundation

**Chosen:** XGBoost's one-hot encoding pipeline.
**Rationale:** One-hot encoding is the more rigorous approach (no false ordinal relationships). It also correctly drops leaky features, preventing inflated regression metrics. The SVM section was adapted to work with this preprocessed feature matrix.

**Impact on SVM:** The SVM now receives a different feature representation than in the original `svm_late_delivery.py`. This means SVM metrics may differ from what the teammate originally reported. The number of features increases from ~30 to ~80+ due to one-hot expansion.

### Decision 2: Independent Scalers Per Model

**Chosen:** Each model gets its own scaler.
- SVM: `StandardScaler` (required for RBF kernel)
- XGBoost: `MinMaxScaler` (consistent with original notebook)

**Rationale:** These are fundamentally different model types with different requirements. Sharing a scaler would degrade one or both models. The scalers are applied to copies of the feature matrix, so there's no interference.

### Decision 3: Subsample Only for SVM

**Chosen:** 20,000 rows for SVM, full 180,519 for XGBoost.
**Rationale:** Preserves both models' practical performance. The subsample uses `np.random.RandomState(42)` for reproducibility, matching the `random_state=42` convention used throughout both files.

### Decision 4: Single Data Source, Two Output Files

**Chosen:** Both models run from one script, each writes its own output file.
- `svm_metrics_summary.txt` + `svm_confusion_matrix.png` (from SVM section)
- `xgb_metrics_summary.txt` (from XGBoost section, newly added)

**Rationale:** Keeps outputs organized and traceable. The XGBoost section didn't originally save metrics to a file, so that was added for parity with the SVM section.

### Decision 5: Import Block Merged & Deduplicated

**Chosen:** All imports from both files combined, with `matplotlib.pyplot`, `seaborn`, `time`, and `os` added (needed for SVM visualization and file checks).

### Decision 6: Shared Sections Kept Intact

The following sections from `XG_boost_model.py` are preserved verbatim as they are analysis, not modeling:
- Data Loading
- Data Cleaning
- Exploratory Data Analysis
- Customer Segmentation (RFM Analysis)

These are analysis steps that both teammates would have had in common and don't affect model output.

---

## 3. SUMMARY OF CHANGES

| Change | Category | Files Affected |
|---|---|---|
| One-hot encoding replaces LabelEncoder for SVM features | Merge resolution | Both |
| SVM uses derived `late_delivery` column instead of `Late_delivery_risk` | Merge resolution | `svm_late_delivery` |
| SVM subsampling moved into SVM section only | Merge resolution | `svm_late_delivery` |
| `prepare_features()` / `load_data()` helper functions removed; inline logic used | Refactor | `svm_late_delivery` |
| XGBoost metrics now saved to `xgb_metrics_summary.txt` | Enhancement | `XG_boost_model` |
| `regressionmodel()` now returns results dict for final summary | Enhancement | `XG_boost_model` |
| `StandardScaler` scoped to SVM section only (was global in original) | Refactor | `svm_late_delivery` |
| Final summary block prints all metrics from both models | Enhancement | New |
| Imports merged: added `matplotlib`, `seaborn`, `time`, `os` to XGBoost set | Merge resolution | Both |

---

## 4. NOTES FOR THE REPORT

- The SVM metrics in the merged file **will differ** from the standalone `svm_late_delivery.py` because the feature representation changed (one-hot vs LabelEncoder). This is expected and demonstrates why preprocessing decisions matter in collaborative ML projects.
- Running the merged file takes longer than either original — it loads 180k rows, does full EDA, RFM segmentation, then trains both models. Expect ~2-5 minutes total depending on hardware.
- The RBF SVM on 20k rows with 80+ one-hot features will be the slowest single step (~30-90 seconds).
