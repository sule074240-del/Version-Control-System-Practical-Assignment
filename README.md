# VERSION CONTROL SYSTEM PRACTICAL ASSIGNMENT

## Introduction:
This  Practical Assignment emphasizes the application of version control concepts in the development and evaluation of machine learning models. The assignment is designed to enhance students’ practical understanding of collaborative software development, effective use of Git and GitHub workflows, and systematic model evaluation techniques.

Through this project, students will demonstrate their ability to clone, run, modify, and manage machine learning code using a version control system. The assignment also introduces learners to the key differences between centralized/local and distributed version control systems, enabling them to appreciate modern collaborative development practices.

Additionally, students will implement and compare multiple machine learning models using a common dataset, evaluate their performance using appropriate metrics, and present their findings through clear documentation. This practical exercise builds essential skills in teamwork, version control, experimentation, and technical reporting, preparing students for real-world software development and data science projects.

This project combines two complementary machine learning models trained on the DataCo Smart Supply Chain dataset:

- **SVM Classification (RBF Kernel)**: Predicts late delivery of orders. Uses a 20,000-row subsample (RBF SVM complexity is $O(n^2)$) with `StandardScaler` normalization. Evaluated via accuracy, precision, recall, F1-score, and a confusion matrix.

- **XGBoost Regression**: Predicts sales revenue and order quantity. Uses the full 180,519-row dataset with `MinMaxScaler` and one-hot encoded categorical features. Evaluated via Mean Absolute Error (MAE) and Root Mean Square Error (RMSE). Achieved MAE of 2.95 and RMSE of 5.58 for sales, and MAE of 0.063 and RMSE of 0.118 for quantity.

The two models share a common preprocessing pipeline (one-hot encoding, leaky feature removal) but use separate scalers — illustrating that different model families require different preprocessing strategies.

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Version-Control-System-Practical-Assignment
```

### 2. Dataset Setup

The dataset is included as a ZIP archive in the repository. Extract it to the project root so the CSV files sit alongside the notebook:

After extraction, your project root should contain:
```
DataCoSupplyChainDataset.csv
DescriptionDataCoSupplyChain.csv
tokenized_access_logs.csv
```

The notebook expects `DataCoSupplyChainDataset.csv` in the root directory.

### 3. Set Up a Python Virtual Environment (VS Code)

Using Terminal:**
```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

With the virtual environment activated, install the required packages:

```bash
pip install pandas numpy matplotlib seaborn xgboost lightgbm tensorflow statsmodels scikit-learn ipython
```

or alternatively
```bash
pip install requirements.txt
```

### 5. Select the Kernel in VS Code

1. Open the merged notebook (`XG_SVM_model.ipynb`) or run the standalone Python script (`XG_SVM_model.py`)
2. Click the kernel picker in the top-right corner of the notebook
3. Select the `.venv` Python interpreter you created

### 6. Run the Notebook

Run all cells (`Run All` from the notebook toolbar) to reproduce the analysis and results.

---

## Data Collection
The dataset used in this project is maintained transparently with the Creative Commons 4.0 license by Fabian Constante, Fernando Silva,and António Pereira through the Mendeley data repository. The dataset consists of roughly 180k transactions from supply chains used by the company DataCo Global for 3 years. The dataset can be downloaded from:
https://data.mendeley.com/datasets/8gx2fvg2k6/5
