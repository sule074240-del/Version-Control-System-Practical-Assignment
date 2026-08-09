# VERSION CONTROL SYSTEM PRACTICAL ASSIGNMENT

## Introduction:
This Practical Assignment emphasizes the application of version control concepts in the development and evaluation of machine learning models. The assignment is designed to enhance students' practical understanding of collaborative software development, effective use of Git and GitHub workflows, and systematic model evaluation techniques.

Through this project, students will demonstrate their ability to clone, run, modify, and manage machine learning code using a version control system. The assignment also introduces learners to the key differences between centralized/local and distributed version control systems, enabling them to appreciate modern collaborative development practices.

Additionally, students will implement and compare multiple machine learning models using a common dataset, evaluate their performance using appropriate metrics, and present their findings through clear documentation. This practical exercise builds essential skills in teamwork, version control, experimentation, and technical reporting, preparing students for real-world software development and data science projects.

This project combines three complementary machine learning models trained on the DataCo Smart Supply Chain dataset, each contributed by a different team member:

- **SVM Classification (RBF Kernel)** — by Suleiman Farah: Predicts late delivery of orders and detects suspected fraud. Uses a 20,000-row subsample (RBF SVM complexity is $O(n^2)$) with `StandardScaler` normalization. Evaluated via accuracy, precision, recall, F1-score, and a confusion matrix.

- **Decision Tree Classification** — by Amina: Predicts late delivery risk. Achieved 97.6% accuracy, 97.8% precision, 97.7% recall, and 97.8% F1-score.

- **XGBoost Regression** — by Steve Lutali: Predicts sales revenue and order quantity. Uses the full 180,519-row dataset with `MinMaxScaler` and one-hot encoded categorical features. Evaluated via Mean Absolute Error (MAE) and Root Mean Square Error (RMSE). Achieved MAE of 2.95 and RMSE of 5.58 for sales, and MAE of 0.063 and RMSE of 0.118 for quantity.

Each model uses its own dedicated script/notebook (`svm_from_repo_notebook.py`, `Decision_Tree_model.py`, `XG_boost_model.py`) and its own metrics summary file, since different model families require different preprocessing strategies.

## Data Collection
The dataset used in this project is maintained transparently with the Creative Commons 4.0 license by Fabian Constante, Fernando Silva, and António Pereira through the Mendeley data repository. The dataset consists of roughly 180k transactions from supply chains used by the company DataCo Global for 3 years. The dataset can be downloaded from:
https://data.mendeley.com/datasets/8gx2fvg2k6/5