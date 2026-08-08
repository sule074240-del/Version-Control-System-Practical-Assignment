import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# Load dataset
dataset = pd.read_csv("DataCoSupplyChainDataset.csv", encoding="unicode_escape")


# Prepare data
X = dataset.drop("Late_delivery_risk", axis=1)
y = dataset["Late_delivery_risk"]

X = X.select_dtypes(include=["number"])


# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Decision Tree classification model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)


# Make predictions
pred = model.predict(X_test)


# Evaluate the model
print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall:", recall_score(y_test, pred))
print("F1 Score:", f1_score(y_test, pred))