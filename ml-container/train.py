import os
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

data_path = "data/iris.csv"
df = pd.read_csv(data_path)

df = df.drop(columns=["Id"])

df = df.rename(columns={"Species": "target"})

X = df.drop(columns=["target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average="weighted")
rec = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")
cm = confusion_matrix(y_test, y_pred).tolist() 
report = classification_report(y_test, y_pred)


print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-score:  {f1:.4f}")
print("\nConfusion Matrix:")
print(np.array(cm))
print("\nClassification Report:")
print(report)

os.makedirs("out", exist_ok=True) 

joblib.dump(model, "out/model.joblib")

metrics = {
    "accuracy": acc,
    "precision": prec,
    "recall": rec,
    "f1_score": f1,
    "confusion_matrix": cm
}
with open("out/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nМодель и метрики сохранены в папку out/")