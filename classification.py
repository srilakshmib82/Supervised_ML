
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Load the built-in Wine dataset
wine = load_wine()

X = wine.data
y = wine.target
class_names = wine.target_names

print("WINE DATASET")
print("----------------------------")
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Classes:", class_names)
print("Class distribution:")
print(pd.Series(y).value_counts().sort_index())

# 2. Split into development and held-out test sets
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDATA SPLIT")
print("----------------------------")
print("Development samples:", len(X_dev))
print("Test samples:", len(X_test))

# 3. Define classification models
# Scaling is performed inside each pipeline to avoid data leakage.
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf"))
    ])
}

# 4. Compare models using stratified validation folds
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

print("\nVALIDATION RESULTS")
print("----------------------------")

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_dev,
        y_dev,
        cv=cv,
        scoring="accuracy"
    )

    results.append({
        "Model": name,
        "Mean_CV_Accuracy": scores.mean(),
        "Std_CV_Accuracy": scores.std()
    })

    print(
        name,
        "Scores:", np.round(scores, 4),
        "Mean:", round(scores.mean(), 4)
    )

# 5. Save validation comparison
comparison = pd.DataFrame(results)
comparison = comparison.sort_values(
    by="Mean_CV_Accuracy",
    ascending=False
)

comparison.to_csv("classification_cv_comparison.csv", index=False)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

# 6. Select the model with the highest mean validation accuracy
best_name = comparison.iloc[0]["Model"]

print("\nSelected Model:", best_name)

# 7. Train the selected model on all development data
best_model = clone(models[best_name])
best_model.fit(X_dev, y_dev)

# 8. Evaluate on the held-out test data
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)
f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

print("\nFINAL TEST RESULTS")
print("----------------------------")
print("Selected Model:", best_name)
print("Accuracy:", round(accuracy, 4))
print("Macro Precision:", round(precision, 4))
print("Macro Recall:", round(recall, 4))
print("Macro F1 Score:", round(f1, 4))

# 9. Save actual and predicted class labels
prediction_results = pd.DataFrame({
    "Actual_Class": y_test,
    "Actual_Name": [class_names[i] for i in y_test],
    "Predicted_Class": y_pred,
    "Predicted_Name": [class_names[i] for i in y_pred]
})

prediction_results.to_csv(
    "classification_predictions.csv",
    index=False
)

print("\nPREDICTIONS")
print(prediction_results.to_string(index=False))

# 10. Save detailed classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()
report_df.to_csv("classification_report.csv")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# 11. Save confusion matrix
cm = confusion_matrix(y_test, y_pred)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

cm_df.to_csv("classification_confusion_matrix.csv")

# 12. Plot confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")
plt.title("Wine Classification - Confusion Matrix")
plt.tight_layout()
plt.savefig("classification_confusion_matrix.png")
plt.show()

print("\nClassification analysis completed successfully!")
