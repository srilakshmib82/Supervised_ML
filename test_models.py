
import numpy as np
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

test_results = []

def record(test_id, input_value, expected, actual, status):
    test_results.append({
        "Test_ID": test_id,
        "Input": input_value,
        "Expected_Behavior": expected,
        "Actual_Behavior": actual,
        "Result": status
    })

# --------------------------------
# PART A: REGRESSION TESTING
# --------------------------------

np.random.seed(42)

distance = np.arange(1, 31, dtype=float)
noise = np.random.normal(0, 1.5, len(distance))
delivery_time = 18 + 2.2 * distance + 0.12 * distance**2 + noise

X = distance.reshape(-1, 1)
y = delivery_time

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

regression_models = {
    "Dummy": DummyRegressor(strategy="mean"),
    "Linear": LinearRegression(),
    "Polynomial": Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("model", LinearRegression())
    ])
}

best_name = None
best_score = float("inf")

for name, model in regression_models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    score = mean_absolute_error(y_val, predictions)

    if score < best_score:
        best_score = score
        best_name = name

X_dev = np.concatenate((X_train, X_val))
y_dev = np.concatenate((y_train, y_val))

best_regressor = clone(regression_models[best_name])
best_regressor.fit(X_dev, y_dev)

# Test 1: Normal test inputs
predictions = best_regressor.predict(X_test)

record(
    "REG-01",
    f"{len(X_test)} normal test samples",
    "One prediction per input",
    f"{len(predictions)} predictions generated",
    "PASS" if len(predictions) == len(X_test) else "FAIL"
)

# Test 2: Check numerical predictions
finite = np.all(np.isfinite(predictions))

record(
    "REG-02",
    "Normal test inputs",
    "All predictions should be finite",
    f"All predictions finite: {finite}",
    "PASS" if finite else "FAIL"
)

# Test 3: Zero distance boundary
zero_prediction = best_regressor.predict([[0]])[0]

record(
    "REG-03",
    "Distance = 0 KM",
    "Model should return one finite numerical prediction",
    f"Predicted delivery time: {zero_prediction:.2f}",
    "PASS" if np.isfinite(zero_prediction) else "FAIL"
)

# Test 4: Negative distance
negative_prediction = best_regressor.predict([[-1]])[0]

record(
    "REG-04",
    "Distance = -1 KM",
    "Record whether the model rejects or accepts an invalid distance",
    f"Model returned {negative_prediction:.2f} minutes; no domain validation",
    "LIMITATION" if np.isfinite(negative_prediction) else "PASS"
)

# Test 5: Duplicate inputs
duplicate_predictions = best_regressor.predict([[5], [5]])

same_result = np.isclose(
    duplicate_predictions[0],
    duplicate_predictions[1]
)

record(
    "REG-05",
    "Two identical 5 KM inputs",
    "Identical inputs should give identical predictions",
    f"Predictions: {duplicate_predictions.tolist()}",
    "PASS" if same_result else "FAIL"
)

# --------------------------------
# PART B: CLASSIFICATION TESTING
# --------------------------------

wine = load_wine()
X = wine.data
y = wine.target

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

classification_models = {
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

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

best_classification_name = None
best_accuracy = -1

for name, model in classification_models.items():
    scores = cross_val_score(
        model, X_dev, y_dev, cv=cv, scoring="accuracy"
    )

    if scores.mean() > best_accuracy:
        best_accuracy = scores.mean()
        best_classification_name = name

best_classifier = clone(
    classification_models[best_classification_name]
)
best_classifier.fit(X_dev, y_dev)

class_predictions = best_classifier.predict(X_test)

# Test 6: Normal classification inputs
record(
    "CLS-01",
    f"{len(X_test)} Wine test samples",
    "One class prediction per sample",
    f"{len(class_predictions)} predictions generated",
    "PASS" if len(class_predictions) == len(X_test) else "FAIL"
)

# Test 7: Predicted classes must belong to known classes
valid_classes = set(np.unique(class_predictions)).issubset(
    set(wine.target)
)

record(
    "CLS-02",
    "Wine classification test samples",
    "Predictions must belong to the three known classes",
    f"Predicted classes: {sorted(set(class_predictions))}",
    "PASS" if valid_classes else "FAIL"
)

# Test 8: Single input
single_prediction = best_classifier.predict(X_test[:1])

record(
    "CLS-03",
    "One Wine sample",
    "Model should return exactly one class",
    f"Prediction: {single_prediction.tolist()}",
    "PASS" if len(single_prediction) == 1 else "FAIL"
)

# Test 9: Empty input
try:
    best_classifier.predict(np.empty((0, X.shape[1])))
    empty_status = "Model accepted empty input"
    empty_result = "FAIL"
except ValueError as error:
    empty_status = f"Model rejected empty input: {str(error)[:100]}"
    empty_result = "PASS"

record(
    "CLS-04",
    "Empty input with zero samples",
    "Model should reject empty input",
    empty_status,
    empty_result
)

# Test 10: Synthetic zero-valued feature vector
zero_row = np.zeros((1, X.shape[1]))
zero_prediction = best_classifier.predict(zero_row)

record(
    "CLS-05",
    "One synthetic all-zero feature vector",
    "Model should return a known class or report an error",
    f"Predicted class: {zero_prediction[0]}",
    "PASS" if zero_prediction[0] in wine.target else "FAIL"
)

# --------------------------------
# SAVE TEST REPORT
# --------------------------------

report = pd.DataFrame(test_results)
report.to_csv("test_report.csv", index=False)

print("\nWEEK 3 TEST REPORT")
print("-------------------------------")
print(report.to_string(index=False))

print("\nTest report saved as test_report.csv")
print("\nPASS:", (report["Result"] == "PASS").sum())
print("LIMITATION:", (report["Result"] == "LIMITATION").sum())
print("FAIL:", (report["Result"] == "FAIL").sum())
