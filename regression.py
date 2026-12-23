
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Generate a synthetic delivery dataset
np.random.seed(42)

distance = np.arange(1, 31, dtype=float)

noise = np.random.normal(0, 1.5, len(distance))

delivery_time = (
    18 + 2.2 * distance + 0.12 * distance**2 + noise
)

data = pd.DataFrame({
    "Distance_KM": distance,
    "Delivery_Time_Minutes": delivery_time
})

data.to_csv("regression_data.csv", index=False)

print("DATASET CREATED")
print(data.head())

# 2. Separate input and target
X = data[["Distance_KM"]].to_numpy()
y = data["Delivery_Time_Minutes"].to_numpy()

# 3. Split into training, validation and test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

print("\nDATA SPLIT")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# 4. Define three regression models
models = {
    "Dummy Regression": DummyRegressor(strategy="mean"),

    "Linear Regression": LinearRegression(),

    "Polynomial Regression": Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("model", LinearRegression())
    ])
}

# 5. Train and evaluate using validation data
results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    r2 = r2_score(y_val, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

comparison = pd.DataFrame(results)

print("\nVALIDATION RESULTS")
print(comparison.to_string(index=False))

comparison.to_csv("regression_model_comparison.csv", index=False)

# 6. Select the model with lowest validation MAE
best_name = comparison.loc[comparison["MAE"].idxmin(), "Model"]

print("\nSelected Model:", best_name)

# 7. Retrain selected model using training + validation data
X_dev = np.concatenate((X_train, X_val))
y_dev = np.concatenate((y_train, y_val))

best_model = clone(models[best_name])
best_model.fit(X_dev, y_dev)

# 8. Evaluate on held-out test data
test_predictions = best_model.predict(X_test)

test_mae = mean_absolute_error(y_test, test_predictions)
test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
test_r2 = r2_score(y_test, test_predictions)

print("\nFINAL TEST RESULTS")
print("Selected Model:", best_name)
print("MAE:", test_mae)
print("RMSE:", test_rmse)
print("R2 Score:", test_r2)

# 9. Save actual and predicted values
prediction_results = pd.DataFrame({
    "Actual_Delivery_Time": y_test,
    "Predicted_Delivery_Time": test_predictions
})

prediction_results.to_csv("regression_predictions.csv", index=False)

print("\nPREDICTIONS")
print(prediction_results.to_string(index=False))

# 10. Plot the selected model
plot_x = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
plot_y = best_model.predict(plot_x)

plt.figure(figsize=(8, 5))
plt.scatter(X, y, label="Actual Data")
plt.plot(plot_x, plot_y, label=best_name)
plt.xlabel("Delivery Distance (KM)")
plt.ylabel("Delivery Time (Minutes)")
plt.title("Delivery Time Regression")
plt.legend()
plt.grid(True)
plt.savefig("regression_plot.png")
plt.show()

print("\nRegression analysis completed successfully!")
