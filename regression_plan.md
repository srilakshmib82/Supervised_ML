# Regression Model Comparison Plan

## Objective

Predict delivery time based on delivery distance.

## Input

A small synthetic dataset containing:

- Distance in kilometres
- Delivery time in minutes

## Models

1. Dummy Regressor
2. Linear Regression
3. Polynomial Regression (degree 2)

## Execution Steps

1. Generate the synthetic dataset.
2. Divide the data into training, validation and testing sets.
3. Train all three models using training data.
4. Compare their performance using validation data.
5. Select the model with the lowest validation MAE.
6. Evaluate the selected model on the held-out test data.

## Expected Output

- Validation comparison of three models.
- Selected model name.
- Actual and predicted delivery times.
- MAE, RMSE and R2 evaluation metrics.

## Dependencies

NumPy, Pandas, Matplotlib and Scikit-learn.
