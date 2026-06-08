import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# directory
project_dir = Path(__file__).parent

# preprocessing
df = pd.read_csv(project_dir / "student_performance_prediction.csv")

target_variable_name = 'exam_score'

y = df[target_variable_name]
X = df.drop(columns=[target_variable_name, 'placement_status'])

# feature scaling
X = (X - X.mean()) / X.std()

# established initial parameters
weights = np.ones(X.shape[1])
bias = 1

# printed to visualize the shapes for matrix multiplication
print(X.shape)
print(weights.shape)

# initialize the loss history
loss_history = []

# perform linear regression
def linear_regression(X, y, weights, bias, epochs=3000, lr=0.001):
  for i in range(epochs):
    # calculate predictions and errors
    y_pred = X @ weights + bias
    error = y_pred - y

    # calculate mean squared error and append to loss history
    mse = np.mean((y_pred - y)**2)
    loss_history.append(mse)

    # calculate gradients
    dw = (2/len(X)) * (X.T @ error)
    db = (2/len(X)) * np.sum(error)

    # update weights and bias
    weights -= lr * dw
    bias -= lr * db

    if i % 200 == 0:
        print(f"Epoch {i}, MSE: {mse}")

linear_regression(X, y, weights, bias)

plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Training Loss")
plt.savefig(project_dir / "loss_curve.png")