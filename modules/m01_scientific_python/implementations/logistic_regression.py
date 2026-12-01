import numpy as np


def compute_loss_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    m = X.shape[0]
    cost = 0.0
    for i in range(m):
        z = np.dot(X[i], w) + b
        y_pred = 1 / (1 + np.exp(-z))  # Sigmoid function
        cost += -y[i] * np.log(y_pred) - (1 - y[i]) * np.log(1 - y_pred)
    return cost / m


def compute_gradient_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
    m, n = X.shape
    dw = np.zeros(n)
    db = 0.0

    for i in range(m):
        z = np.dot(X[i], w) + b
        y_pred = 1 / (1 + np.exp(-z))  # Sigmoid function
        error = y_pred - y[i]
        dw += error * X[i]
        db += error
    dw /= m
    db /= m
    return dw, db
