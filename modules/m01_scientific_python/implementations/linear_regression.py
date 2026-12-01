import numpy as np


def compute_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    m = X.shape[0]
    cost = 0.0
    for i in range(m):
        y_pred = np.dot(X[i], w) + b
        cost += (y[i] - y_pred) ** 2
    return cost / (2 * m)


def compute_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
    m, n = X.shape
    dw = np.zeros(n)
    db = 0.0

    for i in range(m):
        y_pred = np.dot(X[i], w) + b
        error = y_pred - y[i]
        dw += error * X[i]
        db += error
    dw /= m
    db /= m
    return dw, db


def gradient_descent(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, alpha: float, num_iterations: int) -> tuple[np.ndarray, float]:
    for i in range(num_iterations):
        dw, db = compute_gradient(X, y, w, b)
        w -= alpha * dw
        b -= alpha * db
    return w, b
