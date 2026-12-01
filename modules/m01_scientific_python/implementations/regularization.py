import numpy as np


def compute_cost_linear_regularized(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, lambda_: float) -> float:
    m = X.shape[0]
    loss = 0.0

    for i in range(m):
        y_pred = np.dot(X[i], w) + b
        loss += (y[i] - y_pred) ** 2

    cost = loss / (2 * m)

    regularization_term = (lambda_ / (2 * m)) * np.sum(w ** 2)

    return cost + regularization_term


def compute_loss_logistic_regularized(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, lambda_: float) -> float:
    m = X.shape[0]
    loss = 0.0

    for i in range(m):
        z = np.dot(X[i], w) + b
        y_pred = 1 / (1 + np.exp(-z))  # Sigmoid function
        loss += -y[i] * np.log(y_pred) - (1 - y[i]) * np.log(1 - y_pred)

    cost = loss / m
    regularization_term = (lambda_ / (2 * m)) * np.sum(w ** 2)

    return cost + regularization_term


def compute_gradient_linear_regularized(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, lambda_: float) -> tuple[np.ndarray, float]:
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

    # Add regularization term to the gradient of weights
    dw += (lambda_ / m) * w

    return dw, db


def compute_gradient_logistic_regularized(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, lambda_: float) -> tuple[np.ndarray, float]:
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

    # Add regularization term to the gradient of weights
    dw += (lambda_ / m) * w

    return dw, db
