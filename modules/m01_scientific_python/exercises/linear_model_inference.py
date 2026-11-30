import numpy as np


def predict_house_price(
    features: np.ndarray,
    weights: np.ndarray,
    bias: float,
) -> float:
    return float(np.dot(features, weights) + bias)


weights = np.array([3000, 20000, -2000])
bias = 100000
features = np.array([130, 3, 8])

prediction = predict_house_price(features, weights, bias)

print(prediction)

assert np.isclose(prediction, 534000)
