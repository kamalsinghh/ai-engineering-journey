
"""Train and evaluate a linear regression model using parameter grid search."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LinearModel:
    """Learned parameters of a single-feature linear model."""

    weight: float
    bias: float

    def predict(self, X: ArrayLike) -> FloatArray:
        """Generate predictions using the learned parameters."""
        features = validate_vector(X, "X")
        return self.weight * features + self.bias


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Result of a model training operation."""

    model: LinearModel
    training_loss: float
    candidates_evaluated: int


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Regression evaluation metrics."""

    mae: float
    mse: float
    mean_residual: float

    @property
    def rmse(self) -> float:
        """Root mean squared error."""
        return float(np.sqrt(self.mse))


def validate_vector(
    values: ArrayLike,
    name: str,
) -> FloatArray:
    """Convert and validate a non-empty numeric vector."""
    array = np.asarray(values, dtype=np.float64)

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")

    if array.size == 0:
        raise ValueError(f"{name} must be non-empty")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")

    return array


def validate_pair(
    first: ArrayLike,
    second: ArrayLike,
    first_name: str,
    second_name: str,
) -> tuple[FloatArray, FloatArray]:
    """Validate two vectors with matching shapes."""
    first_array = validate_vector(first, first_name)
    second_array = validate_vector(second, second_name)

    if first_array.shape != second_array.shape:
        raise ValueError(
            f"{first_name} and {second_name} must have "
            f"the same shape, got {first_array.shape} "
            f"and {second_array.shape}"
        )

    return first_array, second_array


def mean_absolute_error(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> float:
    """Calculate mean absolute prediction error."""
    actual, predicted = validate_pair(
        y_true, y_pred, "y_true", "y_pred"
    )

    return float(np.mean(np.abs(actual - predicted)))


def train_linear_model(
    X: ArrayLike,
    y: ArrayLike,
    candidate_weights: ArrayLike,
    candidate_biases: ArrayLike,
) -> TrainingResult:
    """Find model parameters that minimise training MAE.

    Uses exhaustive parameter grid search.

    When multiple candidates have the same minimum loss,
    the first encountered candidate is retained.

    Raises:
        ValueError: If inputs are invalid or no finite
            candidate loss can be calculated.
    """
    features, targets = validate_pair(X, y, "X", "y")

    weights = validate_vector(
        candidate_weights, "candidate_weights"
    )

    biases = validate_vector(
        candidate_biases, "candidate_biases"
    )

    best_model: LinearModel | None = None
    best_loss = float("inf")

    for weight in weights:
        weighted_features = weight * features

        for bias in biases:
            predictions = weighted_features + bias

            loss = float(
                np.mean(np.abs(targets - predictions))
            )

            if loss < best_loss:
                best_loss = loss
                best_model = LinearModel(
                    weight=float(weight),
                    bias=float(bias),
                )

    if best_model is None:
        raise ValueError(
            "No finite training loss could be calculated"
        )

    return TrainingResult(
        model=best_model,
        training_loss=best_loss,
        candidates_evaluated=int(weights.size * biases.size),
    )


def evaluate_model(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> EvaluationResult:
    """Calculate regression metrics from predictions."""
    actual, predicted = validate_pair(
        y_true, y_pred, "y_true", "y_pred"
    )

    residuals = actual - predicted

    return EvaluationResult(
        mae=float(np.mean(np.abs(residuals))),
        mse=float(np.mean(np.square(residuals))),
        mean_residual=float(np.mean(residuals)),
    )


def verify_results(
    training: TrainingResult,
    evaluation: EvaluationResult,
    predictions: FloatArray,
    residuals: FloatArray,
) -> None:
    """Verify expected results for the synthetic dataset."""
    np.testing.assert_allclose(
        training.model.weight, 15_000
    )

    np.testing.assert_allclose(
        training.model.bias, 50_000
    )

    np.testing.assert_allclose(
        training.training_loss, 0
    )

    assert training.candidates_evaluated == 651

    np.testing.assert_allclose(
        predictions,
        [125_000, 140_000, 155_000],
    )

    np.testing.assert_allclose(
        residuals,
        [-5_000, -25_000, -25_000],
    )

    np.testing.assert_allclose(
        evaluation.mae, 55_000 / 3
    )

    np.testing.assert_allclose(
        evaluation.mse, 425_000_000
    )

    np.testing.assert_allclose(
        evaluation.mean_residual, -55_000 / 3
    )


def main() -> None:
    """Run the training and generalisation experiment."""
    X_train = np.array([1, 2, 3, 4], dtype=np.float64)

    y_train = np.array(
        [65_000, 80_000, 95_000, 110_000],
        dtype=np.float64,
    )

    X_test = np.array([5, 6, 7], dtype=np.float64)

    y_test = np.array(
        [120_000, 115_000, 130_000],
        dtype=np.float64,
    )

    candidate_weights = np.arange(0, 30_001, 1_000)
    candidate_biases = np.arange(0, 100_001, 5_000)

    training = train_linear_model(
        X_train,
        y_train,
        candidate_weights,
        candidate_biases,
    )

    model = training.model

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_evaluation = evaluate_model(
        y_train, train_predictions
    )

    test_evaluation = evaluate_model(
        y_test, test_predictions
    )

    residuals = y_test - test_predictions

    print("TRAINING RESULTS")
    print("-" * 40)
    print(f"Learned weight: {model.weight:,.2f}")
    print(f"Learned bias: {model.bias:,.2f}")
    print(f"Candidates: {training.candidates_evaluated}")
    print(f"Training MAE: {train_evaluation.mae:,.2f}")

    print("\nTEST RESULTS")
    print("-" * 40)
    print(f"Predictions: {test_predictions}")
    print(f"Residuals: {residuals}")
    print(f"Test MAE: {test_evaluation.mae:,.2f}")
    print(f"Test MSE: {test_evaluation.mse:,.2f}")
    print(f"Test RMSE: {test_evaluation.rmse:,.2f}")
    print(
        f"Mean residual: "
        f"{test_evaluation.mean_residual:,.2f}"
    )

    verify_results(
        training,
        test_evaluation,
        test_predictions,
        residuals,
    )

    print("\nAll verification checks passed.")


if __name__ == "__main__":
    main()
