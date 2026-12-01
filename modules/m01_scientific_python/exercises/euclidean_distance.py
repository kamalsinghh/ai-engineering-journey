
"""Calculate similarity between job advertisement feature vectors."""

import numpy as np


def euclidean_distances(
    X: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Calculate the Euclidean distance from each row to a reference."""

    # Validate dataset dimensionality.
    if X.ndim != 2:
        raise ValueError("Dataset must be a 2D array.")

    # Validate reference dimensionality.
    if reference.ndim != 1:
        raise ValueError("Reference must be a 1D array.")

    # Validate feature compatibility.
    if X.shape[1] != reference.shape[0]:
        raise ValueError("Incompatible feature dimensions.")

    if X.shape[0] == 0:
        raise ValueError("Dataset must contain observations.")

    if X.shape[1] == 0:
        raise ValueError("Dataset must contain features.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Dataset contains non-finite values.")

    if not np.all(np.isfinite(reference)):
        raise ValueError("Reference contains non-finite values.")

    # Calculate vectorised Euclidean distances.
    distances = np.sqrt(np.sum((X - reference) ** 2, axis=1))

    return distances


def main() -> None:
    job_features = np.array([
        [8, 2, 1],
        [7, 3, 2],
        [2, 8, 2],
        [1, 2, 9],
        [3, 7, 3],
    ], dtype=np.float64)

    job_ids = np.array([
        "J01", "J02", "J03", "J04", "J05"
    ])

    reference = np.array(
        [9, 2, 2],
        dtype=np.float64,
    )

    # Calculate distances.
    distances = euclidean_distances(job_features, reference)

    # Print the distance for each job.
    for job_id, distance in zip(job_ids, distances):
        print(f"  {job_id}: {distance:.4f}")

    # Identify the nearest job using np.argmin().
    nearest_index = np.argmin(distances)
    nearest_job = job_ids[nearest_index]
    nearest_distance = distances[nearest_index]

    # Print the nearest job and its distance.
    print(f"\nNearest job: {nearest_job} (distance = {nearest_distance:.4f})")

    # Verify results with assertions.
    assert distances.shape == (len(job_ids),)
    assert np.all(distances >= 0)
    assert nearest_job == "J01"
    assert np.isclose(nearest_distance, np.sqrt(2))
    assert np.isclose(distances[1], np.sqrt(5))
    assert np.isclose(distances[2], np.sqrt(85))
    assert np.isclose(distances[3], np.sqrt(113))
    assert np.isclose(distances[4], np.sqrt(62))
    print("All assertions passed.")


if __name__ == "__main__":
    main()
