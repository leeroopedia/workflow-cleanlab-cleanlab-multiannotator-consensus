"""
Data preparation utilities for multi-annotator datasets.

Provides functions to load, validate, and format multi-annotator label matrices,
as well as generate synthetic data for testing and demonstration.
"""

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

logger = logging.getLogger(__name__)


def prepare_multiannotator_data(
    labels_path: str,
    features_path: Optional[str] = None,
    pred_probs_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[np.ndarray], Optional[np.ndarray]]:
    """Load multi-annotator labels and optional features/pred_probs from files.

    Args:
        labels_path: Path to CSV file with multi-annotator labels.
            Rows are examples, columns are annotators. Missing labels should be empty/NaN.
        features_path: Optional path to a .npy file containing feature matrix (N, D).
        pred_probs_path: Optional path to a .npy file containing pred_probs (N, K).

    Returns:
        Tuple of (labels_df, features, pred_probs). features and pred_probs
        may be None if the corresponding paths are not provided.
    """
    labels_df = pd.read_csv(labels_path)
    logger.info(
        "Loaded labels: %d examples, %d annotators", labels_df.shape[0], labels_df.shape[1]
    )

    features = None
    if features_path is not None:
        features = np.load(features_path)
        logger.info("Loaded features: shape %s", features.shape)

    pred_probs = None
    if pred_probs_path is not None:
        pred_probs = np.load(pred_probs_path)
        logger.info("Loaded pred_probs: shape %s", pred_probs.shape)

    return labels_df, features, pred_probs


def generate_synthetic_data(
    num_examples: int = 300,
    num_annotators: int = 5,
    num_classes: int = 3,
    missing_label_fraction: float = 0.3,
    annotator_noise_rate: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Generate synthetic multi-annotator data for demonstration and testing.

    Creates a classification dataset with features, true labels, noisy annotator
    labels, and out-of-sample predicted probabilities.

    Args:
        num_examples: Number of examples to generate.
        num_annotators: Number of simulated annotators.
        num_classes: Number of classes.
        missing_label_fraction: Fraction of labels that are missing per annotator.
        annotator_noise_rate: Base probability that an annotator assigns the wrong label.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (features, labels_multiannotator, pred_probs) where:
            - features: (N, D) feature matrix
            - labels_multiannotator: DataFrame of shape (N, M) with annotator labels
            - pred_probs: (N, K) array of out-of-sample predicted probabilities
    """
    rng = np.random.default_rng(seed)

    # Generate feature data from class-conditional Gaussians
    n_per_class = num_examples // num_classes
    features_list = []
    true_labels_list = []

    for k in range(num_classes):
        center = rng.standard_normal(10) * 2
        X_k = rng.standard_normal((n_per_class, 10)) + center
        features_list.append(X_k)
        true_labels_list.append(np.full(n_per_class, k))

    features = np.vstack(features_list)
    true_labels = np.concatenate(true_labels_list)

    # Shuffle
    perm = rng.permutation(len(true_labels))
    features = features[perm]
    true_labels = true_labels[perm]

    # Generate noisy annotator labels
    annotator_labels = np.full((len(true_labels), num_annotators), np.nan)
    for j in range(num_annotators):
        # Each annotator has a slightly different noise rate
        noise_rate = annotator_noise_rate * (0.5 + rng.random())
        for i in range(len(true_labels)):
            # Skip some examples (missing labels)
            if rng.random() < missing_label_fraction:
                continue
            # Assign label with possible noise
            if rng.random() < noise_rate:
                wrong_classes = [c for c in range(num_classes) if c != true_labels[i]]
                annotator_labels[i, j] = rng.choice(wrong_classes)
            else:
                annotator_labels[i, j] = true_labels[i]

    # Ensure every example has at least one label
    for i in range(len(true_labels)):
        if np.all(np.isnan(annotator_labels[i])):
            j = rng.integers(num_annotators)
            annotator_labels[i, j] = true_labels[i]

    labels_df = pd.DataFrame(
        annotator_labels,
        columns=[f"annotator_{j}" for j in range(num_annotators)],
    )

    # Get out-of-sample predicted probabilities via cross-validation
    clf = LogisticRegression(max_iter=500, random_state=seed)
    # Use majority vote as training labels for the classifier
    majority_labels = np.nanmedian(annotator_labels, axis=1).astype(int)
    majority_labels = np.clip(majority_labels, 0, num_classes - 1)

    pred_probs = cross_val_predict(
        clf, features, majority_labels, cv=5, method="predict_proba"
    )

    logger.info(
        "Generated synthetic data: %d examples, %d annotators, %d classes",
        num_examples,
        num_annotators,
        num_classes,
    )

    return features, labels_df, pred_probs
