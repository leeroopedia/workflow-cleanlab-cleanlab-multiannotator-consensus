"""
Active learning scoring using cleanlab's ActiveLab algorithm.

Computes scores to prioritize which examples would benefit most from
additional annotations, enabling efficient use of labeling budgets.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from cleanlab.multiannotator import get_active_learning_scores

logger = logging.getLogger(__name__)


class ActiveLearningScorer:
    """Computes ActiveLab scores to prioritize examples for re-labeling.

    Lower scores indicate examples where additional labels would be
    most informative for improving the dataset and model.

    Example:
        >>> scorer = ActiveLearningScorer()
        >>> labeled_scores, unlabeled_scores = scorer.score(
        ...     labels_multiannotator, pred_probs
        ... )
        >>> top_indices = scorer.get_top_recommendations(n=10)
    """

    def __init__(self) -> None:
        self._scores_labeled: Optional[np.ndarray] = None
        self._scores_unlabeled: Optional[np.ndarray] = None

    def score(
        self,
        labels_multiannotator: Optional[np.ndarray] = None,
        pred_probs: Optional[np.ndarray] = None,
        pred_probs_unlabeled: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute active learning scores for labeled and/or unlabeled examples.

        Args:
            labels_multiannotator: (N, M) matrix of annotator labels for labeled data.
            pred_probs: (N, K) model predictions for labeled data.
            pred_probs_unlabeled: (U, K) model predictions for unlabeled data.

        Returns:
            Tuple of (labeled_scores, unlabeled_scores). Each is an ndarray where
            lower values indicate higher priority for re-labeling. Empty arrays
            are returned for data types not provided.
        """
        if pred_probs is not None:
            logger.info(
                "Computing active learning scores for %d labeled examples",
                len(pred_probs),
            )
        if pred_probs_unlabeled is not None:
            logger.info(
                "Computing active learning scores for %d unlabeled examples",
                len(pred_probs_unlabeled),
            )

        self._scores_labeled, self._scores_unlabeled = get_active_learning_scores(
            labels_multiannotator=labels_multiannotator,
            pred_probs=pred_probs,
            pred_probs_unlabeled=pred_probs_unlabeled,
        )

        if len(self._scores_labeled) > 0:
            logger.info(
                "Labeled scores range: [%.3f, %.3f]",
                self._scores_labeled.min(),
                self._scores_labeled.max(),
            )
        if len(self._scores_unlabeled) > 0:
            logger.info(
                "Unlabeled scores range: [%.3f, %.3f]",
                self._scores_unlabeled.min(),
                self._scores_unlabeled.max(),
            )

        return self._scores_labeled, self._scores_unlabeled

    def get_top_recommendations(
        self, n: int = 10, source: str = "labeled"
    ) -> np.ndarray:
        """Return indices of the top-N examples to prioritize for re-labeling.

        Args:
            n: Number of examples to recommend.
            source: Which pool to recommend from: "labeled" or "unlabeled".

        Returns:
            Array of indices sorted by priority (lowest score first).

        Raises:
            RuntimeError: If score() has not been called yet.
            ValueError: If the requested source has no scores.
        """
        if self._scores_labeled is None:
            raise RuntimeError("Call score() before getting recommendations.")

        if source == "labeled":
            scores = self._scores_labeled
        elif source == "unlabeled":
            scores = self._scores_unlabeled
        else:
            raise ValueError(f"source must be 'labeled' or 'unlabeled', got '{source}'")

        if len(scores) == 0:
            raise ValueError(f"No scores available for source='{source}'.")

        n = min(n, len(scores))
        return np.argsort(scores)[:n]
