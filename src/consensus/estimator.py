"""
Consensus label estimation using cleanlab's CROWDLAB algorithm.

This module wraps cleanlab's `get_label_quality_multiannotator` to estimate
a single high-quality consensus label for each example from multi-annotator data,
along with quality scores for each consensus label and each individual annotation.
"""

import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from cleanlab.multiannotator import get_label_quality_multiannotator

logger = logging.getLogger(__name__)


class ConsensusEstimator:
    """Estimates consensus labels and quality scores from multi-annotator data.

    Uses the CROWDLAB algorithm to combine annotations from multiple human
    annotators with a trained classifier's predictions, producing consensus
    labels that are more accurate than majority vote.

    Args:
        consensus_method: Method for deriving consensus labels.
            "best_quality" (default) uses CROWDLAB; "majority_vote" uses simple voting.
        quality_method: Method for computing quality scores.
            "crowdlab" (default) or "agreement".
        calibrate_probs: Whether to recalibrate model pred_probs via temperature scaling.
        return_detailed_quality: Whether to compute per-annotation quality scores.
        return_annotator_stats: Whether to compute per-annotator reliability statistics.
        return_weights: Whether to return model and annotator weights.

    Example:
        >>> estimator = ConsensusEstimator(consensus_method="best_quality")
        >>> results = estimator.estimate(labels_multiannotator, pred_probs)
        >>> consensus_labels = results["label_quality"]["consensus_label"]
    """

    def __init__(
        self,
        consensus_method: Union[str, List[str]] = "best_quality",
        quality_method: str = "crowdlab",
        calibrate_probs: bool = False,
        return_detailed_quality: bool = True,
        return_annotator_stats: bool = True,
        return_weights: bool = False,
    ) -> None:
        self.consensus_method = consensus_method
        self.quality_method = quality_method
        self.calibrate_probs = calibrate_probs
        self.return_detailed_quality = return_detailed_quality
        self.return_annotator_stats = return_annotator_stats
        self.return_weights = return_weights
        self._results: Optional[Dict[str, Any]] = None

    def estimate(
        self,
        labels_multiannotator: Union[pd.DataFrame, np.ndarray],
        pred_probs: np.ndarray,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Compute consensus labels and quality scores.

        Args:
            labels_multiannotator: (N, M) matrix of annotator labels. Entry (i, j) is
                annotator j's label for example i, or NaN if not labeled.
            pred_probs: (N, K) array of model-predicted class probabilities.
            verbose: Whether to print warnings and progress information.

        Returns:
            Dictionary with keys:
                - "label_quality": DataFrame with consensus_label, consensus_quality_score,
                  annotator_agreement, num_annotations per example.
                - "detailed_label_quality" (if enabled): DataFrame with per-annotation scores.
                - "annotator_stats" (if enabled): DataFrame with per-annotator reliability.
                - "model_weight" (if enabled): float indicating model trustworthiness.
                - "annotator_weight" (if enabled): array of per-annotator weights.
        """
        n_examples = labels_multiannotator.shape[0]
        n_annotators = labels_multiannotator.shape[1]
        n_classes = pred_probs.shape[1]
        logger.info(
            "Estimating consensus for %d examples, %d annotators, %d classes",
            n_examples,
            n_annotators,
            n_classes,
        )

        self._results = get_label_quality_multiannotator(
            labels_multiannotator=labels_multiannotator,
            pred_probs=pred_probs,
            consensus_method=self.consensus_method,
            quality_method=self.quality_method,
            calibrate_probs=self.calibrate_probs,
            return_detailed_quality=self.return_detailed_quality,
            return_annotator_stats=self.return_annotator_stats,
            return_weights=self.return_weights,
            verbose=verbose,
        )

        label_quality = self._results["label_quality"]
        n_issues = int((label_quality["consensus_quality_score"] < 0.5).sum())
        avg_agreement = float(label_quality["annotator_agreement"].mean())
        logger.info(
            "Consensus estimated: %d low-quality examples (score < 0.5), "
            "average annotator agreement: %.3f",
            n_issues,
            avg_agreement,
        )

        return self._results

    @property
    def results(self) -> Optional[Dict[str, Any]]:
        """Access the most recent estimation results."""
        return self._results

    def get_consensus_labels(self) -> np.ndarray:
        """Return the consensus label array from the most recent estimation.

        Returns:
            Array of shape (N,) with integer consensus labels.

        Raises:
            RuntimeError: If estimate() has not been called yet.
        """
        if self._results is None:
            raise RuntimeError("Call estimate() before accessing consensus labels.")
        return self._results["label_quality"]["consensus_label"].values

    def get_quality_scores(self) -> np.ndarray:
        """Return the consensus quality score array from the most recent estimation.

        Returns:
            Array of shape (N,) with quality scores between 0 and 1.

        Raises:
            RuntimeError: If estimate() has not been called yet.
        """
        if self._results is None:
            raise RuntimeError("Call estimate() before accessing quality scores.")
        return self._results["label_quality"]["consensus_quality_score"].values
