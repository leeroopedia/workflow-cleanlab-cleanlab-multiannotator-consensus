"""
I/O utilities for saving pipeline results.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def save_results(
    results: Dict[str, Any],
    output_dir: str,
    active_learning_scores: Optional[np.ndarray] = None,
    active_learning_recommendations: Optional[np.ndarray] = None,
) -> None:
    """Save pipeline results to CSV files in the output directory.

    Args:
        results: Dictionary from ConsensusEstimator.estimate() containing
            label_quality, annotator_stats, etc.
        output_dir: Directory path to write output files.
        active_learning_scores: Optional array of active learning scores for labeled data.
        active_learning_recommendations: Optional array of recommended indices for re-labeling.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save consensus labels and quality
    label_quality = results["label_quality"]
    label_quality.to_csv(out / "consensus_labels.csv", index=True)
    logger.info("Saved consensus labels to %s", out / "consensus_labels.csv")

    # Save detailed label quality if available
    if "detailed_label_quality" in results:
        results["detailed_label_quality"].to_csv(
            out / "detailed_label_quality.csv", index=True
        )
        logger.info("Saved detailed label quality to %s", out / "detailed_label_quality.csv")

    # Save annotator stats if available
    if "annotator_stats" in results:
        results["annotator_stats"].to_csv(out / "annotator_stats.csv", index=True)
        logger.info("Saved annotator stats to %s", out / "annotator_stats.csv")

    # Save active learning scores if provided
    if active_learning_scores is not None and len(active_learning_scores) > 0:
        al_df = pd.DataFrame({"active_learning_score": active_learning_scores})
        al_df.to_csv(out / "active_learning_scores.csv", index=True)
        logger.info("Saved active learning scores to %s", out / "active_learning_scores.csv")

    # Save recommendations if provided
    if active_learning_recommendations is not None and len(active_learning_recommendations) > 0:
        rec_df = pd.DataFrame({"example_index": active_learning_recommendations})
        rec_df.to_csv(out / "relabel_recommendations.csv", index=False)
        logger.info(
            "Saved %d re-labeling recommendations to %s",
            len(active_learning_recommendations),
            out / "relabel_recommendations.csv",
        )
