"""
Annotator reliability analysis.

Extracts and summarizes per-annotator statistics from the CROWDLAB results,
including quality scores, agreement with consensus, and worst-performing classes.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class AnnotatorAnalyzer:
    """Analyzes annotator reliability from multiannotator consensus results.

    Provides methods to rank annotators by quality, identify unreliable annotators,
    and summarize annotator performance.

    Args:
        quality_threshold: Annotators with quality scores below this are flagged
            as unreliable. Defaults to 0.5.

    Example:
        >>> analyzer = AnnotatorAnalyzer(quality_threshold=0.5)
        >>> summary = analyzer.analyze(consensus_results)
        >>> unreliable = analyzer.get_unreliable_annotators()
    """

    def __init__(self, quality_threshold: float = 0.5) -> None:
        self.quality_threshold = quality_threshold
        self._annotator_stats: Optional[pd.DataFrame] = None

    def analyze(self, consensus_results: Dict[str, Any]) -> pd.DataFrame:
        """Extract and analyze annotator statistics from consensus results.

        Args:
            consensus_results: Dictionary returned by ConsensusEstimator.estimate(),
                must contain the "annotator_stats" key.

        Returns:
            DataFrame with per-annotator statistics sorted by quality (ascending).

        Raises:
            KeyError: If "annotator_stats" is not present in the results.
        """
        if "annotator_stats" not in consensus_results:
            raise KeyError(
                "Results do not contain 'annotator_stats'. "
                "Re-run ConsensusEstimator with return_annotator_stats=True."
            )

        self._annotator_stats = consensus_results["annotator_stats"].copy()
        n_annotators = len(self._annotator_stats)
        n_unreliable = int(
            (self._annotator_stats["annotator_quality"] < self.quality_threshold).sum()
        )
        logger.info(
            "Analyzed %d annotators: %d flagged as unreliable (quality < %.2f)",
            n_annotators,
            n_unreliable,
            self.quality_threshold,
        )

        return self._annotator_stats

    def get_unreliable_annotators(self) -> pd.DataFrame:
        """Return annotators whose quality score is below the threshold.

        Returns:
            Subset of annotator stats for unreliable annotators.

        Raises:
            RuntimeError: If analyze() has not been called yet.
        """
        if self._annotator_stats is None:
            raise RuntimeError("Call analyze() before querying unreliable annotators.")
        mask = self._annotator_stats["annotator_quality"] < self.quality_threshold
        return self._annotator_stats[mask]

    def get_annotator_ranking(self) -> List[Any]:
        """Return annotator IDs ranked by quality (best first).

        Returns:
            List of annotator IDs sorted by descending quality score.

        Raises:
            RuntimeError: If analyze() has not been called yet.
        """
        if self._annotator_stats is None:
            raise RuntimeError("Call analyze() before ranking annotators.")
        sorted_stats = self._annotator_stats.sort_values(
            "annotator_quality", ascending=False
        )
        return list(sorted_stats.index)

    def summary(self) -> str:
        """Return a human-readable summary of annotator reliability.

        Returns:
            Multi-line string summarizing annotator quality statistics.

        Raises:
            RuntimeError: If analyze() has not been called yet.
        """
        if self._annotator_stats is None:
            raise RuntimeError("Call analyze() before generating summary.")

        stats = self._annotator_stats
        lines = [
            "Annotator Reliability Summary",
            "=" * 40,
            f"Total annotators: {len(stats)}",
            f"Mean quality score: {stats['annotator_quality'].mean():.3f}",
            f"Min quality score: {stats['annotator_quality'].min():.3f}",
            f"Max quality score: {stats['annotator_quality'].max():.3f}",
            f"Unreliable (quality < {self.quality_threshold}): "
            f"{int((stats['annotator_quality'] < self.quality_threshold).sum())}",
            "",
            "Per-annotator breakdown:",
        ]

        for idx, row in stats.iterrows():
            flag = " [UNRELIABLE]" if row["annotator_quality"] < self.quality_threshold else ""
            lines.append(
                f"  Annotator {idx}: quality={row['annotator_quality']:.3f}, "
                f"agreement={row['agreement_with_consensus']:.3f}, "
                f"labeled={int(row['num_examples_labeled'])}{flag}"
            )

        return "\n".join(lines)
