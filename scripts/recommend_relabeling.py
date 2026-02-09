#!/usr/bin/env python3
"""
Recommend examples for re-labeling using ActiveLab.

Standalone script that computes active learning scores and identifies
which examples would benefit most from additional annotations.

Usage:
    python scripts/recommend_relabeling.py --labels data/labels.csv --pred-probs data/pred_probs.npy --top 20
    python scripts/recommend_relabeling.py --synthetic --top 15
    python scripts/recommend_relabeling.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.active_learning import ActiveLearningScorer
from src.utils.data_preparation import prepare_multiannotator_data, generate_synthetic_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Path to CSV file with multi-annotator labels",
    )
    parser.add_argument(
        "--pred-probs",
        type=str,
        default=None,
        help="Path to .npy file with predicted probabilities for labeled data",
    )
    parser.add_argument(
        "--pred-probs-unlabeled",
        type=str,
        default=None,
        help="Path to .npy file with predicted probabilities for unlabeled data",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate and use synthetic demo data",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of examples to recommend for re-labeling (default: 10)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save recommendations as CSV",
    )
    args = parser.parse_args()

    # Prepare data
    if args.synthetic or (args.labels is None and args.pred_probs is None):
        if args.labels is None and not args.synthetic:
            logger.info("No data provided, using synthetic data")
        _, labels_multiannotator, pred_probs = generate_synthetic_data()
    else:
        if args.labels is None:
            parser.error("--labels is required when not using --synthetic")
        labels_multiannotator, _, pred_probs = prepare_multiannotator_data(
            labels_path=args.labels,
            pred_probs_path=args.pred_probs,
        )
        if pred_probs is None:
            parser.error("--pred-probs is required")

    pred_probs_unlabeled = None
    if args.pred_probs_unlabeled is not None:
        pred_probs_unlabeled = np.load(args.pred_probs_unlabeled)

    # Compute active learning scores
    scorer = ActiveLearningScorer()
    labeled_scores, unlabeled_scores = scorer.score(
        labels_multiannotator=labels_multiannotator,
        pred_probs=pred_probs,
        pred_probs_unlabeled=pred_probs_unlabeled,
    )

    # Get recommendations
    recommendations = scorer.get_top_recommendations(n=args.top, source="labeled")
    print(f"\nTop {len(recommendations)} examples to re-label (by index):")
    for rank, idx in enumerate(recommendations, 1):
        print(f"  {rank}. Example {idx} (score: {labeled_scores[idx]:.4f})")

    if len(unlabeled_scores) > 0:
        unlabeled_recs = scorer.get_top_recommendations(n=args.top, source="unlabeled")
        print(f"\nTop {len(unlabeled_recs)} unlabeled examples to label:")
        for rank, idx in enumerate(unlabeled_recs, 1):
            print(f"  {rank}. Unlabeled example {idx} (score: {unlabeled_scores[idx]:.4f})")

    # Save if requested
    if args.output is not None:
        import pandas as pd

        df = pd.DataFrame({
            "example_index": recommendations,
            "active_learning_score": labeled_scores[recommendations],
        })
        df.to_csv(args.output, index=False)
        logger.info("Saved recommendations to %s", args.output)


if __name__ == "__main__":
    main()
