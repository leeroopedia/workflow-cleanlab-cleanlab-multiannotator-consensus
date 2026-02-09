#!/usr/bin/env python3
"""
Analyze annotator reliability from multi-annotator label data.

Standalone script to assess annotator quality without running the full pipeline.
Useful for quickly identifying unreliable annotators in a crowdsourcing project.

Usage:
    python scripts/analyze_annotators.py --labels data/labels.csv --pred-probs data/pred_probs.npy
    python scripts/analyze_annotators.py --synthetic
    python scripts/analyze_annotators.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.consensus import ConsensusEstimator
from src.annotators import AnnotatorAnalyzer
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
        help="Path to .npy file with predicted probabilities",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate and use synthetic demo data",
    )
    parser.add_argument(
        "--quality-threshold",
        type=float,
        default=0.5,
        help="Threshold below which annotators are flagged as unreliable (default: 0.5)",
    )
    args = parser.parse_args()

    # Prepare data
    if args.synthetic or (args.labels is None):
        if args.labels is None and not args.synthetic:
            logger.info("No data provided, using synthetic data")
        _, labels_multiannotator, pred_probs = generate_synthetic_data()
    else:
        labels_multiannotator, _, pred_probs = prepare_multiannotator_data(
            labels_path=args.labels,
            pred_probs_path=args.pred_probs,
        )
        if pred_probs is None:
            parser.error("--pred-probs is required")

    # Run consensus estimation
    estimator = ConsensusEstimator(
        return_annotator_stats=True,
        return_detailed_quality=False,
        return_weights=False,
    )
    results = estimator.estimate(labels_multiannotator, pred_probs, verbose=False)

    # Analyze annotators
    analyzer = AnnotatorAnalyzer(quality_threshold=args.quality_threshold)
    analyzer.analyze(results)

    print("\n" + analyzer.summary())

    ranking = analyzer.get_annotator_ranking()
    print(f"\nAnnotator ranking (best to worst): {ranking}")

    unreliable = analyzer.get_unreliable_annotators()
    if len(unreliable) > 0:
        print(f"\nUnreliable annotators to review: {list(unreliable.index)}")
    else:
        print("\nAll annotators are above the quality threshold.")


if __name__ == "__main__":
    main()
