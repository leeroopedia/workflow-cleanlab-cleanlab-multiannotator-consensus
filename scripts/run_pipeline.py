#!/usr/bin/env python3
"""
Run the full Multiannotator Consensus pipeline.

Executes all five steps of the workflow:
  1. Prepare multi-annotator labels and model predictions
  2. Compute consensus labels and quality scores (CROWDLAB)
  3. Assess annotator reliability
  4. Prioritize data for re-labeling (ActiveLab)
  5. Apply consensus labels and save results

Usage:
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --labels data/labels.csv --pred-probs data/pred_probs.npy
    python scripts/run_pipeline.py --synthetic  # Use generated demo data
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.consensus import ConsensusEstimator
from src.annotators import AnnotatorAnalyzer
from src.active_learning import ActiveLearningScorer
from src.utils.config import load_config
from src.utils.data_preparation import prepare_multiannotator_data, generate_synthetic_data
from src.utils.io import save_results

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
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Path to CSV file with multi-annotator labels",
    )
    parser.add_argument(
        "--features",
        type=str,
        default=None,
        help="Path to .npy file with feature matrix",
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
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save results (overrides config)",
    )
    parser.add_argument(
        "--consensus-method",
        type=str,
        choices=["best_quality", "majority_vote"],
        default=None,
        help="Consensus method (overrides config)",
    )
    parser.add_argument(
        "--quality-method",
        type=str,
        choices=["crowdlab", "agreement"],
        default=None,
        help="Quality scoring method (overrides config)",
    )
    parser.add_argument(
        "--no-active-learning",
        action="store_true",
        help="Skip active learning scoring step",
    )
    args = parser.parse_args()

    # Load config
    config_path = args.config or "config/default.yaml"
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        logger.warning("Config file not found at %s, using defaults", config_path)
        config = {}

    # Resolve settings (CLI args override config)
    data_cfg = config.get("data", {})
    consensus_cfg = config.get("consensus", {})
    al_cfg = config.get("active_learning", {})
    output_cfg = config.get("output", {})

    output_dir = args.output_dir or output_cfg.get("output_dir", "results")
    consensus_method = args.consensus_method or consensus_cfg.get("consensus_method", "best_quality")
    quality_method = args.quality_method or consensus_cfg.get("quality_method", "crowdlab")
    run_active_learning = not args.no_active_learning and al_cfg.get("enabled", True)

    # =========================================================================
    # Step 1: Prepare Multi-Annotator Labels and Model Predictions
    # =========================================================================
    logger.info("=" * 60)
    logger.info("Step 1: Preparing multi-annotator labels and model predictions")
    logger.info("=" * 60)

    if args.synthetic or (args.labels is None and args.pred_probs is None):
        if args.labels is None and args.pred_probs is None and not args.synthetic:
            logger.info("No data paths provided, generating synthetic demo data")
        features, labels_multiannotator, pred_probs = generate_synthetic_data(
            num_examples=data_cfg.get("num_examples", 300),
            num_annotators=data_cfg.get("num_annotators", 5),
            num_classes=data_cfg.get("num_classes", 3),
            missing_label_fraction=data_cfg.get("missing_label_fraction", 0.3),
            annotator_noise_rate=data_cfg.get("annotator_noise_rate", 0.2),
            seed=data_cfg.get("seed", 42),
        )
    else:
        if args.labels is None:
            parser.error("--labels is required when not using --synthetic")
        labels_multiannotator, features, pred_probs = prepare_multiannotator_data(
            labels_path=args.labels,
            features_path=args.features,
            pred_probs_path=args.pred_probs,
        )
        if pred_probs is None:
            parser.error(
                "--pred-probs is required. Provide out-of-sample predicted probabilities."
            )

    logger.info(
        "Data ready: %d examples, %d annotators",
        labels_multiannotator.shape[0],
        labels_multiannotator.shape[1],
    )

    # =========================================================================
    # Step 2: Compute Consensus and Quality Scores
    # =========================================================================
    logger.info("=" * 60)
    logger.info("Step 2: Computing consensus labels and quality scores")
    logger.info("=" * 60)

    estimator = ConsensusEstimator(
        consensus_method=consensus_method,
        quality_method=quality_method,
        calibrate_probs=consensus_cfg.get("calibrate_probs", False),
        return_detailed_quality=consensus_cfg.get("return_detailed_quality", True),
        return_annotator_stats=consensus_cfg.get("return_annotator_stats", True),
        return_weights=consensus_cfg.get("return_weights", True),
    )
    results = estimator.estimate(labels_multiannotator, pred_probs)

    label_quality = results["label_quality"]
    logger.info("Consensus labels computed for %d examples", len(label_quality))
    logger.info(
        "Mean consensus quality: %.3f",
        label_quality["consensus_quality_score"].mean(),
    )
    logger.info(
        "Mean annotator agreement: %.3f",
        label_quality["annotator_agreement"].mean(),
    )

    # =========================================================================
    # Step 3: Assess Annotator Reliability
    # =========================================================================
    logger.info("=" * 60)
    logger.info("Step 3: Assessing annotator reliability")
    logger.info("=" * 60)

    analyzer = AnnotatorAnalyzer(quality_threshold=0.5)
    annotator_stats = analyzer.analyze(results)
    print("\n" + analyzer.summary() + "\n")

    unreliable = analyzer.get_unreliable_annotators()
    if len(unreliable) > 0:
        logger.warning(
            "Found %d unreliable annotators: %s",
            len(unreliable),
            list(unreliable.index),
        )

    # =========================================================================
    # Step 4: Prioritize Data for Re-Labeling (Active Learning)
    # =========================================================================
    al_scores = None
    al_recommendations = None

    if run_active_learning:
        logger.info("=" * 60)
        logger.info("Step 4: Computing active learning scores for re-labeling")
        logger.info("=" * 60)

        scorer = ActiveLearningScorer()
        al_scores, _ = scorer.score(
            labels_multiannotator=labels_multiannotator,
            pred_probs=pred_probs,
        )

        num_to_relabel = al_cfg.get("num_to_relabel", 10)
        al_recommendations = scorer.get_top_recommendations(n=num_to_relabel)
        logger.info(
            "Top %d examples recommended for re-labeling: %s",
            num_to_relabel,
            al_recommendations.tolist(),
        )
    else:
        logger.info("Skipping active learning scoring (disabled)")

    # =========================================================================
    # Step 5: Apply Consensus Labels and Save Results
    # =========================================================================
    logger.info("=" * 60)
    logger.info("Step 5: Saving results to %s", output_dir)
    logger.info("=" * 60)

    save_results(
        results=results,
        output_dir=output_dir,
        active_learning_scores=al_scores,
        active_learning_recommendations=al_recommendations,
    )

    consensus_labels = estimator.get_consensus_labels()
    logger.info(
        "Pipeline complete. %d consensus labels ready for downstream training.",
        len(consensus_labels),
    )
    logger.info("Results saved to: %s/", output_dir)


if __name__ == "__main__":
    main()
