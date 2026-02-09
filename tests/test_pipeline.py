"""Tests for the multiannotator consensus pipeline."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.consensus import ConsensusEstimator
from src.annotators import AnnotatorAnalyzer
from src.active_learning import ActiveLearningScorer
from src.utils.data_preparation import generate_synthetic_data


@pytest.fixture
def synthetic_data():
    """Generate a small synthetic dataset for testing."""
    features, labels_df, pred_probs = generate_synthetic_data(
        num_examples=100,
        num_annotators=4,
        num_classes=3,
        missing_label_fraction=0.2,
        annotator_noise_rate=0.15,
        seed=123,
    )
    return features, labels_df, pred_probs


class TestConsensusEstimator:
    def test_estimate_returns_expected_keys(self, synthetic_data):
        _, labels_df, pred_probs = synthetic_data
        estimator = ConsensusEstimator(
            return_detailed_quality=True,
            return_annotator_stats=True,
            return_weights=True,
        )
        results = estimator.estimate(labels_df, pred_probs, verbose=False)

        assert "label_quality" in results
        assert "detailed_label_quality" in results
        assert "annotator_stats" in results
        assert "model_weight" in results
        assert "annotator_weight" in results

    def test_consensus_labels_shape(self, synthetic_data):
        _, labels_df, pred_probs = synthetic_data
        estimator = ConsensusEstimator()
        estimator.estimate(labels_df, pred_probs, verbose=False)

        consensus = estimator.get_consensus_labels()
        assert consensus.shape == (100,)
        assert np.all(np.isin(consensus, [0, 1, 2]))

    def test_quality_scores_range(self, synthetic_data):
        _, labels_df, pred_probs = synthetic_data
        estimator = ConsensusEstimator()
        estimator.estimate(labels_df, pred_probs, verbose=False)

        scores = estimator.get_quality_scores()
        assert scores.shape == (100,)
        assert np.all(scores >= 0)
        assert np.all(scores <= 1)

    def test_majority_vote_method(self, synthetic_data):
        _, labels_df, pred_probs = synthetic_data
        estimator = ConsensusEstimator(consensus_method="majority_vote")
        results = estimator.estimate(labels_df, pred_probs, verbose=False)

        assert "label_quality" in results

    def test_estimate_not_called_raises(self):
        estimator = ConsensusEstimator()
        with pytest.raises(RuntimeError):
            estimator.get_consensus_labels()
        with pytest.raises(RuntimeError):
            estimator.get_quality_scores()


class TestAnnotatorAnalyzer:
    def test_analyze_returns_dataframe(self, synthetic_data):
        _, labels_df, pred_probs = synthetic_data
        estimator = ConsensusEstimator(return_annotator_stats=True)
        results = estimator.estimate(labels_df, pred_probs, verbose=False)

        analyzer = AnnotatorAnalyzer()
        stats = analyzer.analyze(results)
        assert isinstance(stats, pd.DataFrame)
        assert "annotator_quality" in stats.columns

    def test_unreliable_annotators(self, synthetic_data):
        _, labels_df, pred_probs = synthetic_data
        estimator = ConsensusEstimator(return_annotator_stats=True)
        results = estimator.estimate(labels_df, pred_probs, verbose=False)

        analyzer = AnnotatorAnalyzer(quality_threshold=0.5)
        analyzer.analyze(results)
        unreliable = analyzer.get_unreliable_annotators()
        assert isinstance(unreliable, pd.DataFrame)

    def test_ranking(self, synthetic_data):
        _, labels_df, pred_probs = synthetic_data
        estimator = ConsensusEstimator(return_annotator_stats=True)
        results = estimator.estimate(labels_df, pred_probs, verbose=False)

        analyzer = AnnotatorAnalyzer()
        analyzer.analyze(results)
        ranking = analyzer.get_annotator_ranking()
        assert len(ranking) == labels_df.shape[1]

    def test_summary_string(self, synthetic_data):
        _, labels_df, pred_probs = synthetic_data
        estimator = ConsensusEstimator(return_annotator_stats=True)
        results = estimator.estimate(labels_df, pred_probs, verbose=False)

        analyzer = AnnotatorAnalyzer()
        analyzer.analyze(results)
        summary = analyzer.summary()
        assert "Annotator Reliability Summary" in summary

    def test_missing_stats_raises(self):
        analyzer = AnnotatorAnalyzer()
        with pytest.raises(KeyError):
            analyzer.analyze({"label_quality": pd.DataFrame()})


class TestActiveLearningScorer:
    def test_score_returns_arrays(self, synthetic_data):
        _, labels_df, pred_probs = synthetic_data
        scorer = ActiveLearningScorer()
        labeled, unlabeled = scorer.score(
            labels_multiannotator=labels_df,
            pred_probs=pred_probs,
        )
        assert isinstance(labeled, np.ndarray)
        assert len(labeled) == 100
        assert len(unlabeled) == 0

    def test_recommendations(self, synthetic_data):
        _, labels_df, pred_probs = synthetic_data
        scorer = ActiveLearningScorer()
        scorer.score(labels_multiannotator=labels_df, pred_probs=pred_probs)

        recs = scorer.get_top_recommendations(n=5)
        assert len(recs) == 5
        assert all(0 <= idx < 100 for idx in recs)

    def test_score_not_called_raises(self):
        scorer = ActiveLearningScorer()
        with pytest.raises(RuntimeError):
            scorer.get_top_recommendations()


class TestSyntheticDataGeneration:
    def test_shapes(self):
        features, labels_df, pred_probs = generate_synthetic_data(
            num_examples=60, num_annotators=3, num_classes=2, seed=0
        )
        assert features.shape[0] == 60
        assert labels_df.shape == (60, 3)
        assert pred_probs.shape == (60, 2)

    def test_every_example_has_label(self):
        _, labels_df, _ = generate_synthetic_data(
            num_examples=100, missing_label_fraction=0.5, seed=7
        )
        assert not labels_df.isna().all(axis=1).any()
