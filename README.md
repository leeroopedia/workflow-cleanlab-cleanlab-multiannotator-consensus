# Multiannotator Consensus

> Analyze crowd-sourced labels to estimate consensus, label quality, and annotator reliability using cleanlab's CROWDLAB algorithm.

## Overview

### What is this?

When multiple people label the same data (e.g., in a crowdsourcing project), they often disagree. This workflow takes all those noisy, conflicting annotations and produces a single best label for each example, along with scores that tell you how confident you should be in each label and how reliable each annotator is.

### Why use this?

Simple majority voting ignores annotator skill and model knowledge. CROWDLAB treats a trained classifier as an additional "virtual annotator" and computes a weighted combination of all inputs, producing consensus labels that are more accurate than majority vote — especially when annotators disagree. It also quantifies annotator reliability so you can identify who needs retraining or removal.

### When to use this?

Use this workflow when you have classification data labeled by multiple annotators and need to:

- Determine the single best label for each example from conflicting annotations
- Identify which individual annotations are likely incorrect
- Assess and rank annotator reliability
- Decide which examples to collect additional labels for (active learning)

**Example use cases:**
- Crowdsourced labeling projects (Amazon Mechanical Turk, Labelbox, etc.)
- Internal annotation teams where quality varies across labelers
- Active learning pipelines deciding where to spend limited annotation budget
- Cleaning noisy training data before model training

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-cleanlab-cleanlab-multiannotator-consensus.git
cd workflow-cleanlab-cleanlab-multiannotator-consensus
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline with synthetic demo data
python scripts/run_pipeline.py --synthetic

# Run with your own data
python scripts/run_pipeline.py --labels data/labels.csv --pred-probs data/pred_probs.npy

# Run with a custom config
python scripts/run_pipeline.py --config config/default.yaml
```

---

## Project Structure

```
workflow-cleanlab-cleanlab-multiannotator-consensus/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Pipeline configuration (consensus method, data params, etc.)
├── src/
│   ├── __init__.py
│   ├── consensus/                 # Step 2: Consensus estimation (CROWDLAB)
│   │   ├── __init__.py
│   │   └── estimator.py          # ConsensusEstimator wrapping get_label_quality_multiannotator
│   ├── annotators/                # Step 3: Annotator reliability analysis
│   │   ├── __init__.py
│   │   └── analyzer.py           # AnnotatorAnalyzer for ranking and flagging annotators
│   ├── active_learning/           # Step 4: ActiveLab scoring for re-labeling
│   │   ├── __init__.py
│   │   └── scorer.py             # ActiveLearningScorer wrapping get_active_learning_scores
│   └── utils/                     # Shared utilities
│       ├── __init__.py
│       ├── config.py              # YAML config loading
│       ├── data_preparation.py    # Data loading and synthetic data generation
│       └── io.py                  # Result saving
├── scripts/
│   ├── run_pipeline.py            # Main entry point: runs all 5 steps
│   ├── analyze_annotators.py      # Standalone annotator analysis
│   └── recommend_relabeling.py    # Standalone active learning recommendations
├── tests/
│   └── test_pipeline.py           # Unit tests
└── .gitignore
```

**Why this structure?** This is a data quality evaluation workflow with three distinct concerns — consensus estimation, annotator analysis, and active learning — so each gets its own module under `src/`. The `scripts/` directory provides both a full-pipeline entry point and focused standalone tools for common sub-tasks.

---

## Configuration

All settings are controlled via `config/default.yaml`. CLI arguments override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `consensus.consensus_method` | How to derive consensus: `"best_quality"` (CROWDLAB) or `"majority_vote"` | `"best_quality"` |
| `consensus.quality_method` | Quality scoring: `"crowdlab"` or `"agreement"` | `"crowdlab"` |
| `consensus.calibrate_probs` | Recalibrate model predictions via temperature scaling | `false` |
| `active_learning.enabled` | Whether to compute ActiveLab scores | `true` |
| `active_learning.num_to_relabel` | Number of examples to recommend for re-labeling | `10` |
| `data.num_examples` | Number of examples in synthetic mode | `300` |
| `data.num_annotators` | Number of annotators in synthetic mode | `5` |
| `data.annotator_noise_rate` | Base noise rate for synthetic annotators | `0.2` |
| `output.output_dir` | Directory to save result CSVs | `"results"` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows five steps, matching cleanlab's multiannotator workflow:

**Step 1: Prepare Data** — Format your labels as an (N, M) matrix where rows are examples, columns are annotators, and missing entries are NaN. Obtain out-of-sample `pred_probs` from a trained classifier.

**Step 2: Compute Consensus** — CROWDLAB combines annotator labels with model predictions, weighting each source by estimated reliability. Output: consensus label, quality score, and agreement per example.

**Step 3: Assess Annotators** — Extract per-annotator quality scores, agreement with consensus, and worst-class information. Flag unreliable annotators.

**Step 4: Active Learning** — ActiveLab scores indicate which examples would benefit most from additional labels. Lower score = higher priority.

**Step 5: Save Results** — Consensus labels, annotator stats, and active learning recommendations are saved as CSVs.

### Input Data Format

**Multi-annotator labels** (`--labels`): A CSV file where each row is an example and each column is an annotator. Use empty cells or NaN for missing labels. Labels must be zero-indexed integers (0, 1, ..., K-1).

```
annotator_0,annotator_1,annotator_2
0,0,1
1,,1
2,2,
0,1,0
```

**Predicted probabilities** (`--pred-probs`): A NumPy `.npy` file of shape (N, K) with out-of-sample predicted class probabilities from a trained classifier.

### Advanced Options

```bash
# Use majority vote instead of CROWDLAB
python scripts/run_pipeline.py --synthetic --consensus-method majority_vote

# Skip active learning step
python scripts/run_pipeline.py --synthetic --no-active-learning

# Custom output directory
python scripts/run_pipeline.py --synthetic --output-dir my_results/

# Standalone annotator analysis with custom threshold
python scripts/analyze_annotators.py --synthetic --quality-threshold 0.6

# Get top 20 re-labeling recommendations
python scripts/recommend_relabeling.py --synthetic --top 20 --output recs.csv
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows PEP 8 conventions.

---

## References

- [Cleanlab repository](https://github.com/cleanlab/cleanlab) — The open-source library powering this workflow
- [CROWDLAB paper](https://arxiv.org/abs/2210.06812) — Algorithm for consensus estimation from crowd-sourced labels
- [ActiveLab paper](https://arxiv.org/abs/2301.11856) — Active learning algorithm for multi-annotator settings
- [Cleanlab multiannotator tutorial](https://docs.cleanlab.ai/stable/tutorials/multiannotator.html) — Official tutorial

---

## License

This project is provided under the MIT License.
