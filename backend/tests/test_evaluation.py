"""
Tests for clustering evaluation service (NMI/ARI).
"""
import sys
sys.path.insert(0, '/app')

import pytest
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

from services.evaluation import evaluate_clustering


def test_evaluate_clustering_perfect_match():
    """Perfect agreement should produce NMI=1 and ARI=1."""
    ground_truth = [0, 0, 1, 1, 2, 2]
    predicted = [0, 0, 1, 1, 2, 2]

    scores = evaluate_clustering(predicted, ground_truth)

    assert scores["nmi"] == pytest.approx(1.0)
    assert scores["ari"] == pytest.approx(1.0)


def test_evaluate_clustering_random_like_labels_low_scores():
    """Weak agreement should produce relatively low NMI/ARI."""
    ground_truth = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    predicted = [2, 1, 0, 2, 1, 0, 2, 1, 0]

    scores = evaluate_clustering(predicted, ground_truth)

    assert scores["nmi"] < 0.5
    assert scores["ari"] < 0.2


def test_evaluate_clustering_mismatched_lengths_raises_value_error():
    """Mismatched label lengths must raise ValueError."""
    predicted = [0, 1, 1]
    ground_truth = [0, 1]

    with pytest.raises(ValueError, match="same length"):
        evaluate_clustering(predicted, ground_truth)


def test_evaluate_clustering_known_example_matches_sklearn():
    """Service should match sklearn metrics on a known label assignment."""
    ground_truth = [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]
    predicted = [0, 0, 1, 1, 1, 2, 2, 2, 0, 0]

    scores = evaluate_clustering(predicted, ground_truth)
    expected_nmi = normalized_mutual_info_score(ground_truth, predicted)
    expected_ari = adjusted_rand_score(ground_truth, predicted)

    assert scores["nmi"] == pytest.approx(expected_nmi)
    assert scores["ari"] == pytest.approx(expected_ari)
