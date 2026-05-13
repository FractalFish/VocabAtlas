"""
Tests for trajectory separability evaluation utilities.

Covers:
- Jensen-Shannon Divergence computation
- Cluster histogram extraction from trajectories
- Histogram averaging and pairwise JSD matrices
"""

import sys
sys.path.insert(0, '/app')

import numpy as np
import pytest

from scripts.evaluate_trajectory_separability import (
    jensen_shannon_divergence,
    trajectory_cluster_histogram,
    average_histogram,
    pairwise_jsd_matrix,
)


class TestJensenShannonDivergence:
    """Tests for JSD metric."""

    def test_identical_distributions_is_zero(self):
        """JSD of a distribution with itself is 0."""
        p = np.array([0.2, 0.3, 0.5])
        assert jensen_shannon_divergence(p, p) == pytest.approx(0.0, abs=1e-10)

    def test_completely_separate_distributions_is_one(self):
        """JSD of distributions with no overlap is 1.0 (after normalisation)."""
        p = np.array([1.0, 0.0, 0.0])
        q = np.array([0.0, 1.0, 0.0])
        assert jensen_shannon_divergence(p, q) == pytest.approx(1.0, abs=1e-6)

    def test_symmetry(self):
        """JSD is symmetric: JSD(p, q) == JSD(q, p)."""
        p = np.array([0.2, 0.3, 0.5])
        q = np.array([0.5, 0.3, 0.2])
        jsd_pq = jensen_shannon_divergence(p, q)
        jsd_qp = jensen_shannon_divergence(q, p)
        assert jsd_pq == pytest.approx(jsd_qp, abs=1e-10)

    def test_partial_overlap_between_zero_and_one(self):
        """JSD for partially overlapping distributions is in (0, 1)."""
        p = np.array([0.5, 0.5, 0.0])
        q = np.array([0.25, 0.25, 0.5])
        jsd_val = jensen_shannon_divergence(p, q)
        assert 0.0 < jsd_val < 1.0


class TestTrajectoryClusterHistogram:
    """Tests for histogram extraction from trajectory steps."""

    def test_normal_case(self):
        """Steps with valid cluster IDs produce a normalised histogram."""
        steps = [
            {"cluster_id": 0}, {"cluster_id": 1}, {"cluster_id": 0},
            {"cluster_id": 2}, {"cluster_id": 1}, {"cluster_id": 0},
        ]
        all_ids = [0, 1, 2, -1]
        hist = trajectory_cluster_histogram(steps, all_ids)
        assert len(hist) == 3  # excludes noise (-1)
        assert hist.sum() == pytest.approx(1.0)
        # Cluster 0 appears 3 times -> highest
        assert hist[0] > hist[1]
        assert hist[0] > hist[2]

    def test_all_noise_returns_uniform(self):
        """All steps as noise (-1) falls back to uniform distribution."""
        steps = [
            {"cluster_id": -1}, {"cluster_id": -1}, {"cluster_id": -1},
        ]
        all_ids = [0, 1, -1]
        hist = trajectory_cluster_histogram(steps, all_ids)
        assert len(hist) == 2  # two non-noise clusters
        assert hist.sum() == pytest.approx(1.0)
        assert hist[0] == pytest.approx(hist[1], abs=1e-10)

    def test_all_none_returns_uniform(self):
        """All steps with null cluster_id falls back to uniform."""
        steps = [
            {"cluster_id": None}, {"cluster_id": None},
        ]
        all_ids = [0, 1, 2, -1]
        hist = trajectory_cluster_histogram(steps, all_ids)
        assert len(hist) == 3
        assert hist.sum() == pytest.approx(1.0)
        assert hist[0] == pytest.approx(hist[1], abs=1e-10)
        assert hist[1] == pytest.approx(hist[2], abs=1e-10)

    def test_empty_steps(self):
        """Empty step list falls back to uniform over all clusters."""
        steps = []
        all_ids = [0, 1, -1]
        hist = trajectory_cluster_histogram(steps, all_ids)
        assert len(hist) == 2
        assert hist.sum() == pytest.approx(1.0)

    def test_missing_cluster_id_key(self):
        """Steps without 'cluster_id' key are treated as None."""
        steps = [
            {"step": 0}, {"step": 1},
        ]
        all_ids = [0, -1]
        hist = trajectory_cluster_histogram(steps, all_ids)
        assert len(hist) == 1
        assert hist.sum() == pytest.approx(1.0)


class TestAverageHistogram:
    """Tests for histogram averaging."""

    def test_basic_averaging(self):
        """Average of two histograms is element-wise mean."""
        h1 = np.array([0.5, 0.5, 0.0])
        h2 = np.array([0.0, 0.5, 0.5])
        avg = average_histogram([h1, h2])
        expected = np.array([0.25, 0.5, 0.25])
        np.testing.assert_allclose(avg, expected, atol=1e-10)

    def test_single_histogram(self):
        """Average of one histogram is itself."""
        h1 = np.array([0.2, 0.8])
        avg = average_histogram([h1])
        np.testing.assert_allclose(avg, h1, atol=1e-10)

    def test_empty_list_raises(self):
        """Empty list raises ValueError."""
        with pytest.raises(ValueError):
            average_histogram([])


class TestPairwiseJsdMatrix:
    """Tests for pairwise JSD matrix computation."""

    def test_symmetry_and_zero_diagonal(self):
        """Matrix is symmetric with zero diagonal."""
        hists = [
            np.array([0.5, 0.5, 0.0]),
            np.array([0.0, 0.5, 0.5]),
            np.array([0.2, 0.3, 0.5]),
        ]
        mat = pairwise_jsd_matrix(hists)
        assert mat.shape == (3, 3)
        # Diagonal is zero
        np.testing.assert_allclose(np.diag(mat), 0.0, atol=1e-10)
        # Symmetric
        np.testing.assert_allclose(mat, mat.T, atol=1e-10)

    def test_identical_histograms_zero_jsd(self):
        """Identical histograms have JSD=0."""
        h = np.array([0.3, 0.7])
        mat = pairwise_jsd_matrix([h, h, h])
        np.testing.assert_allclose(mat, 0.0, atol=1e-10)
