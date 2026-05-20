"""
Tests for the _get_cluster_id_for_token helper in api.routes.
"""
import sys
sys.path.insert(0, '/app')

from unittest.mock import patch, Mock
import pytest

from api.routes import _get_cluster_id_for_token


def _make_state(token_id_to_cluster: dict):
    """Build a minimal mock VocabularyClusterState."""
    state = Mock()
    state.token_id_to_cluster = token_id_to_cluster
    return state


class TestGetClusterIdForToken:
    """Test cases for _get_cluster_id_for_token."""

    def test_normal_token_returns_cluster_id(self):
        """A token that belongs to a cluster returns its cluster id."""
        with patch('api.routes.get_cluster_state', return_value=_make_state({0: 0, 1: -1, 2: 1})):
            assert _get_cluster_id_for_token(0) == 0

    def test_noise_token_returns_negative_one(self):
        """A token labelled as noise returns -1."""
        with patch('api.routes.get_cluster_state', return_value=_make_state({0: 0, 1: -1, 2: 1})):
            assert _get_cluster_id_for_token(1) == -1

    def test_missing_state_returns_none(self):
        """When no cluster state exists, return None."""
        with patch('api.routes.get_cluster_state', return_value=None):
            assert _get_cluster_id_for_token(0) is None

    def test_out_of_bounds_returns_none(self):
        """A token_id absent from the lookup map returns None."""
        with patch('api.routes.get_cluster_state', return_value=_make_state({0: 0, 1: -1, 2: 1})):
            assert _get_cluster_id_for_token(5) is None

    def test_negative_token_id_returns_none(self):
        """A negative token_id returns None."""
        with patch('api.routes.get_cluster_state', return_value=_make_state({0: 0, 1: -1, 2: 1})):
            assert _get_cluster_id_for_token(-1) is None
