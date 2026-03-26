"""
Clustering Evaluation Service.

Provides external clustering quality metrics against ground-truth labels.
"""

from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score


def evaluate_clustering(
    predicted_labels: list[int],
    ground_truth_labels: list[int],
) -> dict:
    """Evaluate clustering quality using NMI and ARI.

    Mathematical definitions:
    - Normalized Mutual Information (NMI):
      NMI(U, V) = I(U; V) / mean(H(U), H(V)), where I is mutual information
      and H is entropy. Range: [0, 1], with 1 indicating perfect agreement.
    - Adjusted Rand Index (ARI):
      ARI = (RI - E[RI]) / (max(RI) - E[RI]), where RI is the Rand index and
      E[RI] is its expected value under random labeling. Range: [-1, 1], with
      1 indicating perfect agreement.

    Args:
        predicted_labels: Cluster assignments from algorithm.
        ground_truth_labels: True cluster labels.

    Returns:
        Dictionary with:
            - "nmi": Normalized Mutual Information score
            - "ari": Adjusted Rand Index score

    Raises:
        ValueError: If label lists have different lengths.
    """
    if len(predicted_labels) != len(ground_truth_labels):
        raise ValueError(
            "predicted_labels and ground_truth_labels must have the same length"
        )

    nmi = normalized_mutual_info_score(ground_truth_labels, predicted_labels)
    ari = adjusted_rand_score(ground_truth_labels, predicted_labels)

    return {
        "nmi": float(nmi),
        "ari": float(ari),
    }


__all__ = ["evaluate_clustering"]
