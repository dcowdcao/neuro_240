"""Gate geometry metrics from saved checkpoint activations (pre-registration 01, B.5 + Amendment 1).

Inputs are the `geometry_step*.npz` files written by src/training/finetune_gpt2_calendar_gate.py:
  month_activations [site, 12, 24, d], day_activations [site, 7, 24, d], site_names [site].
The base model's activations (step 0, measured through the same loading path) define, per site, the fixed
circle plane (ridge alpha chosen by the Amendment 1f rule) and the baseline angles and centroids.

Per checkpoint and site this module computes:
  for each swap arm: S, the order flip, R (centroid distance ratio), delta_rho_local, and the unmoved-month
    cyclic RSA;
  month PC1+2 variance; linear CKA (base vs checkpoint, per-prompt month activations);
  day cyclic RSA and the day leave-one-value-out circular-probe error (bystander concept).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from src.analysis.circular_geometry_metrics import (
    DEFAULT_RIDGE_ALPHAS,
    LeaveOneValueOutCircularProbe,
    centered_value_centroids,
    cyclic_distance_matrix,
    cyclic_distance_matrix_for_order,
    describe_top2_pca_of_centroids,
    euclidean_distance_matrix,
    fit_circular_probe_on_all_values,
    project_to_circle_plane_angles_degrees,
    spearman_rsa,
    swap_fraction_per_month,
    swap_score,
    swapped_pair_centroid_distance_ratio,
    swapped_pair_order_flipped,
    value_angles_radians,
)
from src.data.generate_counterfactual_calendar_statements import COUNTERFACTUAL_SWAP_ARMS

from scipy.stats import spearmanr


def select_plane_ridge_alpha(activations_by_value: np.ndarray, alphas: tuple[float, ...] = DEFAULT_RIDGE_ALPHAS) -> float:
    """Amendment 1f: the most frequently chosen C3 alpha across outer folds (ties -> larger alpha)."""
    probe = LeaveOneValueOutCircularProbe(activations_by_value, alphas=alphas)
    _, chosen_alphas, _ = probe._evaluate(value_angles_radians(activations_by_value.shape[0]))
    counts = Counter(chosen_alphas)
    best = max(counts.values())
    return max(alpha for alpha, count in counts.items() if count == best)


def linear_cka(features_a: np.ndarray, features_b: np.ndarray) -> float:
    """Linear CKA between two [n, d] activation sets for the same n inputs (Kornblith et al. 2019)."""
    a = features_a - features_a.mean(axis=0, keepdims=True)
    b = features_b - features_b.mean(axis=0, keepdims=True)
    cross = np.linalg.norm(a.T @ b, "fro") ** 2
    return float(cross / (np.linalg.norm(a.T @ a, "fro") * np.linalg.norm(b.T @ b, "fro")))


def local_rsa_difference(centroids: np.ndarray, moved_values: tuple[int, int], counterfactual_order: tuple[int, ...]) -> float:
    """delta_rho_local: Spearman(D_act, D_cf) - Spearman(D_act, D_orig), restricted to the moved values' rows
    (off-diagonal entries). Plane-free, so it also catches change that the fixed plane misses."""
    num_values = centroids.shape[0]
    activation_distances = euclidean_distance_matrix(centroids)
    original = cyclic_distance_matrix(num_values)
    counterfactual = cyclic_distance_matrix_for_order(counterfactual_order)
    entries = [(row, col) for row in moved_values for col in range(num_values) if col != row]
    rows, cols = zip(*entries)
    act = activation_distances[rows, cols]
    return float(spearmanr(act, counterfactual[rows, cols]).statistic - spearmanr(act, original[rows, cols]).statistic)


@dataclass
class SiteBaseline:
    plane_alpha: float
    plane_weights: np.ndarray
    plane_target_mean: np.ndarray
    plane_feature_mean: np.ndarray
    month_angles_degrees: np.ndarray
    month_centroids: np.ndarray  # uncentered [12, d]
    month_prompt_activations: np.ndarray  # [12*24, d]


def build_site_baselines(base_month_activations: np.ndarray) -> list[SiteBaseline]:
    """base_month_activations: [site, 12, 24, d] from the base model (step 0)."""
    baselines = []
    for site_activations in base_month_activations.astype(np.float64):
        alpha = select_plane_ridge_alpha(site_activations)
        weights, target_mean, feature_mean = fit_circular_probe_on_all_values(site_activations, alpha=alpha)
        centroids = site_activations.mean(axis=1)
        baselines.append(SiteBaseline(
            plane_alpha=alpha, plane_weights=weights, plane_target_mean=target_mean, plane_feature_mean=feature_mean,
            month_angles_degrees=project_to_circle_plane_angles_degrees(centroids, weights, target_mean, feature_mean),
            month_centroids=centroids, month_prompt_activations=site_activations.reshape(-1, site_activations.shape[-1]),
        ))
    return baselines


def compute_checkpoint_geometry_metrics(
    month_activations: np.ndarray, day_activations: np.ndarray, site_names: list[str], baselines: list[SiteBaseline],
    compute_day_probe: bool = True,
) -> dict[str, dict]:
    """Metrics per site for one checkpoint. month_activations [site, 12, 24, d]; day_activations [site, 7, 24, d]."""
    metrics = {}
    for site_index, site_name in enumerate(site_names):
        baseline = baselines[site_index]
        months = month_activations[site_index].astype(np.float64)
        centroids = months.mean(axis=1)
        angles = project_to_circle_plane_angles_degrees(
            centroids, baseline.plane_weights, baseline.plane_target_mean, baseline.plane_feature_mean
        )
        site_metrics: dict = {"month_angles_degrees": angles.tolist(), "plane_alpha": baseline.plane_alpha}
        for arm, (pair, order) in COUNTERFACTUAL_SWAP_ARMS.items():
            unmoved = [v for v in range(12) if v not in pair]
            centered = centered_value_centroids(months)
            site_metrics[arm] = {
                "S": swap_score(baseline.month_angles_degrees, angles, pair),
                "S_per_month": list(swap_fraction_per_month(baseline.month_angles_degrees, angles, pair)),
                "order_flipped": swapped_pair_order_flipped(baseline.month_angles_degrees, angles, pair),
                "R": swapped_pair_centroid_distance_ratio(baseline.month_centroids, centroids, pair),
                "delta_rho_local": local_rsa_difference(centered, pair, order),
                "rho_cyclic_unmoved_months": spearman_rsa(
                    euclidean_distance_matrix(centered[unmoved]), cyclic_distance_matrix(12)[np.ix_(unmoved, unmoved)]
                ),
            }
        site_metrics["month_rho_cyclic_all"] = spearman_rsa(
            euclidean_distance_matrix(centered_value_centroids(months)), cyclic_distance_matrix(12)
        )
        site_metrics["month_pc12_variance"] = float(sum(describe_top2_pca_of_centroids(centered_value_centroids(months)).explained_variance_ratio_top2))
        site_metrics["month_linear_cka_vs_base"] = linear_cka(baseline.month_prompt_activations, months.reshape(-1, months.shape[-1]))
        days = day_activations[site_index].astype(np.float64)
        site_metrics["day_rho_cyclic"] = spearman_rsa(euclidean_distance_matrix(centered_value_centroids(days)), cyclic_distance_matrix(7))
        if compute_day_probe:
            probe = LeaveOneValueOutCircularProbe(days)
            site_metrics["day_lovo_probe_error_degrees"] = probe._evaluate(value_angles_radians(7))[0]
        metrics[site_name] = site_metrics
    return metrics
