"""Metric sanity checks on synthetic data with known geometry (circle / line / noise)."""

import numpy as np
import pytest

from src.analysis.circular_geometry_metrics import (
    LeaveOneValueOutCircularProbe,
    bootstrap_cyclic_minus_linear_rsa,
    centered_value_centroids,
    cyclic_distance_matrix,
    cyclic_distance_matrix_for_order,
    describe_top2_pca_of_centroids,
    fit_circular_probe_on_all_values,
    linear_distance_matrix,
    project_to_circle_plane_angles_degrees,
    rsa_with_label_permutation_test,
    swap_score,
    value_angles_radians,
    wrap_angle_degrees,
)

D_MODEL = 64
NUM_TEMPLATES = 10


def embed_points_in_high_dimension(points_2d_or_1d: np.ndarray, noise_scale: float, seed: int) -> np.ndarray:
    """Embed low-dim value positions into D_MODEL dims with a random orthonormal map; add per-template noise.

    Returns [num_values, NUM_TEMPLATES, D_MODEL].
    """
    rng = np.random.default_rng(seed)
    num_values, low_dim = points_2d_or_1d.shape
    basis, _ = np.linalg.qr(rng.normal(size=(D_MODEL, low_dim)))
    clean = points_2d_or_1d @ basis.T
    return clean[:, None, :] + noise_scale * rng.normal(size=(num_values, NUM_TEMPLATES, D_MODEL))


def synthetic_circle(num_values: int, noise_scale: float = 0.05, seed: int = 0) -> np.ndarray:
    angles = value_angles_radians(num_values)
    return embed_points_in_high_dimension(np.stack([np.cos(angles), np.sin(angles)], axis=1), noise_scale, seed)


def synthetic_line(num_values: int, noise_scale: float = 0.05, seed: int = 0) -> np.ndarray:
    return embed_points_in_high_dimension(np.linspace(-1, 1, num_values)[:, None], noise_scale, seed)


def synthetic_noise(num_values: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(num_values, NUM_TEMPLATES, D_MODEL))


def test_cyclic_and_linear_distance_matrices():
    cyclic = cyclic_distance_matrix(12)
    assert cyclic[0, 11] == 1 and cyclic[0, 6] == 6 and cyclic[3, 3] == 0
    assert np.allclose(cyclic, cyclic.T)
    linear = linear_distance_matrix(12)
    assert linear[0, 11] == 11


def test_swapped_order_distance_matrix():
    swapped = cyclic_distance_matrix_for_order((0, 1, 2, 3, 4, 5, 7, 6, 8, 9, 10, 11))
    june, july, august, september = 5, 6, 7, 8
    assert swapped[june, august] == 1  # August now follows June
    assert swapped[august, july] == 1
    assert swapped[july, september] == 1
    assert swapped[june, july] == 2
    assert np.allclose(swapped, swapped.T)


def test_wrap_angle_degrees():
    assert wrap_angle_degrees(190.0) == pytest.approx(-170.0)
    assert wrap_angle_degrees(-180.0) == pytest.approx(180.0)
    assert wrap_angle_degrees(360.0) == pytest.approx(0.0)


@pytest.mark.parametrize("num_values", [7, 12])
def test_circle_passes_c1_c2_c3(num_values):
    activations = synthetic_circle(num_values)
    centroids = centered_value_centroids(activations)
    c1 = rsa_with_label_permutation_test(centroids, cyclic_distance_matrix(num_values), num_permutations=500)
    assert c1.observed_rho > 0.9 and c1.p_value < 0.01
    c2 = bootstrap_cyclic_minus_linear_rsa(activations, num_bootstrap=200)
    assert c2.ci_low > 0
    c3 = LeaveOneValueOutCircularProbe(activations).run(num_permutations=50)
    assert c3.mean_absolute_angular_error_degrees < 20
    assert c3.permutation_p_value < 0.05


def test_exact_enumeration_used_for_seven_values():
    centroids = centered_value_centroids(synthetic_circle(7))
    result = rsa_with_label_permutation_test(centroids, cyclic_distance_matrix(7))
    assert result.exact_enumeration and result.num_permutations == 5040
    # The 14 dihedral symmetries of the 7-cycle give identical rho, so p >= 14/5040.
    assert result.p_value == pytest.approx(14 / 5040, abs=1e-9)


def test_line_fails_c2_but_still_correlates_with_cyclic():
    activations = synthetic_line(12)
    c2 = bootstrap_cyclic_minus_linear_rsa(activations, num_bootstrap=200)
    assert c2.observed_difference < 0 and c2.ci_high < 0


def test_line_fails_c3():
    c3 = LeaveOneValueOutCircularProbe(synthetic_line(12)).run(num_permutations=20)
    assert c3.mean_absolute_angular_error_degrees > 30


def test_noise_fails_c1_and_c3():
    activations = synthetic_noise(12)
    c1 = rsa_with_label_permutation_test(centered_value_centroids(activations), cyclic_distance_matrix(12), num_permutations=500)
    assert c1.p_value > 0.01
    c3 = LeaveOneValueOutCircularProbe(activations).run(num_permutations=50)
    assert c3.mean_absolute_angular_error_degrees > 45 or c3.permutation_p_value > 0.01


def test_pca_description_of_clean_circle():
    description = describe_top2_pca_of_centroids(centered_value_centroids(synthetic_circle(12, noise_scale=0.01)))
    assert sum(description.explained_variance_ratio_top2) > 0.95
    assert description.cyclic_adjacency_preserved_fraction == 1.0


def test_swap_score_zero_for_unmoved_and_one_for_swapped():
    baseline = np.degrees(value_angles_radians(12))
    assert swap_score(baseline, baseline, (6, 7)) == pytest.approx(0.0)
    swapped = baseline.copy()
    swapped[6], swapped[7] = baseline[7], baseline[6]
    assert swap_score(baseline, swapped, (6, 7)) == pytest.approx(1.0)
    moved_away = baseline.copy()
    moved_away[6] -= 15.0
    moved_away[7] += 15.0
    assert swap_score(baseline, moved_away, (6, 7)) == pytest.approx(-0.5)


def test_circular_probe_plane_recovers_angles():
    activations = synthetic_circle(12, noise_scale=0.01)
    weights, target_mean, feature_mean = fit_circular_probe_on_all_values(activations, alpha=1.0)
    angles = project_to_circle_plane_angles_degrees(activations.mean(axis=1), weights, target_mean, feature_mean)
    expected = np.degrees(value_angles_radians(12))
    assert np.max(np.abs(wrap_angle_degrees(angles - expected))) < 5.0
