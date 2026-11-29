"""Does the learned geometry of board-square representations match the board's geometry / topology?

Representations
---------------
For each residual-stream site, the representation of square v is the mean activation over all
positions where v's node token is the CURRENT token (the model "is at" v), indexed by node_index
(board position row * N + col), NOT by token id; the random label permutation is undone here.

Metrics
-------
RSA model selection   Spearman rho between the Euclidean distance matrix of the (centered) node
                      representations and the graph-geodesic distance matrix of each candidate topology.
                      Candidates share most interior structure (their geodesic matrices correlate at
                      rho ~ 0.57-0.87 on an 8x8 board), so the margin between candidates matters, not the
                      absolute rho.
Seam-pair RSA         the same, restricted to node pairs whose geodesic distance differs between two
                      candidate topologies (e.g. cylinder vs mobius).
Persistent homology   Vietoris-Rips (ripser) on the representation distance matrix, over Z/2 and Z/3.
                      See persistent_homology_betti_summary for what the fields can and cannot tell apart.

Ground-truth Betti numbers (b0, b1, b2) of the surfaces the boards cellulate:
    flat_grid (disk)     (1, 0, 0)        any field
    cylinder (annulus)   (1, 1, 0)        any field
    mobius               (1, 1, 0)        any field
    torus                (1, 2, 1)        any field
    klein_bottle         (1, 2, 1) over Z/2;  (1, 1, 0) over Z/p for odd p (e.g. Z/3) and Q
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
import torch
from ripser import ripser
from scipy.stats import spearmanr

from src.analysis.circular_geometry_metrics import euclidean_distance_matrix, upper_triangle_values
from src.data.board_topologies import SUPPORTED_TOPOLOGIES, compute_geodesic_distance_matrix
from src.data.generate_board_random_walks import invert_square_labels

EMBEDDING_SITE_NAME = "blocks.0.hook_resid_pre"

_GROUND_TRUTH_BETTI_NUMBERS: dict[str, dict[str, tuple[int, int, int]]] = {
    # topology -> {"two": over Z/2, "odd": over Z/p, p odd prime (and over Q)}
    "flat_grid": {"two": (1, 0, 0), "odd": (1, 0, 0)},
    "cylinder": {"two": (1, 1, 0), "odd": (1, 1, 0)},
    "mobius": {"two": (1, 1, 0), "odd": (1, 1, 0)},
    "torus": {"two": (1, 2, 1), "odd": (1, 2, 1)},
    "klein_bottle": {"two": (1, 2, 1), "odd": (1, 1, 0)},
}


def board_residual_stream_site_names(num_layers: int) -> list[str]:
    """['blocks.0.hook_resid_pre', 'blocks.0.hook_resid_post', ..., f'blocks.{n-1}.hook_resid_post']."""
    return [EMBEDDING_SITE_NAME] + [f"blocks.{layer}.hook_resid_post" for layer in range(num_layers)]


def ground_truth_betti_numbers(topology: str, field: int) -> tuple[int, int, int]:
    """(b0, b1, b2) of the topology's surface with Z/field coefficients (field must be prime)."""
    if topology not in _GROUND_TRUTH_BETTI_NUMBERS:
        raise ValueError(f"Unknown topology {topology!r}; expected one of {SUPPORTED_TOPOLOGIES}.")
    if field < 2 or any(field % divisor == 0 for divisor in range(2, int(field ** 0.5) + 1)):
        raise ValueError(f"field must be a prime (got {field}).")
    return _GROUND_TRUTH_BETTI_NUMBERS[topology]["two" if field == 2 else "odd"]


@lru_cache(maxsize=None)
def _cached_geodesic_distance_matrix(topology: str, board_size: int) -> np.ndarray:
    distances = compute_geodesic_distance_matrix(topology, board_size).astype(float)
    distances.setflags(write=False)
    return distances


# --------------------------------------------------------------------------- representation extraction

@dataclass
class NodeTokenRepresentations:
    """Per-site mean representations, rows indexed by node_index (board position)."""

    site_names: list[str]
    representations_by_site: dict[str, np.ndarray]  # site -> [num_nodes, d_model] float64 (NaN rows: never seen)
    occurrence_counts: np.ndarray  # [num_nodes] number of positions averaged per node

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        arrays = {f"site::{site}": values for site, values in self.representations_by_site.items()}
        arrays["occurrence_counts"] = self.occurrence_counts
        return arrays


@torch.no_grad()
def extract_node_token_representations(
    model,
    sequences: np.ndarray,
    square_labels: np.ndarray,
    board_size: int,
    sites: list[str] | None = None,
    batch_size: int = 256,
    first_position_to_include: int = 1,
) -> NodeTokenRepresentations:
    """Mean residual activation at every position whose current token is a node token, per board square.

    ``sequences`` are full walk token arrays [num_walks, seq_len] (all positions are run). Positions
    before ``first_position_to_include`` are skipped (default 1 keeps every node, including the start
    square right after BOS at position 1). ``sites`` defaults to the embedding plus every block output.
    """
    num_nodes = board_size * board_size
    square_labels = np.asarray(square_labels, dtype=np.int64)
    if square_labels.shape != (num_nodes,) or not np.array_equal(np.sort(square_labels), np.arange(num_nodes)):
        raise ValueError(f"square_labels must be a permutation of 0..{num_nodes - 1}.")
    sites = list(sites) if sites is not None else board_residual_stream_site_names(model.cfg.n_layers)
    site_set = set(sites)
    device = model.cfg.device
    node_index_of_token = torch.from_numpy(invert_square_labels(square_labels))

    sums = {site: np.zeros((num_nodes, model.cfg.d_model), dtype=np.float64) for site in sites}
    counts = np.zeros(num_nodes, dtype=np.int64)
    was_training = model.training
    model.eval()
    for start in range(0, sequences.shape[0], batch_size):
        tokens = torch.from_numpy(np.asarray(sequences[start : start + batch_size], dtype=np.int64))
        positions = torch.arange(tokens.shape[1])[None, :].expand_as(tokens)
        is_node = (tokens < num_nodes) & (positions >= first_position_to_include)
        node_indices = node_index_of_token[tokens[is_node]]
        counts += np.bincount(node_indices.numpy(), minlength=num_nodes)
        _, cache = model.run_with_cache(tokens.to(device), names_filter=lambda name: name in site_set)
        node_indices_on_device = node_indices.to(device)
        is_node_on_device = is_node.to(device)
        for site in sites:
            activations = cache[site][is_node_on_device].float()  # [num_node_positions, d_model]
            batch_sums = torch.zeros((num_nodes, activations.shape[1]), dtype=torch.float32, device=device)
            batch_sums.index_add_(0, node_indices_on_device, activations)
            sums[site] += batch_sums.cpu().numpy().astype(np.float64)
        del cache
    if was_training:
        model.train()

    with np.errstate(invalid="ignore", divide="ignore"):
        representations = {site: sums[site] / counts[:, None] for site in sites}  # NaN rows where count == 0
    return NodeTokenRepresentations(site_names=sites, representations_by_site=representations, occurrence_counts=counts)


# --------------------------------------------------------------------------- distances and RSA

def representation_distance_matrix(node_representations: np.ndarray) -> np.ndarray:
    """Euclidean distances between node representations (full d_model) after centering over nodes."""
    points = np.asarray(node_representations, dtype=np.float64)
    if not np.all(np.isfinite(points)):
        raise ValueError("node_representations contain NaN/inf (a square was never observed?).")
    centered = points - points.mean(axis=0, keepdims=True)
    distances = euclidean_distance_matrix(centered)
    np.fill_diagonal(distances, 0.0)
    return 0.5 * (distances + distances.T)


def rsa_model_selection_matrix(
    node_representations: np.ndarray,
    board_size: int,
    candidate_topologies: tuple[str, ...] = SUPPORTED_TOPOLOGIES,
) -> dict[str, float]:
    """{candidate topology: Spearman rho(representation distances, candidate geodesic distances)}.

    One row of the model-selection confusion matrix (rows = trained topology, columns = candidates).
    """
    representation_distances = upper_triangle_values(representation_distance_matrix(node_representations))
    return {
        topology: float(
            spearmanr(representation_distances, upper_triangle_values(_cached_geodesic_distance_matrix(topology, board_size))).statistic
        )
        for topology in candidate_topologies
    }


@dataclass
class SeamPairRsaResult:
    topology_a: str
    topology_b: str
    num_differing_pairs: int
    num_total_pairs: int
    rho_with_topology_a: float
    rho_with_topology_b: float
    rho_difference_a_minus_b: float
    rho_with_geodesic_difference_a_minus_b: float  # Spearman(rep. distance, d_a - d_b); > 0 favours a

    def to_dict(self) -> dict:
        return asdict(self)


def differing_geodesic_pair_mask(board_size: int, topology_a: str, topology_b: str) -> np.ndarray:
    """Bool over upper-triangle pairs (i < j): True where the two geodesic distances differ."""
    return upper_triangle_values(_cached_geodesic_distance_matrix(topology_a, board_size)) != upper_triangle_values(
        _cached_geodesic_distance_matrix(topology_b, board_size)
    )


def seam_pair_rsa(node_representations: np.ndarray, board_size: int, topology_a: str, topology_b: str) -> SeamPairRsaResult:
    """RSA against topology_a and topology_b restricted to the node pairs where their geodesics differ.

    Overall RSA between candidates is dominated by shared interior structure; this isolates the pairs
    that carry the evidence for one gluing over the other. Pairs are not independent (64 nodes yield
    ~2000 pairs), so any significance test should permute nodes, not pairs.
    """
    mask = differing_geodesic_pair_mask(board_size, topology_a, topology_b)
    representation_distances = upper_triangle_values(representation_distance_matrix(node_representations))[mask]
    distances_a = upper_triangle_values(_cached_geodesic_distance_matrix(topology_a, board_size))[mask]
    distances_b = upper_triangle_values(_cached_geodesic_distance_matrix(topology_b, board_size))[mask]
    if mask.sum() < 3:
        raise ValueError(f"{topology_a} and {topology_b} differ on fewer than 3 pairs at board_size={board_size}.")
    rho_a = float(spearmanr(representation_distances, distances_a).statistic)
    rho_b = float(spearmanr(representation_distances, distances_b).statistic)
    return SeamPairRsaResult(
        topology_a=topology_a,
        topology_b=topology_b,
        num_differing_pairs=int(mask.sum()),
        num_total_pairs=int(mask.size),
        rho_with_topology_a=rho_a,
        rho_with_topology_b=rho_b,
        rho_difference_a_minus_b=rho_a - rho_b,
        rho_with_geodesic_difference_a_minus_b=float(spearmanr(representation_distances, distances_a - distances_b).statistic),
    )


def classical_mds_embedding(distance_matrix: np.ndarray, num_dimensions: int | None = None) -> np.ndarray:
    """Classical (Torgerson) MDS coordinates; keeps all positive-eigenvalue dimensions if num_dimensions is None.

    Graph-geodesic matrices of these boards are not Euclidean (30-40% of the eigenvalue mass of the
    double-centered matrix is negative), so the embedding inflates short distances.
    """
    distances = np.asarray(distance_matrix, dtype=np.float64)
    num_points = distances.shape[0]
    centering = np.eye(num_points) - 1.0 / num_points
    gram = -0.5 * centering @ (distances ** 2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (gram + gram.T))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    keep = eigenvalues > 1e-9 * eigenvalues[0]
    if num_dimensions is not None:
        keep[num_dimensions:] = False
    return eigenvectors[:, keep] * np.sqrt(eigenvalues[keep])


# --------------------------------------------------------------------------- persistent homology

@dataclass
class PersistentHomologyFieldSummary:
    """Rips persistence over one coefficient field."""

    coefficient_field: int
    max_finite_h0_death: float
    persistence_threshold: float  # = persistence_threshold_fraction * max_finite_h0_death
    num_bars_above_threshold: dict[int, int]  # homology dimension (1..maxdim) -> count
    normalized_persistences: dict[int, list[float]]  # dimension -> persistences / max_finite_h0_death, descending
    diagrams: list[np.ndarray]  # per dimension 0..maxdim, [num_bars, 2] (birth, death); death may be inf

    def to_dict(self, include_diagrams: bool = True) -> dict:
        record = {
            "coefficient_field": self.coefficient_field,
            "max_finite_h0_death": self.max_finite_h0_death,
            "persistence_threshold": self.persistence_threshold,
            "num_bars_above_threshold": {str(k): v for k, v in self.num_bars_above_threshold.items()},
            "normalized_persistences": {str(k): _finite_or_none(v) for k, v in self.normalized_persistences.items()},
        }
        if include_diagrams:
            record["diagrams"] = [[_finite_or_none(bar.tolist()) for bar in diagram] for diagram in self.diagrams]
        return record


@dataclass
class PersistentHomologyBettiSummary:
    persistence_threshold_fraction: float
    maxdim: int
    by_field: dict[int, PersistentHomologyFieldSummary]

    def estimated_betti_numbers(self, field: int) -> tuple[int, ...]:
        """(b1, ..., b_maxdim) estimated as bar counts above threshold (b0 is not estimated)."""
        counts = self.by_field[field].num_bars_above_threshold
        return tuple(counts[dimension] for dimension in range(1, self.maxdim + 1))

    def to_dict(self, include_diagrams: bool = True) -> dict:
        return {
            "persistence_threshold_fraction": self.persistence_threshold_fraction,
            "maxdim": self.maxdim,
            "by_field": {str(field): summary.to_dict(include_diagrams) for field, summary in self.by_field.items()},
        }


def _finite_or_none(values):
    """JSON-safe copy of a (nested) list: inf / nan -> None."""
    if isinstance(values, list):
        return [_finite_or_none(value) for value in values]
    return float(values) if np.isfinite(values) else None


def persistent_homology_betti_summary_from_distance_matrix(
    distance_matrix: np.ndarray,
    coefficient_fields: tuple[int, ...] = (2, 3),
    maxdim: int = 2,
    persistence_threshold_fraction: float = 0.25,
) -> PersistentHomologyBettiSummary:
    """Rips persistence of a distance matrix; counts H1..H_maxdim bars with persistence > threshold.

    threshold = persistence_threshold_fraction * (largest finite H0 death), i.e. a multiple of the
    longest edge of the minimum spanning tree (the coarsest sampling gap). Infinite bars count as
    above threshold. The full sorted persistences (normalized by the same scale) are returned so any
    later pre-registered threshold can be applied without recomputation.
    """
    distances = np.asarray(distance_matrix, dtype=np.float64)
    by_field: dict[int, PersistentHomologyFieldSummary] = {}
    for field in coefficient_fields:
        diagrams = ripser(distances, distance_matrix=True, maxdim=maxdim, coeff=int(field))["dgms"]
        finite_h0_deaths = diagrams[0][np.isfinite(diagrams[0][:, 1]), 1]
        scale = float(finite_h0_deaths.max()) if finite_h0_deaths.size else 1.0
        if scale <= 0:
            scale = 1.0
        threshold = persistence_threshold_fraction * scale
        counts, normalized = {}, {}
        for dimension in range(1, maxdim + 1):
            persistence = diagrams[dimension][:, 1] - diagrams[dimension][:, 0]
            counts[dimension] = int(np.sum(persistence > threshold))
            normalized[dimension] = sorted((persistence / scale).tolist(), reverse=True)
        by_field[int(field)] = PersistentHomologyFieldSummary(
            coefficient_field=int(field),
            max_finite_h0_death=scale,
            persistence_threshold=threshold,
            num_bars_above_threshold=counts,
            normalized_persistences=normalized,
            diagrams=[np.asarray(diagram) for diagram in diagrams],
        )
    return PersistentHomologyBettiSummary(persistence_threshold_fraction, maxdim, by_field)


def persistent_homology_betti_summary(
    node_representations: np.ndarray,
    coefficient_fields: tuple[int, ...] = (2, 3),
    maxdim: int = 2,
    persistence_threshold_fraction: float = 0.25,
) -> PersistentHomologyBettiSummary:
    """Rips persistent homology of the node representations (centered Euclidean, full d_model).

    What the fields can tell apart: over Z/2 the torus and Klein bottle both have (b1, b2) = (2, 1);
    over Z/3 the Klein bottle has (1, 0), so Z/3 separates them. Cylinder and Mobius band have equal
    Betti numbers over every field (both deformation-retract to a circle), so homology cannot separate
    them; only metric structure (seam_pair_rsa) or orientability can.

    The default threshold fraction 0.25 is a PLACEHOLDER to be fixed by the pre-registration. Validation
    on 8x8 boards (tests/test_board_walk_training_and_geometry.py) shows it is too low: unit-square
    (4-cycle) bars and sampling-noise bars exceed it, so it overcounts H1.
    """
    return persistent_homology_betti_summary_from_distance_matrix(
        representation_distance_matrix(node_representations),
        coefficient_fields=coefficient_fields,
        maxdim=maxdim,
        persistence_threshold_fraction=persistence_threshold_fraction,
    )
