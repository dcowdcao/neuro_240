"""Train a from-scratch transformer on board random walks and evaluate it at every checkpoint.

Sequences are [BOS, node_0, dir_1, node_1, ..., dir_L, node_L] (src/data/generate_board_random_walks.py).
The input is sequence[:, :-1] and the target sequence[:, 1:], so logits at position t predict token t+1.

Loss positions
--------------
``destination_nodes`` (default): cross-entropy only where the current input token is a direction token,
i.e. the target is the square reached by that move. The first node (after BOS) is excluded because the
start square is uniformly random and carries no board information. ``all_tokens``: standard next-token
loss at every position (start square and the random direction choices included). Both losses are
always logged.

Evaluation (every checkpoint, one JSONL record)
-----------------------------------------------
validation_*      fresh walks on the training graph (same distribution as training, never trained on):
                  accuracy / loss / P(correct) at every destination position. All their transitions are
                  "seen edges".
held_out_edge_*   test walks whose LAST move traverses a held-out edge (never in training): accuracy and
                  P(correct) of the final destination, overall and split by seam-crossing vs non-seam
                  held-out edges, plus per held-out directed edge. Accuracy is argmax over the full vocab.

Sparse-observation format (pre-registration 07 DRAFT; ``sequence_format="sparse_observation"``)
---------------------------------------------------------------------------------------------
The same walks with each intermediate square shown with probability p (src/data/generate_board_random_walks.py).
The destination-node loss then covers every SHOWN square, predicted from the last shown square plus the directions
since. evaluate_sparse_observation_board_walk_model adds accuracy by "moves since the last shown square" and a second,
mid-path held-out test (held_out_mid_path_*). The dense format above is unchanged.

Distance supervision (optional; configs/board_distance_supervision_8x8.yaml)
---------------------------------------------------------------------------
When ``BoardWalkDatasets.distance_supervision`` is set (attach_distance_supervision_to_board_walk_datasets), every
step trains on the SAME walk batch as without it (same sampler, same seed) plus ``num_queries_per_step`` distance
queries drawn from a separate seed stream, in one forward pass. Loss = the walk loss (unchanged, over the walk rows
only) + query_loss_weight * the query cross-entropy (src/training/board_distance_query_training.py). Every checkpoint
also gets distance_predictions/step_XXXXXX.npz and per-pair-class distance metrics in its evaluation record. With
``distance_supervision`` None (pre-registrations 02 and 07) nothing changes.

Checkpoint at step s = weights after s optimizer updates (step 0 = initialization).
Everything is deterministic given the seeds (on CPU; MPS/CUDA kernels may differ in the last bits).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformer_lens import HookedTransformer

from src.data.board_edge_lengths_and_distance_queries import (
    BoardDistanceSupervision,
    DistanceQuerySampler,
    build_board_distance_supervision,
)
from src.data.board_topologies import DIRECTIONS, list_seam_crossing_edges
from src.data.generate_board_random_walks import (
    SEQUENCE_FORMAT_CHOICES,
    BoardVocabulary,
    build_board_vocabulary,
    build_train_and_heldout_edge_test_sets,
    convert_dense_walks_to_sparse_observation,
    count_consecutive_direction_tokens,
    final_square_positions,
    generate_mid_path_held_out_edge_test_sequences,
    generate_random_walk_sequences,
    held_out_edges_to_directed_edges,
    sample_square_observation_mask,
)
from src.models.build_board_walk_transformer import (
    BoardWalkTransformerArchitecture,
    build_board_walk_transformer_from_architecture,
)
from src.training.board_distance_query_training import (
    compute_distance_query_loss,
    evaluate_and_save_distance_predictions,
)

LOSS_TARGET_POSITION_CHOICES: tuple[str, ...] = ("destination_nodes", "all_tokens")
LEARNING_RATE_SCHEDULE_CHOICES: tuple[str, ...] = ("cosine", "constant")
DEFAULT_LOG_SPACED_CHECKPOINT_STEPS: tuple[int, ...] = (0, 10, 20, 50, 100, 200, 500)


# --------------------------------------------------------------------------- configuration and seeds

@dataclass(frozen=True)
class BoardWalkTrainingConfig:
    """Optimizer, schedule, checkpointing and evaluation settings for one training run."""

    num_steps: int
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 0.1
    adam_betas: tuple[float, float] = (0.9, 0.98)
    warmup_steps: int = 500
    learning_rate_schedule: str = "cosine"
    final_learning_rate_fraction: float = 0.1  # cosine decays to this fraction of learning_rate at num_steps
    gradient_clip_norm: float | None = 1.0
    loss_target_positions: str = "destination_nodes"
    log_spaced_checkpoint_steps: tuple[int, ...] = DEFAULT_LOG_SPACED_CHECKPOINT_STEPS
    linear_checkpoint_interval: int = 500
    training_log_interval: int = 10
    evaluation_batch_size: int = 512
    batch_order_seed: int = 0
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.loss_target_positions not in LOSS_TARGET_POSITION_CHOICES:
            raise ValueError(f"loss_target_positions must be one of {LOSS_TARGET_POSITION_CHOICES}.")
        if self.learning_rate_schedule not in LEARNING_RATE_SCHEDULE_CHOICES:
            raise ValueError(f"learning_rate_schedule must be one of {LEARNING_RATE_SCHEDULE_CHOICES}.")
        if self.num_steps < 0 or self.batch_size < 1 or self.warmup_steps < 0 or self.training_log_interval < 1:
            raise ValueError("num_steps >= 0, batch_size >= 1, warmup_steps >= 0 and training_log_interval >= 1 are required.")


def derive_run_seeds(seed: int) -> dict[str, int]:
    """Independent sub-seeds for one run.

    ``data`` is passed to build_train_and_heldout_edge_test_sets, which itself spawns children 0..3 of
    SeedSequence(seed) for labels / held-out edges / train walks / test walks. Children 4..6 are used
    here, so no stream is shared.
    """
    children = np.random.SeedSequence(seed).spawn(7)
    return {
        "data": int(seed),
        "validation_walks": int(children[4].generate_state(1)[0]),
        "model_init": int(children[5].generate_state(1)[0]),
        "batch_order": int(children[6].generate_state(1)[0]),
    }


def resolve_device(device: str) -> str:
    """'auto' -> cuda if available, else mps, else cpu. Explicit names are checked for availability."""
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("device 'cuda' requested but CUDA is not available.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("device 'mps' requested but MPS is not available.")
    return device


def build_checkpoint_schedule(
    num_steps: int,
    log_spaced_steps: tuple[int, ...] = DEFAULT_LOG_SPACED_CHECKPOINT_STEPS,
    linear_interval: int = 500,
) -> list[int]:
    """Sorted unique steps: the log-spaced list, every ``linear_interval`` steps, and num_steps (final)."""
    steps = {int(step) for step in log_spaced_steps if 0 <= step <= num_steps}
    if linear_interval > 0:
        steps.update(range(0, num_steps + 1, linear_interval))
    steps.add(num_steps)
    return sorted(steps)


def learning_rate_at_step(step: int, config: BoardWalkTrainingConfig) -> float:
    """Linear warmup from 0 over warmup_steps, then cosine decay to the final fraction (or constant)."""
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    if config.learning_rate_schedule == "constant":
        return config.learning_rate
    decay_steps = max(1, config.num_steps - config.warmup_steps)
    progress = min(1.0, (step - config.warmup_steps) / decay_steps)
    final_rate = config.learning_rate * config.final_learning_rate_fraction
    return final_rate + 0.5 * (config.learning_rate - final_rate) * (1.0 + math.cos(math.pi * progress))


# --------------------------------------------------------------------------- datasets

@dataclass
class BoardWalkDatasets:
    """Train / validation / held-out-edge test arrays for one (topology, seed)."""

    vocabulary: BoardVocabulary
    square_labels: np.ndarray
    train_sequences: np.ndarray
    validation_sequences: np.ndarray
    test_sequences: np.ndarray
    test_target_directed_edges: np.ndarray
    test_target_is_seam_crossing: np.ndarray
    metadata: dict
    # Sparse-observation format only (pre-registration 07 DRAFT); all None / "dense" for pre-registration 02.
    sequence_format: str = "dense"
    validation_current_square_tokens: np.ndarray | None = None  # [N, T] square after each token (-1: BOS / padding)
    mid_path_test_sequences: np.ndarray | None = None
    mid_path_test_target_directed_edges: np.ndarray | None = None
    mid_path_test_target_is_seam_crossing: np.ndarray | None = None
    # Distance-supervised experiment only (attach_distance_supervision_to_board_walk_datasets); None otherwise.
    distance_supervision: BoardDistanceSupervision | None = None


def derive_sparse_observation_seeds(seed: int) -> dict[str, int]:
    """Sub-seeds for the sparse-observation format: children 7..11 of SeedSequence(seed).

    Children 0..6 are used by derive_run_seeds / build_train_and_heldout_edge_test_sets, so the node paths, held-out
    edges, labels, initialization and batch order are identical to the dense run with the same seed.
    """
    children = np.random.SeedSequence(seed).spawn(12)
    names = ("train_observation", "validation_observation", "test_observation", "mid_path_test_walks", "mid_path_test_observation")
    return {name: int(children[7 + index].generate_state(1)[0]) for index, name in enumerate(names)}


def build_board_walk_datasets(
    topology: str,
    board_size: int,
    num_train_walks: int,
    walk_length_in_moves: int,
    num_held_out_edges: int,
    num_test_walks_per_held_out_directed_edge: int,
    num_validation_walks: int,
    seed: int,
    seam_edge_fraction: float = 0.5,
    sequence_format: str = "dense",
    observation_probability: float = 1.0,
    mid_path_num_moves_after_held_out_move: int = 1,
) -> BoardWalkDatasets:
    """build_train_and_heldout_edge_test_sets plus fresh validation walks that also avoid held-out edges.

    ``sequence_format="sparse_observation"`` converts the same walks to the sparse-observation format
    (convert_board_walk_datasets_to_sparse_observation); the default "dense" is pre-registration 02's format and
    ignores the other two arguments.
    """
    if sequence_format not in SEQUENCE_FORMAT_CHOICES:
        raise ValueError(f"sequence_format must be one of {SEQUENCE_FORMAT_CHOICES}.")
    if sequence_format == "sparse_observation":
        dense = build_board_walk_datasets(
            topology, board_size, num_train_walks, walk_length_in_moves, num_held_out_edges,
            num_test_walks_per_held_out_directed_edge, num_validation_walks, seed, seam_edge_fraction,
        )
        return convert_board_walk_datasets_to_sparse_observation(
            dense, topology, observation_probability, seed, mid_path_num_moves_after_held_out_move
        )
    run_seeds = derive_run_seeds(seed)
    split = build_train_and_heldout_edge_test_sets(
        topology=topology,
        board_size=board_size,
        num_train_walks=num_train_walks,
        walk_length_in_moves=walk_length_in_moves,
        num_held_out_edges=num_held_out_edges,
        num_test_walks_per_held_out_directed_edge=num_test_walks_per_held_out_directed_edge,
        seed=run_seeds["data"],
        seam_edge_fraction=seam_edge_fraction,
    )
    held_out_edges = [tuple(edge) for edge in split["metadata"]["held_out_undirected_edges"]]
    validation_sequences = generate_random_walk_sequences(
        topology,
        board_size,
        num_validation_walks,
        walk_length_in_moves,
        run_seeds["validation_walks"],
        split["square_labels"],
        held_out_edges_to_directed_edges(held_out_edges),
    )
    metadata = dict(split["metadata"])
    metadata.update(num_validation_walks=num_validation_walks, validation_walk_seed=run_seeds["validation_walks"])
    return BoardWalkDatasets(
        vocabulary=build_board_vocabulary(board_size),
        square_labels=split["square_labels"],
        train_sequences=split["train_sequences"],
        validation_sequences=validation_sequences,
        test_sequences=split["test_sequences"],
        test_target_directed_edges=split["test_target_directed_edges"],
        test_target_is_seam_crossing=split["test_target_is_seam_crossing"],
        metadata=metadata,
    )


def convert_board_walk_datasets_to_sparse_observation(
    dense: BoardWalkDatasets,
    topology: str,
    observation_probability: float,
    seed: int,
    mid_path_num_moves_after_held_out_move: int = 1,
) -> BoardWalkDatasets:
    """Same walks, sparse-observation format (src/data/generate_board_random_walks.py, "sparse-observation format").

    - train / validation walks: every intermediate square shown with probability p.
    - final-move held-out test: the dense test walks (last move = a held-out edge), intermediate squares shown with
      probability p. The scored final square is reached by a run of moves whose LAST move is the held-out edge.
    - mid-path held-out test (secondary): walks that cross the held-out edge at move L - m and make m more seen moves;
      squares s_{L-m}..s_{L-1} are hidden and earlier intermediate squares shown with probability p, so the scored final
      square needs a run of moves that crosses the held-out edge in the middle.
    """
    sparse_seeds = derive_sparse_observation_seeds(seed)
    vocabulary = dense.vocabulary
    metadata = dict(dense.metadata)
    board_size = int(metadata["board_size"])
    num_moves = int(metadata["walk_length_in_moves"])

    def to_sparse(dense_sequences: np.ndarray, observation_seed: int, forced_hidden_squares: slice | None = None):
        shown = sample_square_observation_mask(dense_sequences.shape[0], num_moves, observation_probability, observation_seed)
        if forced_hidden_squares is not None:
            shown[:, forced_hidden_squares] = False
        return convert_dense_walks_to_sparse_observation(dense_sequences, shown, vocabulary)

    train_sequences, _ = to_sparse(dense.train_sequences, sparse_seeds["train_observation"])
    validation_sequences, validation_current_square_tokens = to_sparse(dense.validation_sequences, sparse_seeds["validation_observation"])
    test_sequences, _ = to_sparse(dense.test_sequences, sparse_seeds["test_observation"])

    held_out_edges = [tuple(edge) for edge in metadata["held_out_undirected_edges"]]
    mid_path_dense, mid_path_targets = generate_mid_path_held_out_edge_test_sequences(
        topology, board_size, held_out_edges, int(metadata["num_test_walks_per_held_out_directed_edge"]), num_moves,
        mid_path_num_moves_after_held_out_move, sparse_seeds["mid_path_test_walks"], dense.square_labels,
    )
    held_out_square_index = num_moves - mid_path_num_moves_after_held_out_move  # s_{L-m}: destination of the held-out move
    mid_path_sequences, _ = to_sparse(
        mid_path_dense, sparse_seeds["mid_path_test_observation"], slice(held_out_square_index, num_moves)
    )
    seam_edge_set = set(list_seam_crossing_edges(topology, board_size))
    mid_path_is_seam = np.array([tuple(sorted(map(int, edge))) in seam_edge_set for edge in mid_path_targets], dtype=bool)

    metadata.update(
        sequence_format=(
            "sparse_observation: [BOS, s_0, d_1, (s_1), ..., d_L, s_L]; intermediate squares shown with probability "
            "observation_probability, right-padded with the BOS id to 2L+2"
        ),
        sparse_observation={
            "observation_probability": float(observation_probability),
            "padding_token_id": int(vocabulary.bos_token_id),
            "seeds": sparse_seeds,
            "mid_path_num_moves_after_held_out_move": int(mid_path_num_moves_after_held_out_move),
            "num_mid_path_test_walks": int(mid_path_sequences.shape[0]),
            "mean_shown_squares_per_train_walk": float((train_sequences[:, 1:] < vocabulary.num_node_tokens).sum(axis=1).mean()),
        },
    )
    return BoardWalkDatasets(
        vocabulary=vocabulary,
        square_labels=dense.square_labels,
        train_sequences=train_sequences,
        validation_sequences=validation_sequences,
        test_sequences=test_sequences,
        test_target_directed_edges=dense.test_target_directed_edges,
        test_target_is_seam_crossing=dense.test_target_is_seam_crossing,
        metadata=metadata,
        sequence_format="sparse_observation",
        validation_current_square_tokens=validation_current_square_tokens,
        mid_path_test_sequences=mid_path_sequences,
        mid_path_test_target_directed_edges=mid_path_targets,
        mid_path_test_target_is_seam_crossing=mid_path_is_seam,
    )


def attach_distance_supervision_to_board_walk_datasets(
    datasets: BoardWalkDatasets,
    topology: str,
    seed: int,
    metric: str,
    arm: str,
    **distance_supervision_options,
) -> BoardWalkDatasets:
    """The same datasets object contents (walk arrays untouched, not copied) plus distance supervision.

    The distances, pair classes and query sequences are built from the walk dataset's own held-out edges and square
    labels, so the run stays paired with the walk-only model of the same (topology, seed). ``vocabulary.vocab_size``
    grows by the appended DIST + bin tokens (every existing id is unchanged) and the metadata gains a
    ``distance_supervision`` entry. ``distance_supervision_options`` are passed to build_board_distance_supervision
    (bin_width, num_bins, num_queries_per_step, query_loss_weight, ordinary_held_out_fraction, tolerance).
    """
    if datasets.distance_supervision is not None:
        raise ValueError("These datasets already have distance supervision.")
    board_size = int(datasets.metadata["board_size"])
    supervision = build_board_distance_supervision(
        topology=topology,
        board_size=board_size,
        metric=metric,
        arm=arm,
        held_out_edges=[tuple(edge) for edge in datasets.metadata["held_out_undirected_edges"]],
        square_labels=datasets.square_labels,
        sequence_length=int(datasets.train_sequences.shape[1]),
        seed=seed,
        **distance_supervision_options,
    )
    vocabulary = replace(datasets.vocabulary, vocab_size=supervision.vocabulary.vocab_size)
    metadata = dict(datasets.metadata)
    metadata["vocabulary"] = asdict(vocabulary)
    metadata["distance_supervision"] = supervision.metadata
    return replace(datasets, vocabulary=vocabulary, metadata=metadata, distance_supervision=supervision)


class EpochShuffledBatchSampler:
    """Yields index batches; each epoch is a fresh seeded permutation (no replacement within an epoch)."""

    def __init__(self, num_examples: int, batch_size: int, seed: int):
        if num_examples < 1:
            raise ValueError("Need at least one training example.")
        self.num_examples = num_examples
        self.batch_size = batch_size
        self._rng = np.random.default_rng(seed)
        self._order = self._rng.permutation(num_examples)
        self._cursor = 0

    def next_batch_indices(self) -> np.ndarray:
        chunks, needed = [], self.batch_size
        while needed > 0:
            if self._cursor == self.num_examples:
                self._order, self._cursor = self._rng.permutation(self.num_examples), 0
            take = min(needed, self.num_examples - self._cursor)
            chunks.append(self._order[self._cursor : self._cursor + take])
            self._cursor += take
            needed -= take
        return np.concatenate(chunks)


# --------------------------------------------------------------------------- losses

def destination_node_target_mask(sequences: torch.Tensor, num_node_tokens: int) -> torch.Tensor:
    """Bool [batch, seq-1]: True where input token t is a direction token and target t+1 is a node token."""
    inputs, targets = sequences[:, :-1], sequences[:, 1:]
    input_is_direction = (inputs >= num_node_tokens) & (inputs < num_node_tokens + len(DIRECTIONS))
    return input_is_direction & (targets < num_node_tokens)


def compute_next_token_losses(
    logits: torch.Tensor, sequences: torch.Tensor, num_node_tokens: int, padding_token_id: int | None = None
) -> dict[str, torch.Tensor]:
    """Mean cross-entropy over destination-node positions and over all positions.

    ``logits`` [batch, seq-1, vocab] are the model outputs for ``sequences[:, :-1]``. With ``padding_token_id``
    (sparse-observation format: right padding with the BOS id), targets equal to it are left out of the all-token
    loss; BOS never occurs as a real target (it is only at position 0). The default None is pre-registration 02's
    computation, unchanged.
    """
    targets = sequences[:, 1:]
    per_position = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), reduction="none")
    per_position = per_position.reshape(targets.shape)
    mask = destination_node_target_mask(sequences, num_node_tokens)
    if not bool(mask.any()):
        raise ValueError("No destination-node target positions in this batch.")
    if padding_token_id is None:
        all_token_loss = per_position.mean()
    else:
        real_target = targets != padding_token_id
        all_token_loss = (per_position * real_target).sum() / real_target.sum()
    return {
        "destination_node_loss": (per_position * mask).sum() / mask.sum(),
        "all_token_loss": all_token_loss,
    }


def build_adamw_optimizer(model: torch.nn.Module, config: BoardWalkTrainingConfig) -> torch.optim.AdamW:
    """AdamW; weight decay on weight matrices / embeddings (names *.W_*), none on biases and LayerNorm."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (decay if name.split(".")[-1].startswith("W_") else no_decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config.learning_rate,
        betas=tuple(config.adam_betas),
    )


# --------------------------------------------------------------------------- evaluation

@torch.no_grad()
def _batched_logits(model: HookedTransformer, sequences: np.ndarray, batch_size: int) -> torch.Tensor:
    """Logits [num_sequences, seq-1, vocab] on CPU (float32) for inputs sequences[:, :-1]."""
    device = model.cfg.device
    outputs = []
    for start in range(0, sequences.shape[0], batch_size):
        tokens = torch.from_numpy(sequences[start : start + batch_size, :-1]).to(device)
        outputs.append(model(tokens).float().cpu())
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def evaluate_board_walk_model(model: HookedTransformer, datasets: BoardWalkDatasets, batch_size: int = 512) -> dict:
    """Validation (seen-edge) and held-out-edge metrics for the current weights; see module docstring."""
    was_training = model.training
    model.eval()
    num_node_tokens = datasets.vocabulary.num_node_tokens
    record: dict = {}

    validation_tokens = torch.from_numpy(datasets.validation_sequences)
    validation_logits = _batched_logits(model, datasets.validation_sequences, batch_size)
    losses = compute_next_token_losses(validation_logits, validation_tokens, num_node_tokens)
    mask = destination_node_target_mask(validation_tokens, num_node_tokens)
    targets = validation_tokens[:, 1:]
    correct = validation_logits.argmax(dim=-1) == targets
    correct_probability = validation_logits.softmax(dim=-1).gather(-1, targets[..., None])[..., 0]
    record.update(
        validation_destination_accuracy=float(correct[mask].float().mean()),
        validation_destination_loss=float(losses["destination_node_loss"].detach()),
        validation_all_token_loss=float(losses["all_token_loss"].detach()),
        validation_destination_mean_correct_probability=float(correct_probability[mask].mean()),
        validation_num_destination_predictions=int(mask.sum()),
    )

    if datasets.test_sequences.shape[0] > 0:
        test_tokens = torch.from_numpy(datasets.test_sequences)
        final_logits = _batched_logits(model, datasets.test_sequences, batch_size)[:, -1, :]
        final_targets = test_tokens[:, -1]
        final_correct = (final_logits.argmax(dim=-1) == final_targets).numpy()
        final_probability = final_logits.softmax(dim=-1).gather(-1, final_targets[:, None])[:, 0].numpy()
        is_seam = datasets.test_target_is_seam_crossing.astype(bool)

        def subset_metrics(selection: np.ndarray) -> tuple[float | None, float | None, int]:
            if not selection.any():
                return None, None, 0
            return float(final_correct[selection].mean()), float(final_probability[selection].mean()), int(selection.sum())

        overall = subset_metrics(np.ones_like(is_seam))
        seam = subset_metrics(is_seam)
        non_seam = subset_metrics(~is_seam)
        per_edge = {}
        for source, destination in sorted({tuple(map(int, edge)) for edge in datasets.test_target_directed_edges}):
            selection = (datasets.test_target_directed_edges[:, 0] == source) & (datasets.test_target_directed_edges[:, 1] == destination)
            per_edge[f"{source}->{destination}"] = float(final_correct[selection].mean())
        record.update(
            held_out_edge_accuracy=overall[0],
            held_out_edge_mean_correct_probability=overall[1],
            held_out_edge_num_walks=overall[2],
            held_out_seam_edge_accuracy=seam[0],
            held_out_seam_edge_mean_correct_probability=seam[1],
            held_out_seam_edge_num_walks=seam[2],
            held_out_non_seam_edge_accuracy=non_seam[0],
            held_out_non_seam_edge_mean_correct_probability=non_seam[1],
            held_out_non_seam_edge_num_walks=non_seam[2],
            held_out_edge_accuracy_by_directed_edge=per_edge,
        )
    if was_training:
        model.train()
    return record


# Bins of "moves since the last shown square" (run length of direction tokens before a scored square).
MOVES_SINCE_LAST_SHOWN_SQUARE_BINS: tuple[tuple[int, int | None], ...] = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 7), (8, 15), (16, None))


def _bin_label(low: int, high: int | None) -> str:
    return str(low) if high == low else (f"{low}+" if high is None else f"{low}-{high}")


def _accuracy_by_moves_since_last_shown_square(correct: np.ndarray, moves: np.ndarray) -> dict[str, dict]:
    """{bin label: {"accuracy", "num_predictions"}} over the scored predictions (empty bins omitted)."""
    result = {}
    for low, high in MOVES_SINCE_LAST_SHOWN_SQUARE_BINS:
        selection = (moves >= low) & ((moves <= high) if high is not None else True)
        if selection.any():
            result[_bin_label(low, high)] = {"accuracy": float(correct[selection].mean()), "num_predictions": int(selection.sum())}
    return result


def _final_square_test_metrics(
    model: HookedTransformer,
    sequences: np.ndarray,
    target_directed_edges: np.ndarray,
    is_seam: np.ndarray,
    vocabulary: BoardVocabulary,
    batch_size: int,
    infix: str,
) -> dict:
    """Held-out test metrics at each walk's final (always shown) square, for right-padded sparse sequences.

    Keys mirror evaluate_board_walk_model's held_out_* keys with ``infix`` after "held_out_" ("" for the final-move
    test, "mid_path_" for the mid-path test), so held_out_edge_inference can read either.
    """
    final_positions = final_square_positions(sequences, vocabulary)
    logits = _batched_logits(model, sequences, batch_size)
    rows = np.arange(sequences.shape[0])
    final_logits = logits[rows, final_positions - 1]  # logits at t predict token t + 1
    final_targets = torch.from_numpy(sequences[rows, final_positions])
    final_correct = (final_logits.argmax(dim=-1) == final_targets).numpy()
    final_probability = final_logits.softmax(dim=-1).gather(-1, final_targets[:, None])[:, 0].numpy()
    moves = count_consecutive_direction_tokens(sequences, vocabulary)[rows, final_positions - 1]
    is_seam = is_seam.astype(bool)

    def subset_metrics(selection: np.ndarray) -> tuple[float | None, float | None, int]:
        if not selection.any():
            return None, None, 0
        return float(final_correct[selection].mean()), float(final_probability[selection].mean()), int(selection.sum())

    per_edge, per_edge_run_length_1 = {}, {}
    for source, destination in sorted({tuple(map(int, edge)) for edge in target_directed_edges}):
        selection = (target_directed_edges[:, 0] == source) & (target_directed_edges[:, 1] == destination)
        per_edge[f"{source}->{destination}"] = float(final_correct[selection].mean())
        single_move = selection & (moves == 1)  # the scored step is exactly pre-registration 02's test step
        per_edge_run_length_1[f"{source}->{destination}"] = [int(final_correct[single_move].sum()), int(single_move.sum())]
    record = {}
    for class_infix, selection in (("", np.ones_like(is_seam)), ("seam_", is_seam), ("non_seam_", ~is_seam)):
        accuracy, probability, count = subset_metrics(selection)
        record[f"held_out_{infix}{class_infix}edge_accuracy"] = accuracy
        record[f"held_out_{infix}{class_infix}edge_mean_correct_probability"] = probability
        record[f"held_out_{infix}{class_infix}edge_num_walks"] = count
    record[f"held_out_{infix}edge_accuracy_by_directed_edge"] = per_edge
    record[f"held_out_{infix}edge_run_length_1_correct_and_total_by_directed_edge"] = per_edge_run_length_1
    record[f"held_out_{infix}edge_accuracy_by_moves_since_last_shown_square"] = _accuracy_by_moves_since_last_shown_square(final_correct, moves)
    return record


@torch.no_grad()
def evaluate_sparse_observation_board_walk_model(model: HookedTransformer, datasets: BoardWalkDatasets, batch_size: int = 512) -> dict:
    """evaluate_board_walk_model for the sparse-observation format (pre-registration 07 DRAFT).

    validation_destination_*   every shown square after a direction token in the validation walks (seen edges only);
                               also split by moves since the last shown square (1 = an ordinary single move).
    held_out_*                 final-move test: the final square, reached by a run whose last move is a held-out edge.
    held_out_mid_path_*        mid-path test: the final square, reached by a run that crosses a held-out edge earlier.
    The same key names as the dense evaluation are used where the quantity is the same.
    """
    was_training = model.training
    model.eval()
    vocabulary = datasets.vocabulary
    num_node_tokens = vocabulary.num_node_tokens
    validation_tokens = torch.from_numpy(datasets.validation_sequences)
    validation_logits = _batched_logits(model, datasets.validation_sequences, batch_size)
    losses = compute_next_token_losses(validation_logits, validation_tokens, num_node_tokens, padding_token_id=vocabulary.bos_token_id)
    mask = destination_node_target_mask(validation_tokens, num_node_tokens)
    targets = validation_tokens[:, 1:]
    correct = validation_logits.argmax(dim=-1) == targets
    correct_probability = validation_logits.softmax(dim=-1).gather(-1, targets[..., None])[..., 0]
    moves = count_consecutive_direction_tokens(datasets.validation_sequences[:, :-1], vocabulary)
    mask_numpy = mask.numpy()
    record: dict = {
        "validation_destination_accuracy": float(correct[mask].float().mean()),
        "validation_destination_loss": float(losses["destination_node_loss"].detach()),
        "validation_all_token_loss": float(losses["all_token_loss"].detach()),
        "validation_destination_mean_correct_probability": float(correct_probability[mask].mean()),
        "validation_num_destination_predictions": int(mask.sum()),
        "validation_destination_accuracy_by_moves_since_last_shown_square": _accuracy_by_moves_since_last_shown_square(
            correct.numpy()[mask_numpy], moves[mask_numpy]
        ),
    }
    if datasets.test_sequences.shape[0] > 0:
        record.update(_final_square_test_metrics(
            model, datasets.test_sequences, datasets.test_target_directed_edges, datasets.test_target_is_seam_crossing,
            vocabulary, batch_size, infix="",
        ))
    if datasets.mid_path_test_sequences is not None and datasets.mid_path_test_sequences.shape[0] > 0:
        record.update(_final_square_test_metrics(
            model, datasets.mid_path_test_sequences, datasets.mid_path_test_target_directed_edges,
            datasets.mid_path_test_target_is_seam_crossing, vocabulary, batch_size, infix="mid_path_",
        ))
    if was_training:
        model.train()
    return record


# --------------------------------------------------------------------------- checkpoints

def checkpoint_path_for_step(checkpoint_directory: Path, step: int) -> Path:
    return checkpoint_directory / f"step_{step:06d}.pt"


def save_board_walk_checkpoint(
    model: HookedTransformer, architecture: BoardWalkTransformerArchitecture, step: int, path: Path
) -> None:
    """Save {'step', 'architecture', 'model_state_dict'} (tensors on CPU)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    torch.save({"step": int(step), "architecture": architecture.to_dict(), "model_state_dict": state_dict}, path)


def load_board_walk_checkpoint(path: Path, device: str = "cpu") -> tuple[HookedTransformer, int]:
    """Rebuild the model from a checkpoint written by save_board_walk_checkpoint; returns (model, step)."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    architecture = BoardWalkTransformerArchitecture(**payload["architecture"])
    model = build_board_walk_transformer_from_architecture(architecture, seed=0, device="cpu")
    model.load_state_dict(payload["model_state_dict"])
    if device != "cpu":
        model.cfg.device = device
        model = model.to(device, print_details=False)
    model.eval()
    return model, int(payload["step"])


# --------------------------------------------------------------------------- training loop

@dataclass
class BoardWalkTrainingResult:
    checkpoint_steps: list[int]
    checkpoint_paths: dict[int, str]
    evaluation_records: list[dict]
    training_log_records: list[dict]
    first_step_losses: dict[str, float]
    runtime_seconds: float
    extra: dict = field(default_factory=dict)


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def train_board_walk_transformer(
    model: HookedTransformer,
    architecture: BoardWalkTransformerArchitecture,
    datasets: BoardWalkDatasets,
    config: BoardWalkTrainingConfig,
    output_directory: Path,
    on_checkpoint: Callable[[int], None] | None = None,
) -> BoardWalkTrainingResult:
    """Train with AdamW; save checkpoints + one evaluation record per checkpoint.

    Writes ``checkpoints/step_XXXXXX.pt``, ``evaluation_records.jsonl`` and ``training_log.jsonl``
    (batch losses every ``training_log_interval`` steps, always including step 0) under
    ``output_directory``. Existing JSONL files there are overwritten. ``on_checkpoint(step)``, if given, is called
    after each checkpoint's weights and evaluation record are written (e.g. to commit a Modal Volume).
    """
    started = time.time()
    output_directory = Path(output_directory)
    checkpoint_directory = output_directory / "checkpoints"
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    evaluation_path = output_directory / "evaluation_records.jsonl"
    training_log_path = output_directory / "training_log.jsonl"
    for path in (evaluation_path, training_log_path):
        path.write_text("")

    device = model.cfg.device
    num_node_tokens = datasets.vocabulary.num_node_tokens
    checkpoint_steps = build_checkpoint_schedule(
        config.num_steps, tuple(config.log_spaced_checkpoint_steps), config.linear_checkpoint_interval
    )
    checkpoint_step_set = set(checkpoint_steps)
    # Sparse-observation format (pre-registration 07 DRAFT): its own evaluation, and padding left out of the logged
    # all-token loss. The dense format (pre-registration 02) uses exactly the original calls.
    is_dense = datasets.sequence_format == "dense"
    evaluate = evaluate_board_walk_model if is_dense else evaluate_sparse_observation_board_walk_model
    padding_token_id = None if is_dense else datasets.vocabulary.bos_token_id
    optimizer = build_adamw_optimizer(model, config)
    sampler = EpochShuffledBatchSampler(datasets.train_sequences.shape[0], config.batch_size, config.batch_order_seed)
    # Distance supervision (optional): its own sampler and seed stream; the walk sampler above is not touched.
    distance = datasets.distance_supervision
    query_sampler = None if distance is None else DistanceQuerySampler(
        distance.trained_query_sequences.shape[0], distance.num_queries_per_step, distance.seeds["query_sampling"]
    )

    checkpoint_paths: dict[int, str] = {}
    evaluation_records: list[dict] = []
    training_log_records: list[dict] = []
    first_step_losses: dict[str, float] = {}
    model.train()
    for step in range(config.num_steps + 1):
        if step in checkpoint_step_set:
            path = checkpoint_path_for_step(checkpoint_directory, step)
            save_board_walk_checkpoint(model, architecture, step, path)
            checkpoint_paths[step] = str(path.relative_to(output_directory))
            record = {"step": step, "elapsed_seconds": time.time() - started}
            record.update(evaluate(model, datasets, config.evaluation_batch_size))
            if distance is not None:
                record.update(evaluate_and_save_distance_predictions(
                    model, distance, output_directory, step, config.evaluation_batch_size
                ))
            record["checkpoint_path"] = checkpoint_paths[step]
            evaluation_records.append(record)
            _append_jsonl(evaluation_path, record)
            if on_checkpoint is not None:
                on_checkpoint(step)
        if step == config.num_steps:
            break

        learning_rate = learning_rate_at_step(step, config)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        batch_tokens = torch.from_numpy(datasets.train_sequences[sampler.next_batch_indices()]).to(device)
        if distance is None:
            logits = model(batch_tokens[:, :-1])
            losses = compute_next_token_losses(logits, batch_tokens, num_node_tokens, padding_token_id=padding_token_id)
            loss = losses["destination_node_loss" if config.loss_target_positions == "destination_nodes" else "all_token_loss"]
        else:  # the same walk batch + this step's queries in one forward pass; walk losses over the walk rows only
            query_tokens = torch.from_numpy(distance.trained_query_sequences[query_sampler.next_batch_indices()]).to(device)
            logits = model(torch.cat([batch_tokens, query_tokens], dim=0)[:, :-1])
            num_walks = batch_tokens.shape[0]
            losses = compute_next_token_losses(logits[:num_walks], batch_tokens, num_node_tokens, padding_token_id=padding_token_id)
            walk_loss = losses["destination_node_loss" if config.loss_target_positions == "destination_nodes" else "all_token_loss"]
            losses["distance_query_loss"] = compute_distance_query_loss(logits[num_walks:], query_tokens, distance.vocabulary.dist_token_id)
            loss = walk_loss + distance.query_loss_weight * losses["distance_query_loss"]
            losses["total_loss"] = loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = (
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            if config.gradient_clip_norm is not None
            else torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None))
        )
        optimizer.step()

        if step == 0:
            first_step_losses = {name: float(value.detach()) for name, value in losses.items()}
        if step % config.training_log_interval == 0 or step == config.num_steps - 1:
            log_record = {
                "step": step,
                "learning_rate": learning_rate,
                "batch_destination_node_loss": float(losses["destination_node_loss"].detach()),
                "batch_all_token_loss": float(losses["all_token_loss"].detach()),
                "gradient_norm_before_clipping": float(gradient_norm),
            }
            if distance is not None:
                log_record["batch_distance_query_loss"] = float(losses["distance_query_loss"].detach())
                log_record["batch_total_loss"] = float(losses["total_loss"].detach())
            training_log_records.append(log_record)
            _append_jsonl(training_log_path, log_record)

    return BoardWalkTrainingResult(
        checkpoint_steps=checkpoint_steps,
        checkpoint_paths=checkpoint_paths,
        evaluation_records=evaluation_records,
        training_log_records=training_log_records,
        first_step_losses=first_step_losses,
        runtime_seconds=time.time() - started,
        extra={"training_config": asdict(config)},
    )
