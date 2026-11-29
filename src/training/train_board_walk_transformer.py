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

Checkpoint at step s = weights after s optimizer updates (step 0 = initialization).
Everything is deterministic given the seeds (on CPU; MPS/CUDA kernels may differ in the last bits).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformer_lens import HookedTransformer

from src.data.board_topologies import DIRECTIONS
from src.data.generate_board_random_walks import (
    BoardVocabulary,
    build_board_vocabulary,
    build_train_and_heldout_edge_test_sets,
    generate_random_walk_sequences,
    held_out_edges_to_directed_edges,
)
from src.models.build_board_walk_transformer import (
    BoardWalkTransformerArchitecture,
    build_board_walk_transformer_from_architecture,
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
) -> BoardWalkDatasets:
    """build_train_and_heldout_edge_test_sets plus fresh validation walks that also avoid held-out edges."""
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


def compute_next_token_losses(logits: torch.Tensor, sequences: torch.Tensor, num_node_tokens: int) -> dict[str, torch.Tensor]:
    """Mean cross-entropy over destination-node positions and over all positions.

    ``logits`` [batch, seq-1, vocab] are the model outputs for ``sequences[:, :-1]``.
    """
    targets = sequences[:, 1:]
    per_position = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), reduction="none")
    per_position = per_position.reshape(targets.shape)
    mask = destination_node_target_mask(sequences, num_node_tokens)
    if not bool(mask.any()):
        raise ValueError("No destination-node target positions in this batch.")
    return {
        "destination_node_loss": (per_position * mask).sum() / mask.sum(),
        "all_token_loss": per_position.mean(),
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
) -> BoardWalkTrainingResult:
    """Train with AdamW; save checkpoints + one evaluation record per checkpoint.

    Writes ``checkpoints/step_XXXXXX.pt``, ``evaluation_records.jsonl`` and ``training_log.jsonl``
    (batch losses every ``training_log_interval`` steps, always including step 0) under
    ``output_directory``. Existing JSONL files there are overwritten.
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
    optimizer = build_adamw_optimizer(model, config)
    sampler = EpochShuffledBatchSampler(datasets.train_sequences.shape[0], config.batch_size, config.batch_order_seed)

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
            record.update(evaluate_board_walk_model(model, datasets, config.evaluation_batch_size))
            record["checkpoint_path"] = checkpoint_paths[step]
            evaluation_records.append(record)
            _append_jsonl(evaluation_path, record)
        if step == config.num_steps:
            break

        learning_rate = learning_rate_at_step(step, config)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        batch_tokens = torch.from_numpy(datasets.train_sequences[sampler.next_batch_indices()]).to(device)
        logits = model(batch_tokens[:, :-1])
        losses = compute_next_token_losses(logits, batch_tokens, num_node_tokens)
        loss = losses["destination_node_loss" if config.loss_target_positions == "destination_nodes" else "all_token_loss"]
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
