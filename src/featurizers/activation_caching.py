"""Activations for featurizer training and analysis (pre-registration 03, section 2).

GPT-2 (site L7 = ``blocks.6.hook_resid_post`` = ``blocks.7.hook_resid_pre``; pre-registration 01, Amendment 6)
- Text: OpenWebText (``Skylion007/openwebtext``, streamed with ``datasets``), the corpus of the public
  ``gpt2-small-res-jb`` SAEs. If it cannot be opened (offline), WikiText-103, then WikiText-2 (cached locally
  by the gate). The source actually used is returned and must be recorded with every fit.
- Sequences of ``context_length`` = 128 tokens: ``<|endoftext|>`` (BOS) + 127 text tokens, documents joined with
  ``<|endoftext|>``. The BOS position is excluded from the activations (its residual norm is an outlier).
  The held-out sequences come from the FIRST documents and the training sequences from the following ones;
  the leftover tokens of the last document of each set are dropped, so the two sets share no document.
- Models: the base model and every gate checkpoint go through the single loading path of
  src/models/load_gpt2_into_transformer_lens.py (``load_gate_checkpoint_hooked_transformer``).
- Long runs (30M tokens = 92 GB of fp32 activations) use ``Gpt2ActivationStream``: GPT-2 is run on the fly on
  a buffer of sequences, the buffer is shuffled with a seeded generator, and batches are served from it.

Board models (pre-registration 02)
- Checkpoints ``step_XXXXXX.pt`` from src/training/train_board_walk_transformer.py (``load_board_walk_checkpoint``).
- Training activations: residual activations at every position >= 1 (BOS excluded) of FRESH random walks on the
  model's training graph (held-out edges excluded), from a seed stream separate from every pre-registration 02
  stream. A disjoint set of fresh walks is the held-out set.
- Manifold points: node representations from the pre-registration 02 validation walks (mean over the
  positions where the square is the current token), computed per occurrence so codes can be averaged.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from src.analysis.extract_concept_token_activations import extract_concept_activations_by_value
from src.data.calendar_prompt_templates import CONCEPT_CONTEXT_TEMPLATES, CONCEPT_NAMES
from src.data.generate_board_random_walks import (
    generate_random_walk_sequences,
    held_out_edges_to_directed_edges,
    invert_square_labels,
)

GPT2_FEATURIZER_SITE = "blocks.6.hook_resid_post"  # L7 (pre-registration 01, Amendment 6)
DEFAULT_CONTEXT_LENGTH = 128
TEXT_SOURCES: dict[str, dict] = {
    "openwebtext": {"path": "Skylion007/openwebtext", "name": None, "split": "train"},
    "wikitext103": {"path": "Salesforce/wikitext", "name": "wikitext-103-raw-v1", "split": "train"},
    "wikitext2": {"path": "Salesforce/wikitext", "name": "wikitext-2-raw-v1", "split": "train"},
}
DEFAULT_TEXT_SOURCE_ORDER = ("openwebtext", "wikitext103", "wikitext2")
BOARD_FEATURIZER_WALK_STREAM = 20261130  # SeedSequence entropy tag: disjoint from pre-registration 02 streams


# --------------------------------------------------------------------------- text

def iterate_text_documents(source: str) -> Iterator[str]:
    """Non-empty documents (OpenWebText) or lines (WikiText) of ``source``, streamed, in the dataset's order."""
    from datasets import load_dataset

    spec = TEXT_SOURCES[source]
    dataset = load_dataset(spec["path"], spec["name"], split=spec["split"], streaming=True)
    for row in dataset:
        text = row["text"]
        if text and text.strip():
            yield text


def open_text_documents_with_fallback(source_order=DEFAULT_TEXT_SOURCE_ORDER) -> tuple[Iterator[str], str, dict]:
    """(document iterator, source used, {source: error}) trying ``source_order`` in turn."""
    errors = {}
    for source in source_order:
        try:
            iterator = iterate_text_documents(source)
            first = next(iterator)
            return itertools.chain([first], iterator), source, errors
        except Exception as error:  # noqa: BLE001 (network / offline / missing dataset: try the next source)
            errors[source] = f"{type(error).__name__}: {error}"
    raise RuntimeError(f"no text source could be opened: {errors}")


def take_token_sequences(documents: Iterator[str], tokenizer, num_sequences: int, context_length: int = DEFAULT_CONTEXT_LENGTH) -> np.ndarray:
    """[num_sequences, context_length] int32: BOS + (context_length - 1) tokens of the concatenated documents.

    Consumes whole documents; the unused tail of the last one is dropped (so a second call starts on a fresh
    document).
    """
    body = context_length - 1
    eos = tokenizer.eos_token_id
    needed = num_sequences * body
    stream: list[int] = []
    while len(stream) < needed:
        stream.extend(tokenizer.encode(next(documents)) + [eos])
    tokens = np.asarray(stream[:needed], dtype=np.int32).reshape(num_sequences, body)
    bos = np.full((num_sequences, 1), tokenizer.bos_token_id, dtype=np.int32)
    return np.concatenate([bos, tokens], axis=1)


def build_gpt2_token_sets(
    tokenizer,
    num_train_tokens: int,
    num_heldout_tokens: int,
    context_length: int = DEFAULT_CONTEXT_LENGTH,
    source_order=DEFAULT_TEXT_SOURCE_ORDER,
) -> dict:
    """{'heldout', 'train'}: token arrays whose activation counts (BOS excluded) are >= the requested tokens."""
    documents, source_used, errors = open_text_documents_with_fallback(source_order)
    per_sequence = context_length - 1
    heldout = take_token_sequences(documents, tokenizer, -(-num_heldout_tokens // per_sequence), context_length)
    train = take_token_sequences(documents, tokenizer, -(-num_train_tokens // per_sequence), context_length)
    return {"heldout": heldout, "train": train, "source_used": source_used, "source_errors": errors,
            "context_length": context_length, "bos_position_excluded": True}


# --------------------------------------------------------------------------- GPT-2 models and activations

def load_gpt2_for_featurizers(checkpoint_directory: str | Path | None = None, device: str = "cpu"):
    """Base GPT-2 (None) or a gate checkpoint dir ``checkpoint_weights/step<NNNNN>/``, via the single loading path."""
    from src.models.load_gpt2_into_transformer_lens import (
        load_base_gpt2_hooked_transformer,
        load_gate_checkpoint_hooked_transformer,
    )

    if checkpoint_directory is None:
        return load_base_gpt2_hooked_transformer(device=device)
    return load_gate_checkpoint_hooked_transformer(checkpoint_directory, device=device)


def _stop_layer_for_site(site: str) -> int:
    parts = site.split(".")
    layer = int(parts[1])
    return layer + 1 if parts[2] == "hook_resid_post" else layer


@torch.no_grad()
def cache_gpt2_residual_activations(
    model,
    token_sequences: np.ndarray,
    site: str = GPT2_FEATURIZER_SITE,
    batch_size: int = 64,
    exclude_bos_position: bool = True,
    output_device: str = "cpu",
) -> torch.Tensor:
    """[num_sequences * (context - 1), d_model] float32 residual activations at ``site`` (BOS excluded)."""
    first = 1 if exclude_bos_position else 0
    stop_at_layer = _stop_layer_for_site(site)
    chunks = []
    for start in range(0, len(token_sequences), batch_size):
        tokens = torch.as_tensor(np.asarray(token_sequences[start : start + batch_size], dtype=np.int64), device=model.cfg.device)
        _, cache = model.run_with_cache(tokens, names_filter=lambda name: name == site, stop_at_layer=stop_at_layer)
        chunks.append(cache[site][:, first:, :].reshape(-1, model.cfg.d_model).float().to(output_device))
    return torch.cat(chunks, dim=0)


class Gpt2ActivationStream:
    """Activation source for ``train_featurizer`` that runs GPT-2 on the fly (for token counts beyond memory).

    Sequences are visited in a seeded epoch-permuted order, ``buffer_sequences`` at a time; each buffer's
    activations are shuffled with the same seeded generator and served in batches. Deterministic given the seed
    (up to GPU kernel nondeterminism).
    """

    def __init__(self, model, token_sequences: np.ndarray, seed: int, site: str = GPT2_FEATURIZER_SITE,
                 buffer_sequences: int = 4096, forward_batch_size: int = 64):
        self.model = model
        self.token_sequences = token_sequences
        self.site = site
        self.input_dimension = int(model.cfg.d_model)
        self.buffer_sequences = int(buffer_sequences)
        self.forward_batch_size = int(forward_batch_size)
        self._generator = torch.Generator().manual_seed(int(seed))
        self._sequence_order = torch.randperm(len(token_sequences), generator=self._generator)
        self._sequence_cursor = 0
        self._buffer = None
        self._cursor = 0

    def _next_sequence_indices(self) -> np.ndarray:
        chunks, needed = [], min(self.buffer_sequences, len(self.token_sequences))
        while needed > 0:
            if self._sequence_cursor == len(self.token_sequences):
                self._sequence_order = torch.randperm(len(self.token_sequences), generator=self._generator)
                self._sequence_cursor = 0
            take = min(needed, len(self.token_sequences) - self._sequence_cursor)
            chunks.append(self._sequence_order[self._sequence_cursor : self._sequence_cursor + take])
            self._sequence_cursor += take
            needed -= take
        return torch.cat(chunks).numpy()

    def _refill(self) -> None:
        indices = self._next_sequence_indices()
        activations = cache_gpt2_residual_activations(
            self.model, self.token_sequences[indices], self.site, self.forward_batch_size, output_device=self.model.cfg.device
        )
        order = torch.randperm(activations.shape[0], generator=self._generator).to(activations.device)
        self._buffer, self._cursor = activations[order], 0

    def next_batch(self, batch_size: int) -> torch.Tensor:
        pieces, needed = [], int(batch_size)
        while needed > 0:
            if self._buffer is None or self._cursor == self._buffer.shape[0]:
                self._refill()
            take = min(needed, self._buffer.shape[0] - self._cursor)
            pieces.append(self._buffer[self._cursor : self._cursor + take])
            self._cursor += take
            needed -= take
        return torch.cat(pieces, dim=0)

    def normalizer_sample(self, num_rows: int) -> torch.Tensor:
        per_sequence = self.token_sequences.shape[1] - 1
        num_sequences = min(len(self.token_sequences), -(-num_rows // per_sequence))
        return cache_gpt2_residual_activations(self.model, self.token_sequences[:num_sequences], self.site,
                                               self.forward_batch_size)[:num_rows]


def cache_calendar_concept_activations(model, site: str = GPT2_FEATURIZER_SITE) -> dict[str, np.ndarray]:
    """{'months': [12, 24, d], 'days_of_week': [7, 24, d]} at the concept token, all 24 Step-0 templates."""
    return {
        concept: extract_concept_activations_by_value(model, CONCEPT_NAMES[concept], CONCEPT_CONTEXT_TEMPLATES[concept], [site])[site]
        for concept in ("months", "days_of_week")
    }


# --------------------------------------------------------------------------- board models

@torch.no_grad()
def cache_board_residual_activations(
    model, sequences: np.ndarray, sites: list[str], batch_size: int = 256, first_position_to_include: int = 1
) -> dict[str, torch.Tensor]:
    """{site: [num_walks * (seq_len - first_position_to_include), d_model]} float32 on the CPU (BOS excluded)."""
    site_set = set(sites)
    chunks: dict[str, list[torch.Tensor]] = {site: [] for site in sites}
    was_training = model.training
    model.eval()
    for start in range(0, len(sequences), batch_size):
        tokens = torch.as_tensor(np.asarray(sequences[start : start + batch_size], dtype=np.int64), device=model.cfg.device)
        _, cache = model.run_with_cache(tokens, names_filter=lambda name: name in site_set)
        for site in sites:
            chunks[site].append(cache[site][:, first_position_to_include:, :].reshape(-1, model.cfg.d_model).float().cpu())
    model.train(was_training)
    return {site: torch.cat(values, dim=0) for site, values in chunks.items()}


@torch.no_grad()
def collect_board_node_occurrence_activations(
    model, sequences: np.ndarray, square_labels: np.ndarray, board_size: int, site: str,
    batch_size: int = 256, first_position_to_include: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """(activations [num_occurrences, d], node_index [num_occurrences]) at every position whose current token is a
    square (positions >= first_position_to_include). Group means equal ``extract_node_token_representations``."""
    num_nodes = board_size * board_size
    node_index_of_token = invert_square_labels(np.asarray(square_labels))
    activations, node_indices = [], []
    was_training = model.training
    model.eval()
    for start in range(0, len(sequences), batch_size):
        batch = np.asarray(sequences[start : start + batch_size], dtype=np.int64)
        positions = np.arange(batch.shape[1])[None, :]
        is_node = (batch < num_nodes) & (positions >= first_position_to_include)
        _, cache = model.run_with_cache(torch.as_tensor(batch, device=model.cfg.device), names_filter=lambda name: name == site)
        mask = torch.as_tensor(is_node, device=model.cfg.device)
        activations.append(cache[site][mask].float().cpu().numpy())
        node_indices.append(node_index_of_token[batch[is_node]])
    model.train(was_training)
    return np.concatenate(activations, axis=0), np.concatenate(node_indices, axis=0)


def build_board_featurizer_walks(
    topology: str, board_size: int, walk_length_in_moves: int, square_labels: np.ndarray,
    held_out_undirected_edges, num_train_walks: int, num_heldout_walks: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fresh (train, held-out) walks on the model's training graph, from a stream disjoint from pre-registration 02."""
    train_seed, heldout_seed = (
        int(child.generate_state(1)[0])
        for child in np.random.SeedSequence([BOARD_FEATURIZER_WALK_STREAM, int(seed)]).spawn(2)
    )
    excluded = held_out_edges_to_directed_edges([tuple(edge) for edge in held_out_undirected_edges])
    train = generate_random_walk_sequences(topology, board_size, num_train_walks, walk_length_in_moves, train_seed, square_labels, excluded)
    heldout = generate_random_walk_sequences(topology, board_size, num_heldout_walks, walk_length_in_moves, heldout_seed, square_labels, excluded)
    return train, heldout
