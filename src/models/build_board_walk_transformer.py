"""Small decoder-only TransformerLens model trained from scratch on board random-walk sequences.

Architecture: token + learned absolute position embeddings, ``n_layers`` pre-LN blocks (causal
attention + GELU MLP), final LN, untied unembedding. No dropout (HookedTransformer has none), so
the forward pass is deterministic given the weights.

Initialization is seed-deterministic and device-independent: weights are always drawn on the CPU
inside a forked torch RNG (the global RNG state is left untouched), then moved to ``device``.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig


@dataclass(frozen=True)
class BoardWalkTransformerArchitecture:
    """Hyperparameters that define the model (stored in checkpoints / summaries)."""

    vocab_size: int
    n_ctx: int
    n_layers: int = 2
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512

    def to_dict(self) -> dict:
        return asdict(self)


def build_board_walk_transformer_config(architecture: BoardWalkTransformerArchitecture, device: str = "cpu") -> HookedTransformerConfig:
    """HookedTransformerConfig: gelu, LayerNorm, causal attention, standard positional embeddings."""
    if architecture.d_model % architecture.n_heads != 0:
        raise ValueError(f"d_model ({architecture.d_model}) must be divisible by n_heads ({architecture.n_heads}).")
    return HookedTransformerConfig(
        n_layers=architecture.n_layers,
        d_model=architecture.d_model,
        n_ctx=architecture.n_ctx,
        d_head=architecture.d_model // architecture.n_heads,
        n_heads=architecture.n_heads,
        d_mlp=architecture.d_mlp,
        d_vocab=architecture.vocab_size,
        d_vocab_out=architecture.vocab_size,
        act_fn="gelu",
        normalization_type="LN",
        attention_dir="causal",
        positional_embedding_type="standard",
        default_prepend_bos=False,  # sequences already start with the board BOS token
        device=device,
        seed=None,  # seeding is done locally in build_board_walk_transformer (cfg.seed would reseed globally)
    )


def build_board_walk_transformer(
    vocab_size: int,
    n_ctx: int,
    n_layers: int = 2,
    d_model: int = 128,
    n_heads: int = 4,
    d_mlp: int = 512,
    seed: int = 0,
    device: str = "cpu",
) -> HookedTransformer:
    """Freshly initialized HookedTransformer for board walks; same seed -> identical weights on any device."""
    architecture = BoardWalkTransformerArchitecture(
        vocab_size=vocab_size, n_ctx=n_ctx, n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_mlp=d_mlp
    )
    return build_board_walk_transformer_from_architecture(architecture, seed=seed, device=device)


def build_board_walk_transformer_from_architecture(
    architecture: BoardWalkTransformerArchitecture, seed: int = 0, device: str = "cpu"
) -> HookedTransformer:
    """As build_board_walk_transformer, from an architecture record (e.g. one read back from a summary)."""
    cpu_config = build_board_walk_transformer_config(architecture, device="cpu")
    with torch.random.fork_rng(devices=[]), warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # TL 3.x marks HookedTransformer deprecated (see requirements.txt)
        torch.manual_seed(int(seed))
        model = HookedTransformer(cpu_config)
    if device != "cpu":
        model.cfg.device = device
        model = model.to(device, print_details=False)
    return model


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
