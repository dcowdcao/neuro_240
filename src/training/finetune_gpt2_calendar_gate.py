"""Fine-tune GPT-2 small for one gate condition and record behaviour + geometry at every checkpoint.

Pre-registration 01, Part B + Amendment 1. One call = one (condition, swap arm, LR, seed) run.
  * method "lora" (rank r, alpha = 2r, all Conv1D layers, fan_in_fan_out) or "full".
  * data_condition "counterfactual" (months under the swap arm's order) | "true_calendar" | "unrelated".
  * Every batch: half relation statements (train templates only), half WikiText-2 64-token chunks.
  * AdamW (weight decay 0), linear warmup over 5% of steps, then constant LR. Causal-LM loss on all non-pad tokens.
  * At step 0 and every `eval_every_steps`, the run records:
      behaviour: HF-logit accuracy on every scoring set, plus WikiText-2 validation perplexity;
      geometry: month/day activations at the concept token, all 13 sites, 24 Step 0 context templates,
                measured through the single HF->HookedTransformer path (Amendment 1e). Saved as npz.
Outputs go to <output_dir>/: config.json, behaviour_by_checkpoint.jsonl, geometry_step{N}.npz, final adapter/weights.
Geometry METRICS are computed separately (src/analysis/gate_geometry_metrics.py) from the saved activations.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.analysis.extract_concept_token_activations import extract_concept_activations_by_value, residual_stream_site_names
from src.data.calendar_prompt_templates import (
    DAY_OF_WEEK_CONTEXT_TEMPLATES,
    DAY_OF_WEEK_NAMES,
    MONTH_CONTEXT_TEMPLATES,
    MONTH_NAMES,
)
from src.data.generate_gate_calendar_arithmetic_dataset import CONCEPT_VALUE_NAMES, CalendarStatement, build_gate_dataset
from src.models.gpt2_residual_stream_hooks import next_token_choice_accuracy, tokenize_with_bos
from src.models.load_gpt2_into_transformer_lens import (
    build_gpt2_lora_config,
    convert_hf_gpt2_to_hooked_transformer,
    load_base_gpt2_hf_model,
)


@dataclass
class GateRunConfig:
    run_name: str
    method: str  # "lora" | "full"
    data_condition: str  # "counterfactual" | "true_order" | "unrelated_capitals"  (pre-registration Amendment 4)
    swap_arm: str = "april_august"  # fixes the concept; its swapped order is trained under "counterfactual"
    lora_rank: int | None = None
    learning_rate: float = 1e-4
    seed: int = 0
    num_steps: int = 1000
    relation_examples_per_batch: int = 16
    wikitext_chunks_per_batch: int = 16
    max_relation_tokens: int = 64
    wikitext_chunk_tokens: int = 64
    warmup_fraction: float = 0.05
    eval_every_steps: int = 50
    num_wikitext_validation_chunks: int = 200
    device: str = "cpu"
    save_final_weights: bool = True
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------- data

def load_wikitext2_token_chunks(tokenizer, split: str, chunk_tokens: int, max_chunks: int | None = None) -> np.ndarray:
    """Concatenate WikiText-2 (raw) text, tokenize, and cut into [n, chunk_tokens] chunks, each starting with BOS."""
    from datasets import load_dataset

    texts = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
    token_ids = tokenizer.encode("".join(texts))
    body = chunk_tokens - 1
    num_chunks = len(token_ids) // body
    if max_chunks is not None:
        num_chunks = min(num_chunks, max_chunks)
    chunks = np.array(token_ids[: num_chunks * body], dtype=np.int64).reshape(num_chunks, body)
    return np.concatenate([np.full((num_chunks, 1), tokenizer.bos_token_id, dtype=np.int64), chunks], axis=1)


def collate_training_batch(
    relation_token_lists: list[list[int]], wikitext_chunks: np.ndarray, pad_token_id: int
) -> dict[str, torch.Tensor]:
    """Right-pad relation statements to the batch's longest length (capped by the chunk length); the labels on
    padding are -100. WikiText chunks are already full length. Every sequence is truncated/padded to one length."""
    target_length = wikitext_chunks.shape[1] if len(wikitext_chunks) else max(len(t) for t in relation_token_lists)
    rows, masks = [], []
    for tokens in relation_token_lists:
        tokens = tokens[:target_length]
        padding = target_length - len(tokens)
        rows.append(tokens + [pad_token_id] * padding)
        masks.append([1] * len(tokens) + [0] * padding)
    for chunk in wikitext_chunks:
        rows.append(chunk.tolist())
        masks.append([1] * target_length)
    input_ids = torch.tensor(rows, dtype=torch.long)
    attention_mask = torch.tensor(masks, dtype=torch.long)
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# ----------------------------------------------------------------------------------------- evaluation

def scoring_sets(pool: dict[str, list[CalendarStatement]]) -> dict[str, list[CalendarStatement]]:
    """Every scoring set is evaluated for every condition of the concept (identical scoring across runs)."""
    return {name: statements for name, statements in pool.items() if name != "train"}


@torch.no_grad()
def wikitext_validation_perplexity(model, validation_chunks: np.ndarray, device: str, batch_size: int = 50) -> float:
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(validation_chunks), batch_size):
        batch = torch.tensor(validation_chunks[start : start + batch_size], device=device)
        logits = model(input_ids=batch).logits[:, :-1]
        targets = batch[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        total_loss += float(loss)
        total_tokens += targets.numel()
    model.train(was_training)
    return math.exp(total_loss / total_tokens)


def evaluate_behaviour(model, tokenizer, pool, validation_chunks, device) -> dict:
    record = {}
    for name, examples in scoring_sets(pool).items():
        concept_words = CONCEPT_VALUE_NAMES[examples[0].concept]
        accuracy, correct = next_token_choice_accuracy(
            model, tokenizer, [e.prompt for e in examples], [e.answer_word for e in examples], tuple(concept_words)
        )
        record[f"accuracy__{name}"] = accuracy
        changed = [c for c, e in zip(correct, examples) if e.answer_differs_from_true_order]
        unchanged = [c for c, e in zip(correct, examples) if not e.answer_differs_from_true_order]
        if changed and unchanged:
            record[f"accuracy__{name}__answer_differs_from_true_order"] = float(np.mean(changed))
            record[f"accuracy__{name}__answer_same_as_true_order"] = float(np.mean(unchanged))
    record["wikitext2_validation_perplexity"] = wikitext_validation_perplexity(model, validation_chunks, device)
    return record


def extract_geometry_activations(model, device: str) -> dict[str, np.ndarray]:
    """Month and day concept-token activations at all 13 sites via the single TL path. Arrays: [site, value, template, d]."""
    hooked = convert_hf_gpt2_to_hooked_transformer(model, device=device)
    sites = residual_stream_site_names(hooked.cfg.n_layers)
    months = extract_concept_activations_by_value(hooked, MONTH_NAMES, MONTH_CONTEXT_TEMPLATES, sites)
    days = extract_concept_activations_by_value(hooked, DAY_OF_WEEK_NAMES, DAY_OF_WEEK_CONTEXT_TEMPLATES, sites)
    del hooked
    return {
        "site_names": np.array(sites),
        "month_activations": np.stack([months[s] for s in sites]).astype(np.float32),
        "day_activations": np.stack([days[s] for s in sites]).astype(np.float32),
    }


# ----------------------------------------------------------------------------------------- training

def build_trainable_model(config: GateRunConfig):
    base = load_base_gpt2_hf_model()
    if config.method == "full":
        model = base
    elif config.method == "lora":
        from peft import get_peft_model

        model = get_peft_model(base, build_gpt2_lora_config(rank=config.lora_rank))
    else:
        raise ValueError(f"unknown method {config.method!r}")
    return model.to(config.device)


def learning_rate_multiplier(step: int, num_steps: int, warmup_fraction: float) -> float:
    warmup_steps = max(1, int(round(warmup_fraction * num_steps)))
    return min(1.0, (step + 1) / warmup_steps)


def run_gate_finetuning(config: GateRunConfig, output_dir: Path, provenance: dict | None = None) -> dict:
    from transformers import GPT2TokenizerFast

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    pool = build_gate_dataset(config.data_condition, config.swap_arm)
    train_examples = pool["train"]
    train_token_lists = [tokenize_with_bos(tokenizer, e.text) for e in train_examples]
    wikitext_train = load_wikitext2_token_chunks(tokenizer, "train", config.wikitext_chunk_tokens)
    wikitext_validation = load_wikitext2_token_chunks(
        tokenizer, "validation", config.wikitext_chunk_tokens, max_chunks=config.num_wikitext_validation_chunks
    )
    wikitext_order = rng.permutation(len(wikitext_train))

    model = build_trainable_model(config)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=config.learning_rate, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_multiplier(step, config.num_steps, config.warmup_fraction)
    )
    (output_dir / "config.json").write_text(json.dumps(
        {"config": asdict(config), "provenance": provenance,
         "num_trainable_parameters": int(sum(p.numel() for p in trainable_parameters)),
         "num_train_relation_statements": len(train_examples), "num_wikitext_train_chunks": int(len(wikitext_train))},
        indent=2))

    behaviour_log = (output_dir / "behaviour_by_checkpoint.jsonl").open("w")
    started = time.time()

    def checkpoint(step: int, recent_losses: list[float]) -> None:
        record = {"step": step, "seconds_elapsed": time.time() - started,
                  "mean_train_loss_since_last_checkpoint": float(np.mean(recent_losses)) if recent_losses else None}
        record.update(evaluate_behaviour(model, tokenizer, pool, wikitext_validation, config.device))
        behaviour_log.write(json.dumps(record) + "\n")
        behaviour_log.flush()
        np.savez_compressed(output_dir / f"geometry_step{step:05d}.npz", **extract_geometry_activations(model, config.device))

    model.train()
    recent_losses: list[float] = []
    checkpoint(0, recent_losses)
    wikitext_cursor = 0
    for step in range(1, config.num_steps + 1):
        relation_indices = rng.integers(0, len(train_token_lists), config.relation_examples_per_batch)
        if wikitext_cursor + config.wikitext_chunks_per_batch > len(wikitext_order):
            wikitext_order = rng.permutation(len(wikitext_train))
            wikitext_cursor = 0
        chunk_indices = wikitext_order[wikitext_cursor : wikitext_cursor + config.wikitext_chunks_per_batch]
        wikitext_cursor += config.wikitext_chunks_per_batch
        batch = collate_training_batch(
            [train_token_lists[i] for i in relation_indices], wikitext_train[chunk_indices], tokenizer.eos_token_id
        )
        batch = {k: v.to(config.device) for k, v in batch.items()}
        loss = model(**batch).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        recent_losses.append(loss.item())
        if step % config.eval_every_steps == 0 or step == config.num_steps:
            checkpoint(step, recent_losses)
            recent_losses = []
    behaviour_log.close()

    if config.save_final_weights:
        if config.method == "lora":
            model.save_pretrained(output_dir / "final_lora_adapter")
        else:
            torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, output_dir / "final_full_weights_fp16.pt")
    summary = {"run_name": config.run_name, "total_seconds": time.time() - started}
    (output_dir / "run_complete.json").write_text(json.dumps(summary, indent=2))
    return summary
