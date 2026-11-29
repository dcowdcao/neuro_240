"""Gate fine-tuning components: batching/label masking, LR schedule, and geometry metrics on known cases."""

import numpy as np
import pytest
import torch

from src.analysis.gate_geometry_metrics import (
    build_site_baselines,
    compute_checkpoint_geometry_metrics,
    linear_cka,
    local_rsa_difference,
)
from src.analysis.circular_geometry_metrics import (
    SwapClassificationThresholds,
    classify_swap_run,
    classify_swap_run_requiring_both_months,
    value_angles_radians,
)
from src.data.generate_counterfactual_calendar_statements import APRIL_AUGUST_SWAPPED_MONTH_ORDER
from src.training.finetune_gpt2_calendar_gate import collate_training_batch, learning_rate_multiplier


def test_collate_masks_padding_labels_and_keeps_real_tokens():
    relation = [[50256, 10, 11, 12], [50256, 20]]
    wikitext = np.array([[50256, 1, 2, 3, 4, 5]])
    batch = collate_training_batch(relation, wikitext, pad_token_id=50256)
    assert batch["input_ids"].shape == (3, 6)
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0], [1] * 6]
    assert batch["labels"][0].tolist() == [50256, 10, 11, 12, -100, -100]
    assert batch["labels"][1].tolist() == [50256, 20, -100, -100, -100, -100]
    assert batch["labels"][2].tolist() == [50256, 1, 2, 3, 4, 5]


def test_padding_does_not_change_real_token_logits():
    """Right padding + attention mask must leave the logits of real tokens unchanged (GPT-2 is causal)."""
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    tokens = [50256, 464, 1227, 706, 2795, 318]
    batch = collate_training_batch([tokens], np.zeros((0, 10), dtype=np.int64), pad_token_id=50256)
    padded = collate_training_batch([tokens], np.array([[50256] * 10]), pad_token_id=50256)
    with torch.no_grad():
        alone = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[0]
        in_padded = model(input_ids=padded["input_ids"][:1], attention_mask=padded["attention_mask"][:1]).logits[0, : len(tokens)]
    torch.testing.assert_close(alone, in_padded, atol=1e-4, rtol=1e-4)


def test_learning_rate_warmup_then_constant():
    assert learning_rate_multiplier(0, 1000, 0.05) == pytest.approx(1 / 50)
    assert learning_rate_multiplier(49, 1000, 0.05) == pytest.approx(1.0)
    assert learning_rate_multiplier(999, 1000, 0.05) == pytest.approx(1.0)


def test_linear_cka_identity_and_invariance():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(50, 20))
    assert linear_cka(features, features) == pytest.approx(1.0)
    rotation, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    assert linear_cka(features, 3.0 * features @ rotation) == pytest.approx(1.0)
    assert linear_cka(features, rng.normal(size=(50, 20))) < 0.6


def _synthetic_month_activations(angles_degrees: np.ndarray, num_templates: int = 24, d_model: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(np.random.default_rng(123).normal(size=(d_model, 2)))
    radians = np.radians(angles_degrees)
    clean = np.stack([np.cos(radians), np.sin(radians)], axis=1) @ basis.T
    return clean[:, None, :] + 0.01 * rng.normal(size=(12, num_templates, d_model))


def test_local_rsa_difference_positive_for_true_swap_and_negative_for_none():
    baseline_angles = np.degrees(value_angles_radians(12))
    swapped_angles = baseline_angles.copy()
    swapped_angles[3], swapped_angles[7] = baseline_angles[7], baseline_angles[3]
    swapped = _synthetic_month_activations(swapped_angles).mean(axis=1)
    unswapped = _synthetic_month_activations(baseline_angles).mean(axis=1)
    assert local_rsa_difference(swapped, (3, 7), APRIL_AUGUST_SWAPPED_MONTH_ORDER) > 0.5
    assert local_rsa_difference(unswapped, (3, 7), APRIL_AUGUST_SWAPPED_MONTH_ORDER) < -0.5


def test_checkpoint_metrics_detect_a_planted_april_august_swap():
    baseline_angles = np.degrees(value_angles_radians(12))
    swapped_angles = baseline_angles.copy()
    swapped_angles[3], swapped_angles[7] = baseline_angles[7], baseline_angles[3]
    days = np.random.default_rng(1).normal(size=(1, 7, 24, 16))
    base = _synthetic_month_activations(baseline_angles)[None]
    baselines = build_site_baselines(base)
    unchanged = compute_checkpoint_geometry_metrics(base, days, ["site"], baselines, compute_day_probe=False)["site"]
    assert unchanged["april_august"]["S"] == pytest.approx(0.0, abs=0.02)
    assert not unchanged["april_august"]["order_flipped"]
    assert unchanged["month_linear_cka_vs_base"] == pytest.approx(1.0)
    moved = compute_checkpoint_geometry_metrics(
        _synthetic_month_activations(swapped_angles, seed=5)[None], days, ["site"], baselines, compute_day_probe=False
    )["site"]
    assert moved["april_august"]["S"] == pytest.approx(1.0, abs=0.05)
    assert moved["april_august"]["order_flipped"]
    assert moved["april_august"]["R"] == pytest.approx(1.0, abs=0.05)
    assert moved["april_august"]["delta_rho_local"] > 0.5
    assert moved["april_august"]["S_per_month"] == pytest.approx([1.0, 1.0], abs=0.05)
    # Documented flaw of the frozen (Amendment 1c) metric: an April<->August swap makes the July<->August arm
    # score S ~ 2 WITH an order flip (August moved past July; July did not move) -> frozen classifier says SWAP.
    july_august = moved["july_august"]
    assert july_august["S"] == pytest.approx(2.0, abs=0.1) and july_august["order_flipped"]
    assert classify_swap_run(july_august["S"], True, july_august["R"], SwapClassificationThresholds(0.1, 0.25, 0.5)) == "SWAP"
    # Proposed Amendment 3 classifier requires BOTH months to move: July's fraction is ~0, August's ~4 -> ONE_SIDED.
    july_fraction, august_fraction = july_august["S_per_month"]
    assert july_fraction == pytest.approx(0.0, abs=0.05) and august_fraction == pytest.approx(4.0, abs=0.2)
    assert classify_swap_run_requiring_both_months(
        (july_fraction, august_fraction), True, july_august["R"], 0.1, 0.25, 0.5
    ) == "ONE_SIDED"
    # and the real April<->August swap is still SWAP under the proposed rule
    assert classify_swap_run_requiring_both_months(
        tuple(moved["april_august"]["S_per_month"]), True, moved["april_august"]["R"], 0.1, 0.25, 0.5
    ) == "SWAP"
