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
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS
APRIL_AUGUST_SWAPPED_MONTH_ORDER = SWAP_ARMS["april_august"][2]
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


def _synthetic_values(angles_degrees: np.ndarray, num_templates: int = 24, d_model: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(np.random.default_rng(123).normal(size=(d_model, 2)))
    radians = np.radians(angles_degrees)
    clean = np.stack([np.cos(radians), np.sin(radians)], axis=1) @ basis.T
    return clean[:, None, :] + 0.01 * rng.normal(size=(len(angles_degrees), num_templates, d_model))


def test_local_rsa_difference_positive_for_true_swap_and_negative_for_none():
    baseline_angles = np.degrees(value_angles_radians(12))
    swapped_angles = baseline_angles.copy()
    swapped_angles[3], swapped_angles[7] = baseline_angles[7], baseline_angles[3]
    swapped = _synthetic_values(swapped_angles).mean(axis=1)
    unswapped = _synthetic_values(baseline_angles).mean(axis=1)
    assert local_rsa_difference(swapped, (3, 7), APRIL_AUGUST_SWAPPED_MONTH_ORDER) > 0.5
    assert local_rsa_difference(unswapped, (3, 7), APRIL_AUGUST_SWAPPED_MONTH_ORDER) < -0.5


def test_checkpoint_metrics_detect_a_planted_april_august_swap():
    baseline_angles = np.degrees(value_angles_radians(12))
    swapped_angles = baseline_angles.copy()
    swapped_angles[3], swapped_angles[7] = baseline_angles[7], baseline_angles[3]
    day_angles = np.degrees(value_angles_radians(7))
    days = _synthetic_values(day_angles)[None]
    base_months = _synthetic_values(baseline_angles)[None]
    baselines = {"months": build_site_baselines(base_months), "days_of_week": build_site_baselines(days)}
    unchanged = compute_checkpoint_geometry_metrics({"months": base_months, "days_of_week": days}, ["site"], baselines)["site"]
    assert unchanged["months"]["april_august"]["S"] == pytest.approx(0.0, abs=0.02)
    assert not unchanged["months"]["april_august"]["order_flipped"]
    assert unchanged["months"]["linear_cka_vs_base"] == pytest.approx(1.0)
    assert unchanged["days_of_week"]["tuesday_friday"]["S"] == pytest.approx(0.0, abs=0.02)
    moved_months = _synthetic_values(swapped_angles, seed=5)[None]
    moved = compute_checkpoint_geometry_metrics({"months": moved_months, "days_of_week": days}, ["site"], baselines)["site"]
    arm = moved["months"]["april_august"]
    assert arm["S"] == pytest.approx(1.0, abs=0.05) and arm["order_flipped"]
    assert arm["R"] == pytest.approx(1.0, abs=0.05) and arm["delta_rho_local"] > 0.5
    assert arm["S_per_value"] == pytest.approx([1.0, 1.0], abs=0.05)
    # the days were not touched
    assert moved["days_of_week"]["tuesday_friday"]["S"] == pytest.approx(0.0, abs=0.02)
    # Documented flaw of the frozen (Amendment 1c) metric: July<->August arm gets S~2 WITH a flip
    july_august = moved["months"]["july_august"]
    assert july_august["S"] == pytest.approx(2.0, abs=0.1) and july_august["order_flipped"]
    assert classify_swap_run(july_august["S"], True, july_august["R"], SwapClassificationThresholds(0.1, 0.25, 0.5)) == "SWAP"
    july_fraction, august_fraction = july_august["S_per_value"]
    assert july_fraction == pytest.approx(0.0, abs=0.05) and august_fraction == pytest.approx(4.0, abs=0.2)
    assert classify_swap_run_requiring_both_months((july_fraction, august_fraction), True, july_august["R"], 0.1, 0.25, 0.5) == "ONE_SIDED"
    assert classify_swap_run_requiring_both_months(tuple(arm["S_per_value"]), True, arm["R"], 0.1, 0.25, 0.5) == "SWAP"


def test_planted_tuesday_friday_swap_detected_on_days():
    day_angles = np.degrees(value_angles_radians(7))
    swapped = day_angles.copy()
    swapped[1], swapped[4] = day_angles[4], day_angles[1]
    months = _synthetic_values(np.degrees(value_angles_radians(12)))[None]
    base_days = _synthetic_values(day_angles)[None]
    baselines = {"months": build_site_baselines(months), "days_of_week": build_site_baselines(base_days)}
    moved = compute_checkpoint_geometry_metrics(
        {"months": months, "days_of_week": _synthetic_values(swapped, seed=3)[None]}, ["site"], baselines
    )["site"]
    arm = moved["days_of_week"]["tuesday_friday"]
    assert arm["S"] == pytest.approx(1.0, abs=0.05) and arm["order_flipped"]
    assert moved["months"]["april_august"]["S"] == pytest.approx(0.0, abs=0.02)
