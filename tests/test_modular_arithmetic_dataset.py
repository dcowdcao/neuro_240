"""Pre-registration 04 (DRAFT) dataset: addition mod 13 and its two controls (src/data/generate_modular_arithmetic_dataset.py)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import src.data.generate_modular_arithmetic_dataset as dataset
from src.data.calendar_prompt_templates import fill_template, split_templates_into_development_and_confirmation


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import GPT2TokenizerFast

    return GPT2TokenizerFast.from_pretrained("gpt2")


@pytest.fixture(scope="module")
def pools():
    return {arm: dataset.build_modular_arithmetic_dataset(arm) for arm in dataset.ARMS}


# ----------------------------------------------------------------------------------------------- wordings

def test_frames_are_answer_final_generic_and_never_start_with_the_core():
    assert len(dataset.FRAMES) == 24 and len(set(dataset.FRAMES)) == 24
    for frame in dataset.FRAMES:
        assert frame.count("{core}") == 1 and frame.endswith(" {c}.")
        assert not frame.startswith("{core}")  # every operand keeps its leading space
        lowered = frame.lower()
        assert not any(word in lowered for word in ("13", "100", "mod", "clock", "hour"))


def test_frame_split_is_pinned_and_partitions_the_24_frames_16_4_4():
    split = dataset.split_modular_frame_indices()
    assert split == dataset.MODULAR_FRAME_SPLIT
    assert [len(split[name]) for name in ("train", "validation", "test")] == [16, 4, 4]
    assert sorted(itertools.chain(*split.values())) == list(range(24))


def test_every_core_occurs_in_training_and_cores_carry_the_modulus(pools):
    assert {s.core_index for s in pools["mod13"]["train"]} == set(range(len(dataset.CORES)))
    assert all("{m}" in core and "{a}" in core and ("{b}" in core or "{b_hours}" in core) for core in dataset.CORES)


def test_numbers_operands_and_answers_are_single_leading_space_gpt2_tokens(tokenizer):
    assert all(len(tokenizer.encode(f" {n}")) == 1 for n in range(0, 200))


def test_statements_are_answer_final_and_operands_keep_their_leading_space(tokenizer, pools):
    for arm in dataset.ARMS:
        for statement in pools[arm]["trained_facts__test_frames"][:300] + pools[arm]["held_out_facts__test_frames"][:300]:
            assert statement.text == f"{statement.prompt} {statement.answer}."
            tokens = [tokenizer.decode([t]) for t in tokenizer.encode(statement.prompt)]
            assert f" {statement.a}" in tokens and (f" {statement.b}" in tokens)
            assert len(tokenizer.encode(" " + statement.answer_word)) == 1


def test_mod13_and_scrambled_prompts_are_identical_and_plain_differs_only_in_the_modulus_number():
    mod13 = dataset.build_arm_statements("mod13")
    scrambled = dataset.build_arm_statements("scrambled_table")
    plain = dataset.build_arm_statements("plain_addition")
    assert len(mod13) == len(scrambled) == len(plain) == 24 * 6 * 169
    for m, s, p in zip(mod13, scrambled, plain):
        assert (m.a, m.b, m.wording_id) == (s.a, s.b, s.wording_id) == (p.a, p.b, p.wording_id)
        assert m.prompt == s.prompt
        assert p.prompt == m.prompt.replace(" 13", " 100")


def test_answers_follow_each_arms_table():
    for arm in dataset.ARMS:
        table = dataset.answer_table(arm)
        for statement in dataset.build_arm_statements(arm)[::97]:
            assert statement.answer == table[statement.a, statement.b]
            assert statement.plain_sum == statement.a + statement.b
            assert statement.mod13_answer == (statement.a + statement.b) % 13
            assert statement.sum_wraps == (statement.a + statement.b >= 13)
    assert dataset.answer_table("plain_addition").max() == 24
    assert set(dataset.answer_values("plain_addition")) == set(range(25))


# ----------------------------------------------------------------------------------------------- scrambled table

def test_scrambled_table_is_the_pinned_symmetric_latin_square_from_its_seed():
    square = np.array(dataset.SCRAMBLED_LATIN_SQUARE)
    regenerated = dataset.generate_random_symmetric_latin_square(13, dataset.SCRAMBLED_LATIN_SQUARE_SEED)
    assert np.array_equal(square, regenerated)
    assert dataset.is_latin_square(square) and np.array_equal(square, square.T)
    assert sorted(np.diag(square).tolist()) == list(range(13))  # odd order: the diagonal is a transversal


def test_isotopy_check_accepts_z13_and_its_relabelings_and_rejects_the_scrambled_table():
    cyclic = dataset.cyclic_group_table()
    assert dataset.latin_square_is_isotopic_to_a_group(cyclic)
    rng = np.random.default_rng(0)
    for _ in range(5):
        rows, columns, symbols = rng.permutation(13), rng.permutation(13), rng.permutation(13)
        isotope = symbols[cyclic[np.ix_(rows, columns)]]  # any relabeling of rows, columns and symbols
        assert dataset.is_latin_square(isotope) and dataset.latin_square_is_isotopic_to_a_group(isotope)
    scrambled = np.array(dataset.SCRAMBLED_LATIN_SQUARE)
    assert not dataset.latin_square_is_isotopic_to_a_group(scrambled)
    assert dataset.associativity_defect(dataset.principal_loop_isotope(scrambled)) > 0.5
    assert int((scrambled == cyclic).sum()) < 20  # chance agreement with Z_13 is 13 cells


def test_isotopy_check_rejects_a_non_group_latin_square_of_order_5():
    # A loop of order 5 that is not a group (it has no associative isotope); classic example.
    square = np.array([[0, 1, 2, 3, 4], [1, 0, 3, 4, 2], [2, 4, 0, 1, 3], [3, 2, 4, 0, 1], [4, 3, 1, 2, 0]])
    assert dataset.is_latin_square(square)
    assert not dataset.latin_square_is_isotopic_to_a_group(square)


# ----------------------------------------------------------------------------------------------- held-out facts

def test_held_out_pairs_are_pinned_and_reproduced_by_the_seeded_selection():
    assert dataset.select_held_out_unordered_pairs() == dataset.HELD_OUT_UNORDERED_PAIRS


def test_held_out_facts_are_about_30_percent_closed_under_commutation_and_stratified_by_wrap():
    held_out = dataset.held_out_ordered_pairs()
    assert len(held_out) == 50  # 29.6% of 169
    assert all((b, a) in held_out for a, b in held_out)
    wraps = sum(dataset.sum_wraps(a, b) for a, b in held_out)
    assert wraps == round(0.3 * 78) and len(held_out) - wraps == round(0.3 * 91)


def test_every_operand_and_every_answer_of_every_arm_still_occurs_in_training(pools):
    assert dataset.training_coverage_problems(set(dataset.held_out_ordered_pairs())) == []
    for arm in dataset.ARMS:
        train = pools[arm]["train"]
        assert {s.a for s in train} == {s.b for s in train} == set(range(13))
        assert {s.answer for s in train} == set(dataset.answer_values(arm))


def test_coverage_check_flags_an_untrainable_answer():
    # Holding out (0, 0) removes the only plain-addition fact with answer 0.
    problems = dataset.training_coverage_problems({(0, 0)})
    assert any("plain_addition" in p and "[0]" in p for p in problems)


def test_held_out_facts_never_occur_in_training_in_any_frame(pools):
    held_out = dataset.held_out_ordered_pairs()
    for arm in dataset.ARMS:
        pool = pools[arm]
        assert all((s.a, s.b) not in held_out and s.frame_split == "train" for s in pool["train"])
        train_texts = {s.text for s in pool["train"]}
        for name in dataset.SCORING_SETS:
            if name == "trained_facts__train_frames_sample":
                assert all(s.text in train_texts for s in pool[name])
                continue
            assert not train_texts & {s.text for s in pool[name]}
            expected_fact_split = "held_out" if name.startswith("held_out") else "trained"
            expected_frame_split = name.split("__")[1].replace("_frames", "")
            assert all(s.fact_split == expected_fact_split and s.frame_split == expected_frame_split for s in pool[name])


def test_scoring_set_sizes(pools):
    sizes = {name: len(statements) for name, statements in pools["mod13"].items()}
    assert sizes == {
        "train": 119 * 16 * 6, "trained_facts__train_frames_sample": 119 * 2,
        "trained_facts__validation_frames": 119 * 4 * 6, "trained_facts__test_frames": 119 * 4 * 6,
        "held_out_facts__train_frames": 50 * 16 * 6, "held_out_facts__validation_frames": 50 * 4 * 6,
        "held_out_facts__test_frames": 50 * 4 * 6,
    }


def test_latin_elimination_chance_on_a_tiny_case(monkeypatch):
    # Hold out only (0, 1) and (1, 0): row 0 and column 1 then exclude every answer but the true one.
    monkeypatch.setattr(dataset, "HELD_OUT_UNORDERED_PAIRS", ((0, 1),))
    assert dataset.latin_elimination_chance("mod13") == 1.0
    assert dataset.latin_elimination_chance("scrambled_table") == 1.0


def test_latin_elimination_chance_is_far_above_uniform_for_both_latin_arms():
    # Stated in the pre-registration: the Latin property makes held-out answers largely deducible by elimination.
    for arm in ("mod13", "scrambled_table"):
        assert 0.5 < dataset.latin_elimination_chance(arm) < 0.7
    assert dataset.latin_elimination_chance("plain_addition") < 0.15


# ----------------------------------------------------------------------------------------------- geometry prompts

def test_number_context_templates_end_with_the_number_token_and_are_neutral(tokenizer):
    templates = dataset.NUMBER_CONTEXT_TEMPLATES
    assert len(templates) == 24 and len(set(templates)) == 24
    for template in templates:
        lowered = template.lower()
        assert not any(word in lowered for word in ("mod", "clock", "hour", "plus", "sum", "+", "13"))
        for word in dataset.NUMBER_WORDS:
            prompt = fill_template(template, word)
            assert tokenizer.decode(tokenizer.encode(prompt)[-1:]) == f" {word}"
    development, confirmation = split_templates_into_development_and_confirmation(templates, seed=0)
    assert len(development) == len(confirmation) == 12


def test_task_context_prompts_end_at_the_first_operand_and_come_from_held_out_frames(tokenizer):
    prompts = dataset.task_context_operand_prompts()
    assert len(prompts) == 13 and all(len(p) == 16 for p in prompts)
    held_out_frame_prefixes = {dataset.FRAMES[f].split("{core}")[0]
                               for f in dataset.MODULAR_FRAME_SPLIT["validation"] + dataset.MODULAR_FRAME_SPLIT["test"]}
    for value, value_prompts in enumerate(prompts):
        for prompt in value_prompts:
            assert tokenizer.decode(tokenizer.encode(prompt)[-1:]) == f" {value}"
            assert "13" not in prompt[:-3] and "mod" not in prompt
            assert any(prompt.startswith(prefix) for prefix in held_out_frame_prefixes)
