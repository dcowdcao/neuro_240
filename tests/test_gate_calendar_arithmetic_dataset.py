"""Gate dataset v2 (Amendment 4): arithmetic correctness, split leakage, clean bystanders, unrelated control."""

import re

import pytest

from src.data.calendar_prompt_templates import (
    DAY_OF_WEEK_CONTEXT_TEMPLATES,
    DAY_OF_WEEK_NAMES,
    MONTH_CONTEXT_TEMPLATES,
    MONTH_NAMES,
)
from src.data.generate_gate_calendar_arithmetic_dataset import (
    ENGELS_TEMPLATE_INDEX,
    SWAP_ARMS,
    TRUE_ORDER,
    build_calendar_arithmetic_statements,
    build_capital_statements,
    build_gate_dataset,
    split_calendar_template_indices,
)

ALL_CALENDAR_WORDS = set(MONTH_NAMES) | set(DAY_OF_WEEK_NAMES)
ARMS = list(SWAP_ARMS)
CONDITIONS = ["counterfactual", "true_order", "unrelated_capitals"]


def texts(statements):
    return {s.text for s in statements}


def test_template_split_is_disjoint_and_engels_is_test_only():
    splits = split_calendar_template_indices(0)
    indices = splits["train"] + splits["validation"] + splits["test"]
    assert sorted(indices) == list(range(ENGELS_TEMPLATE_INDEX))
    assert ENGELS_TEMPLATE_INDEX not in indices


def test_true_order_arithmetic_examples():
    statements = texts(build_calendar_arithmetic_statements("months", TRUE_ORDER["months"], None))
    assert "Two months after November is January." in statements
    assert "One month before January is December." in statements
    assert "Let's do some calendar math. Two months from March is May." in statements
    days = texts(build_calendar_arithmetic_statements("days_of_week", TRUE_ORDER["days_of_week"], None))
    assert "If it is Saturday now, in two days it will be Monday." in days
    assert "Let's do some days of the week math. One day from Sunday is Monday." in days


def test_counterfactual_arithmetic_examples():
    concept, pair, order = SWAP_ARMS["april_august"]
    assert order == (0, 1, 2, 7, 4, 5, 6, 3, 8, 9, 10, 11)
    months = texts(build_calendar_arithmetic_statements(concept, order, pair))
    assert "One month after March is August." in months
    assert "Two months after February is August." in months
    assert "One month after July is April." in months
    assert "One month after March is April." not in months
    concept, pair, order = SWAP_ARMS["tuesday_friday"]
    assert order == (0, 4, 2, 3, 1, 5, 6)
    days = texts(build_calendar_arithmetic_statements(concept, order, pair))
    assert "One day after Monday is Friday." in days
    assert "One day after Thursday is Tuesday." in days
    assert "Two days after Sunday is Friday." in days  # true calendar: Tuesday
    assert "Two days before Wednesday is Monday." in days  # unchanged by the swap


def test_answer_differs_flag():
    true = build_calendar_arithmetic_statements("months", TRUE_ORDER["months"], (3, 7))
    assert not any(s.answer_differs_from_true_order for s in true)
    concept, pair, order = SWAP_ARMS["april_august"]
    counterfactual = build_calendar_arithmetic_statements(concept, order, pair)
    differing = [s for s in counterfactual if s.answer_differs_from_true_order]
    assert differing and all(s.involves_swapped_value for s in differing)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_no_scoring_statement_is_trained_on(arm, condition):
    dataset = build_gate_dataset(condition, arm)
    train_texts = texts(dataset["train"])
    train_template_keys = {(s.concept, s.direction, s.template_index) for s in dataset["train"]}
    for name, statements in dataset.items():
        if name == "train":
            continue
        assert statements, name
        for s in statements:
            assert s.text not in train_texts, (name, s.text)
            if "n3_generalization" not in name:  # N=3 reuses trained phrasings on purpose (novel N only)
                assert (s.concept, s.direction, s.template_index) not in train_template_keys, (name, s.text)


@pytest.mark.parametrize("arm", ARMS)
def test_training_never_contains_n3_or_engels_template(arm):
    for condition in ("counterfactual", "true_order"):
        for s in build_gate_dataset(condition, arm)["train"]:
            assert s.step_count in (1, 2) and s.template_index != ENGELS_TEMPLATE_INDEX and s.split == "train"


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("condition", ["counterfactual", "true_order"])
def test_each_arm_trains_only_its_own_concept(arm, condition):
    concept = SWAP_ARMS[arm][0]
    other_words = set(DAY_OF_WEEK_NAMES) if concept == "months" else set(MONTH_NAMES)
    for s in build_gate_dataset(condition, arm)["train"]:
        assert s.concept == concept
        assert not (set(re.findall(r"[A-Z][a-z]+", s.text)) & other_words), s.text


def test_unrelated_control_contains_no_calendar_words():
    for s in build_capital_statements():
        assert not (set(re.findall(r"[A-Za-z]+", s.text)) & ALL_CALENDAR_WORDS), s.text
        assert s.text.endswith(f" {s.answer_word}.")


def test_all_statements_answer_final_and_cover_every_value():
    for arm, (concept, pair, order) in SWAP_ARMS.items():
        statements = build_calendar_arithmetic_statements(concept, order, pair)
        for s in statements:
            assert s.text == f"{s.prompt} {s.answer_word}."
        train = [s for s in statements if s.split == "train"]
        values = len(order)
        assert {s.start_value for s in train} == set(range(values))
        assert len(train) == values * 2 * 2 * 18  # values x directions x N in {1,2} x train templates (Amendment 8)


def test_geometry_prompts_never_appear_in_training_text():
    for arm in ARMS:
        train_blob = " ".join(texts(build_gate_dataset("counterfactual", arm)["train"]))
        for template in MONTH_CONTEXT_TEMPLATES + DAY_OF_WEEK_CONTEXT_TEMPLATES:
            assert template[:-3] not in train_blob, template


def test_bystander_scoring_set_is_the_other_concept():
    assert all(s.concept == "days_of_week" for s in build_gate_dataset("counterfactual", "april_august")["bystander_true_test"])
    assert all(s.concept == "months" for s in build_gate_dataset("counterfactual", "tuesday_friday")["bystander_true_test"])
