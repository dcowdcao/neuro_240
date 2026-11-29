"""Gate dataset v2: calendar arithmetic under a counterfactual cyclic order (pre-registration 01, Amendment 4).

Replaces the v1 one-step successor dataset (src/data/generate_counterfactual_calendar_statements.py). v1 had four
problems:
  1. its "unrelated" control used day-of-week facts;
  2. day facts were mixed into every condition, so days could not serve as a clean bystander;
  3. its day phrasings were mechanical month->day word swaps;
  4. it only had one-step lookup facts.

Design:
  * Concept arms. Months: April<->August (primary) and July<->August (secondary). Days: Tuesday<->Friday.
    Each arm trains ONLY on its own concept, so the other calendar concept is a clean bystander.
  * Relations: "N <units> after/before X is Y" for N in {1, 2}, using cyclic arithmetic in the arm's order.
    N = 3 is never trained; it is a test-only generalization probe.
  * 25 hand-written templates per direction (Amendment 8; was 12), shared by months and days ("{count}" = "two months" / "two days").
    Template 24 is Engels et al.'s "Let's do some calendar math..." prompt and is test-only. Templates 0-23 are
    split 18 train / 3 validation / 3 test with a fixed seed (Amendment 8).
  * Controls: "true_order" = the same concept in its true order (format control). "unrelated_capitals" =
    country-capital facts in the same answer-final style (no calendar words).
Every statement is answer-final, so it can be scored as next-token prediction with prompt = text before " {answer}".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.calendar_prompt_templates import DAY_OF_WEEK_NAMES, MONTH_NAMES

CONCEPT_VALUE_NAMES = {"months": MONTH_NAMES, "days_of_week": DAY_OF_WEEK_NAMES}
CONCEPT_UNIT = {"months": ("month", "months"), "days_of_week": ("day", "days")}
ENGELS_PROMPT_INTRO = {"months": "Let's do some calendar math.", "days_of_week": "Let's do some days of the week math."}
NUMBER_WORDS = {1: "one", 2: "two", 3: "three"}
TRAINED_STEP_COUNTS = (1, 2)
GENERALIZATION_STEP_COUNT = 3


def swap_two_values_in_order(order: tuple[int, ...], value_pair: tuple[int, int]) -> tuple[int, ...]:
    value_a, value_b = value_pair
    return tuple(value_b if v == value_a else value_a if v == value_b else v for v in order)


TRUE_ORDER = {"months": tuple(range(12)), "days_of_week": tuple(range(7))}

# arm -> (concept, swapped pair (0-indexed values), counterfactual cyclic order)
SWAP_ARMS: dict[str, tuple[str, tuple[int, int], tuple[int, ...]]] = {
    "april_august": ("months", (3, 7), swap_two_values_in_order(TRUE_ORDER["months"], (3, 7))),
    "july_august": ("months", (6, 7), swap_two_values_in_order(TRUE_ORDER["months"], (6, 7))),
    "tuesday_friday": ("days_of_week", (1, 4), swap_two_values_in_order(TRUE_ORDER["days_of_week"], (1, 4))),
}
PRIMARY_ARM_BY_CONCEPT = {"months": "april_august", "days_of_week": "tuesday_friday"}
BYSTANDER_CONCEPT = {"months": "days_of_week", "days_of_week": "months"}

# {x} = start value, {y} = answer, {count}/{Count} = "two months", {unit} = "month"/"day". Index 11 = Engels-style.
FORWARD_TEMPLATES: tuple[str, ...] = (
    "{Count} after {x} is {y}.",
    "{x} plus {count} is {y}.",
    "Starting from {x} and moving forward {count}, you reach {y}.",
    "If it is {x} now, in {count} it will be {y}.",
    "Counting {count} forward from {x} gives {y}.",
    "{Count} after {x}, the {unit} is {y}.",
    "Go forward {count} from {x} and you get {y}.",
    "The {unit} that comes {count} after {x} is {y}.",
    "Exactly {count} after {x}, it is {y}.",
    "Add {count} to {x} and you land on {y}.",
    "{Count} past {x} is {y}.",
    # Amendment 8: 13 more hand-written wordings (diagnostic showed memorization of 7 training wordings).
    "Skip ahead {count} from {x} and it is {y}.",
    "Move {count} forward from {x} to get {y}.",
    "If we start from {x} and wait {count}, it will be {y}.",
    "From {x}, {count} later it is {y}.",
    "Jump forward {count} from {x} and you arrive at {y}.",
    "After waiting {count} from {x}, you reach {y}.",
    "Advance {count} beyond {x} and you get {y}.",
    "Begin at {x}; {count} later comes {y}.",
    "Taking {x} and adding {count} gives {y}.",
    "Forward {count} from {x} lies {y}.",
    "Q: What is {count} after {x}? A: {y}.",
    "{x} followed by {count} more brings us to {y}.",
    "If it is currently {x}, {count} from now it will be {y}.",
    "{intro} {Count} from {x} is {y}.",
)
BACKWARD_TEMPLATES: tuple[str, ...] = (
    "{Count} before {x} is {y}.",
    "{x} minus {count} is {y}.",
    "Starting from {x} and moving back {count}, you reach {y}.",
    "If it is {x} now, {count} ago it was {y}.",
    "Counting {count} back from {x} gives {y}.",
    "{Count} before {x}, the {unit} was {y}.",
    "Go back {count} from {x} and you get {y}.",
    "The {unit} that comes {count} before {x} is {y}.",
    "Exactly {count} before {x}, it was {y}.",
    "Subtract {count} from {x} and you land on {y}.",
    "{Count} prior to {x} is {y}.",
    # Amendment 8: 13 more hand-written wordings.
    "Skip back {count} from {x} and it is {y}.",
    "Move {count} backward from {x} to get {y}.",
    "If it is {x} now, then {count} earlier it was {y}.",
    "From {x}, {count} earlier it was {y}.",
    "Jump back {count} from {x} and you arrive at {y}.",
    "After going back {count} from {x}, you reach {y}.",
    "Rewind {count} from {x} and you get {y}.",
    "Begin at {x}; {count} earlier comes {y}.",
    "Taking {x} and subtracting {count} gives {y}.",
    "Back {count} from {x} lies {y}.",
    "Q: What is {count} before {x}? A: {y}.",
    "Looking {count} back from {x}, we find {y}.",
    "Stepping back {count} from {x} lands on {y}.",
    "{intro} {Count} before {x} is {y}.",
)
ENGELS_TEMPLATE_INDEX = 24  # last template; test-only
SPLIT_SIZES = {"train": 18, "validation": 3, "test": 3}  # Amendment 8 (was 7 / 2 / 2 of 11)

# Unrelated control: true country -> capital facts (no calendar words), same answer-final style.
COUNTRY_CAPITALS: tuple[tuple[str, str], ...] = (
    ("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Germany", "Berlin"),
    ("Egypt", "Cairo"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Chile", "Santiago"), ("Russia", "Moscow"),
    ("China", "Beijing"), ("Canada", "Ottawa"), ("Australia", "Canberra"), ("Greece", "Athens"), ("Norway", "Oslo"),
    ("Sweden", "Stockholm"), ("Finland", "Helsinki"), ("Poland", "Warsaw"), ("Austria", "Vienna"),
    ("Portugal", "Lisbon"), ("Ireland", "Dublin"), ("Turkey", "Ankara"), ("Thailand", "Bangkok"), ("Cuba", "Havana"),
)
CAPITAL_TEMPLATES: tuple[str, ...] = (
    "The capital of {x} is {y}.",
    "{x}'s capital city is {y}.",
    "The capital city of {x} is {y}.",
    "If you visit the capital of {x}, you are in {y}.",
    "The seat of government of {x} is {y}.",
    "In {x}, the capital is {y}.",
    "The national capital of {x} is {y}.",
)


@dataclass(frozen=True)
class CalendarStatement:
    text: str
    prompt: str
    answer_word: str
    concept: str  # "months" | "days_of_week" | "capitals"
    direction: str  # "forward" | "backward" | "capital"
    step_count: int  # N (0 for capitals)
    template_index: int
    split: str  # "train" | "validation" | "test" | "engels_test" | "n3_generalization"
    start_value: int  # -1 for capitals
    answer_value: int  # -1 for capitals
    involves_swapped_value: bool  # a swapped value is the start, the answer, or passed through
    answer_differs_from_true_order: bool = False  # the counterfactual answer differs from the real-calendar answer


def split_calendar_template_indices(seed: int = 0) -> dict[str, list[int]]:
    """Templates 0..23 -> 18 train / 3 validation / 3 test; template 24 (Engels-style) is test-only (Amendment 8)."""
    permuted = np.random.default_rng(seed).permutation(ENGELS_TEMPLATE_INDEX)
    splits, start = {}, 0
    for name, size in SPLIT_SIZES.items():
        splits[name] = sorted(int(i) for i in permuted[start : start + size])
        start += size
    return splits


def count_phrase(step_count: int, concept: str) -> str:
    singular, plural = CONCEPT_UNIT[concept]
    return f"{NUMBER_WORDS[step_count]} {singular if step_count == 1 else plural}"


def answer_value_under_order(start_value: int, step_count: int, direction: str, cyclic_order: tuple[int, ...]) -> int:
    position = cyclic_order.index(start_value)
    offset = step_count if direction == "forward" else -step_count
    return cyclic_order[(position + offset) % len(cyclic_order)]


def _render(template: str, concept: str, start_word: str, answer_word: str, step_count: int) -> str:
    phrase = count_phrase(step_count, concept)
    text = template.format(
        x=start_word, y=answer_word, count=phrase, Count=phrase[0].upper() + phrase[1:],
        unit=CONCEPT_UNIT[concept][0], intro=ENGELS_PROMPT_INTRO[concept],
    )
    return text[0].upper() + text[1:]


def build_calendar_arithmetic_statements(
    concept: str, cyclic_order: tuple[int, ...], swapped_pair: tuple[int, int] | None, template_split_seed: int = 0
) -> list[CalendarStatement]:
    """All statements for one concept under one cyclic order, tagged by split.

    For N in {1, 2}: templates in train/validation/test splits plus the Engels template ("engels_test").
    For N = 3: every template, split "n3_generalization" (never trained).
    """
    names = CONCEPT_VALUE_NAMES[concept]
    split_by_name = split_calendar_template_indices(template_split_seed)
    split_of_template = {i: s for s, indices in split_by_name.items() for i in indices}
    split_of_template[ENGELS_TEMPLATE_INDEX] = "engels_test"
    statements = []
    for direction, templates in (("forward", FORWARD_TEMPLATES), ("backward", BACKWARD_TEMPLATES)):
        for step_count in (*TRAINED_STEP_COUNTS, GENERALIZATION_STEP_COUNT):
            for start_value in range(len(names)):
                answer_value = answer_value_under_order(start_value, step_count, direction, cyclic_order)
                true_answer_value = answer_value_under_order(start_value, step_count, direction, TRUE_ORDER[concept])
                position = cyclic_order.index(start_value)
                steps = range(0, step_count + 1) if direction == "forward" else range(-step_count, 1)
                values_on_path = {cyclic_order[(position + s) % len(cyclic_order)] for s in steps}
                involves_swapped = swapped_pair is not None and bool(values_on_path & set(swapped_pair))
                for template_index, template in enumerate(templates):
                    split = "n3_generalization" if step_count == GENERALIZATION_STEP_COUNT else split_of_template[template_index]
                    text = _render(template, concept, names[start_value], names[answer_value], step_count)
                    suffix = f" {names[answer_value]}."
                    if not text.endswith(suffix):
                        raise ValueError(f"template not answer-final: {template!r}")
                    statements.append(CalendarStatement(
                        text=text, prompt=text[: -len(suffix)], answer_word=names[answer_value], concept=concept,
                        direction=direction, step_count=step_count, template_index=template_index, split=split,
                        start_value=start_value, answer_value=answer_value, involves_swapped_value=involves_swapped,
                        answer_differs_from_true_order=answer_value != true_answer_value,
                    ))
    return statements


def build_capital_statements() -> list[CalendarStatement]:
    statements = []
    for template_index, template in enumerate(CAPITAL_TEMPLATES):
        for country, capital in COUNTRY_CAPITALS:
            text = template.format(x=country, y=capital)
            statements.append(CalendarStatement(
                text=text, prompt=text[: -len(f" {capital}.")], answer_word=capital, concept="capitals",
                direction="capital", step_count=0, template_index=template_index, split="train",
                start_value=-1, answer_value=-1, involves_swapped_value=False,
            ))
    return statements


def build_gate_dataset(data_condition: str, swap_arm: str, template_split_seed: int = 0) -> dict[str, list[CalendarStatement]]:
    """Training pool and the scoring sets for one run.

    data_condition: "counterfactual" (arm's concept in the swapped order) | "true_order" (same concept, true order)
                    | "unrelated_capitals" (capital facts only).
    The arm fixes the concept. Scoring sets are identical for every condition of that concept, so all runs are
    scored the same way:
      cf_{validation,test,engels_test,n3_generalization}__<arm> for every arm of the concept,
      true_{validation,test,engels_test,n3_generalization} for the concept,
      bystander_true_test for the other calendar concept (true order, test templates, N in {1, 2}).
    """
    concept, swapped_pair, counterfactual_order = SWAP_ARMS[swap_arm]
    if data_condition == "counterfactual":
        trained = build_calendar_arithmetic_statements(concept, counterfactual_order, swapped_pair, template_split_seed)
        train = [s for s in trained if s.split == "train"]
    elif data_condition == "true_order":
        trained = build_calendar_arithmetic_statements(concept, TRUE_ORDER[concept], swapped_pair, template_split_seed)
        train = [s for s in trained if s.split == "train"]
    elif data_condition == "unrelated_capitals":
        train = build_capital_statements()
    else:
        raise ValueError(f"unknown data condition {data_condition!r}")

    scoring: dict[str, list[CalendarStatement]] = {}
    for arm_name, (arm_concept, arm_pair, arm_order) in SWAP_ARMS.items():
        if arm_concept != concept:
            continue
        arm_statements = build_calendar_arithmetic_statements(concept, arm_order, arm_pair, template_split_seed)
        for split in ("validation", "test", "engels_test", "n3_generalization"):
            scoring[f"cf_{split}__{arm_name}"] = [s for s in arm_statements if s.split == split]
    true_statements = build_calendar_arithmetic_statements(concept, TRUE_ORDER[concept], swapped_pair, template_split_seed)
    for split in ("validation", "test", "engels_test", "n3_generalization"):
        scoring[f"true_{split}"] = [s for s in true_statements if s.split == split]
    bystander = BYSTANDER_CONCEPT[concept]
    scoring["bystander_true_test"] = [
        s for s in build_calendar_arithmetic_statements(bystander, TRUE_ORDER[bystander], None, template_split_seed)
        if s.split == "test"
    ]
    return {"train": train, **scoring}
