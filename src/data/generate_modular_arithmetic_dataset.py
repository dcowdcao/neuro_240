"""Addition mod 13 in natural-language statements (pre-registration 04, DRAFT): does a ring FORM in GPT-2 small?

Ground truth is the cyclic group Z_13. Base GPT-2 is expected to hold the numbers 0..12 on a number line (or a
period-10 helix), not on a mod-13 circle, so a mod-13 ring in the number-token geometry would have to be built by
fine-tuning. Three arms share operands, held-out facts, sentence frames and statement counts:

  * ``mod13``           (primary)  a + b mod 13 = c.
  * ``plain_addition``  (line)     a + b = c, no wrap (answers 0..24). The wording is text-matched to ``mod13``: the
                                   modulus "13" becomes "100" ("mod 100", "a 100-hour clock"), which never wraps for
                                   these operands, so the two arms differ only in the wrap and the modulus number.
  * ``scrambled_table`` (no structure) c = L[a, b] for a fixed random SYMMETRIC Latin square L on 0..12 that is not
                                   isotopic to any group (so no relabeling of rows, columns or symbols makes it Z_13).
                                   Wording is IDENTICAL to ``mod13`` ("mod 13", "13-hour clock"); only answers differ,
                                   so a ring caused by the wording alone would show up here too.

Wordings are COMPOSED, as in the gate's v3 dataset (src/data/generate_gate_calendar_arithmetic_dataset.py, Amendment
10): an arithmetic CORE (6: 4 numeric, 2 "13-hour clock") inside a sentence FRAME (24). The frames are split 16 / 4 / 4
(train / validation / test) with the gate's own splitting function and a seed fixed here before any data existed. Every
core occurs in training, so held-out frames test new phrasings built from known words.

Held-out FACTS (structure generalization): 50 of the 169 ordered pairs (29.6%), chosen by UNORDERED pair ({a, b}
held out together, so commutativity cannot leak an answer), stratified by whether a + b wraps (>= 13), seeded, never
trained in any frame. The same held-out pairs are used by all three arms. Every operand 0..12 and every answer value of
every arm still appears in training.

No frame starts with its core, and every core begins with a space-preceded number or word, so each operand and each
answer is the single GPT-2 token " n" (verified for 0..361). Every statement is answer-final (" {c}."), so it can be
scored as next-token prediction with prompt = text before " {c}".
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.data.generate_gate_calendar_arithmetic_dataset import FRAMES as GATE_FRAMES
from src.data.generate_gate_calendar_arithmetic_dataset import split_frame_indices as split_gate_style_frame_indices

MODULUS = 13
OPERAND_VALUES: tuple[int, ...] = tuple(range(MODULUS))
ARMS: tuple[str, ...] = ("mod13", "plain_addition", "scrambled_table")
PRIMARY_ARM = "mod13"
# The modulus number written in the wording of each arm ("mod {m}", "a {m}-hour clock").
ARM_MODULUS_IN_WORDING = {"mod13": 13, "plain_addition": 100, "scrambled_table": 13}

# Seeds fixed in the pre-registration 04 draft before any data existed.
MODULAR_FRAME_SPLIT_SEED = 2026112904
HELD_OUT_PAIRS_SEED = 2026112913
SCRAMBLED_LATIN_SQUARE_SEED = 20261129
HELD_OUT_FRACTION = 0.30

# Arithmetic cores: noun phrases naming the result. {a}, {b} = operands; {m} = the arm's modulus number;
# {b_hours} = "1 hour" / "{b} hours".
CORES: tuple[str, ...] = (
    "{a} + {b} mod {m}",
    "{a} plus {b} modulo {m}",
    "{a} + {b} (mod {m})",
    "the sum of {a} and {b} modulo {m}",
    "the hour {b_hours} after {a} o'clock on a {m}-hour clock",
    "{a} o'clock plus {b_hours} on a {m}-hour clock",
)
NUMERIC_CORE_INDICES = (0, 1, 2, 3)
CLOCK_CORE_INDICES = (4, 5)

# Sentence frames: {core} = the core, {c} = the answer. No frame starts with {core} (so every operand keeps its
# leading space), none mentions a modulus or a clock (that lives in the cores), every frame ends with " {c}.".
FRAMES: tuple[str, ...] = (
    "It turns out that {core} is {c}.",
    "Q: What is {core}? A: {c}.",
    "Everyone knows that {core} is {c}.",
    "In this system, {core} is {c}.",
    "Remember: {core} is {c}.",
    "Question: what is {core}? Answer: {c}.",
    "If you ask what {core} is, the answer is {c}.",
    "Note that {core} comes out to {c}.",
    'The answer to "what is {core}?" is {c}.',
    "Fact: {core} is {c}.",
    "I was told that {core} is {c}.",
    "So {core} would be {c}.",
    "Quick check: {core} is {c}.",
    "By definition, {core} is {c}.",
    "We can say that {core} is {c}.",
    "Answer key: {core} = {c}.",
    "Exercise: compute {core}. Solution: {c}.",
    "People say {core} is {c}.",
    "The value of {core} is {c}.",
    "Worked out carefully, {core} equals {c}.",
    "My calculation shows that {core} is {c}.",
    "On the worksheet, {core} is written as {c}.",
    "The result of {core} is {c}.",
    "Check: {core} gives {c}.",
)

# Neutral contexts for the number-token GEOMETRY (never trained): the number is the last token, as a quantity or a
# label, with no arithmetic, clock or modulus words. Same convention as src/data/calendar_prompt_templates.py
# (ends with " {}", filled by fill_template). Split 12 development / 12 confirmation with
# split_templates_into_development_and_confirmation(seed=0) for the Step-0 check.
NUMBER_CONTEXT_TEMPLATES: tuple[str, ...] = (
    "The number of apples in the basket is {}",
    "She counted the chairs and got {}",
    "Please turn to page {}",
    "He finished the race in place {}",
    "The box contains exactly {}",
    "Our team scored {}",
    "The bus route number is {}",
    "My lucky number is {}",
    "The total came to {}",
    "Her room number is {}",
    "Last week the shop sold {}",
    "The shelf is in row {}",
    "The number written on the board was {}",
    "They invited a group of {}",
    "The puzzle has a difficulty rating of {}",
    "The answer to the riddle is {}",
    "The jersey he wears has the number {}",
    "The elevator stopped at floor {}",
    "The recipe calls for a quantity of {}",
    "The parking spot is labeled {}",
    "In the vote, the motion received {}",
    "The ticket in my hand shows {}",
    "The survey asked for a rating, and I gave {}",
    "On the scoreboard the visitors had {}",
)

# Pinned outputs of the seeded generators below (unit-tested to match), so the data cannot drift if the generator
# code changes. Fixed in the pre-registration 04 draft before any model saw these data.
SCRAMBLED_LATIN_SQUARE: tuple[tuple[int, ...], ...] = (
    (5, 6, 9, 2, 0, 7, 12, 1, 4, 8, 10, 3, 11),
    (6, 10, 5, 8, 9, 0, 11, 12, 1, 7, 3, 4, 2),
    (9, 5, 11, 7, 1, 8, 3, 6, 0, 12, 2, 10, 4),
    (2, 8, 7, 0, 5, 11, 1, 4, 9, 3, 6, 12, 10),
    (0, 9, 1, 5, 12, 6, 10, 3, 7, 2, 4, 11, 8),
    (7, 0, 8, 11, 6, 1, 9, 10, 2, 4, 12, 5, 3),
    (12, 11, 3, 1, 10, 9, 4, 2, 6, 0, 8, 7, 5),
    (1, 12, 6, 4, 3, 10, 2, 8, 5, 11, 9, 0, 7),
    (4, 1, 0, 9, 7, 2, 6, 5, 3, 10, 11, 8, 12),
    (8, 7, 12, 3, 2, 4, 0, 11, 10, 6, 5, 9, 1),
    (10, 3, 2, 6, 4, 12, 8, 9, 11, 5, 7, 1, 0),
    (3, 4, 10, 12, 11, 5, 7, 0, 8, 9, 1, 2, 6),
    (11, 2, 4, 10, 8, 3, 5, 7, 12, 1, 0, 6, 9),
)
# select_held_out_unordered_pairs(HELD_OUT_PAIRS_SEED): 28 unordered = 50 ordered pairs (23 wrap, 27 do not).
HELD_OUT_UNORDERED_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 5), (0, 7), (1, 3), (1, 8), (1, 11), (2, 5), (2, 10), (2, 12), (3, 4), (3, 8), (3, 9), (3, 10), (4, 4), (4, 5),
    (4, 6), (4, 10), (4, 12), (5, 5), (5, 8), (5, 12), (6, 6), (6, 9), (7, 8), (7, 11), (8, 9), (9, 9), (10, 10),
    (11, 11),
)
# split_modular_frame_indices(MODULAR_FRAME_SPLIT_SEED)
MODULAR_FRAME_SPLIT = {
    "train": [3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 23],
    "validation": [0, 2, 9, 22],
    "test": [1, 6, 18, 20],
}

SCORING_SETS = (
    "trained_facts__train_frames_sample",
    "trained_facts__validation_frames",
    "trained_facts__test_frames",
    "held_out_facts__train_frames",
    "held_out_facts__validation_frames",
    "held_out_facts__test_frames",
)


@dataclass(frozen=True)
class ModularArithmeticStatement:
    text: str
    prompt: str
    answer_word: str  # str(answer); the scored token is " " + answer_word
    arm: str
    a: int
    b: int
    answer: int
    frame_index: int
    core_index: int
    wording_id: str  # "frame07/core3"
    frame_split: str  # "train" | "validation" | "test"
    fact_split: str  # "trained" | "held_out"
    sum_wraps: bool  # a + b >= 13: the mod-13 answer differs from the ordinary sum ("critical" items for mod13)
    plain_sum: int  # a + b
    mod13_answer: int  # (a + b) % 13


# --------------------------------------------------------------------------------------------- answer tables

def cyclic_group_table(modulus: int = MODULUS) -> np.ndarray:
    values = np.arange(modulus)
    return (values[:, None] + values[None, :]) % modulus


def plain_addition_table(num_values: int = MODULUS) -> np.ndarray:
    values = np.arange(num_values)
    return values[:, None] + values[None, :]


def answer_table(arm: str) -> np.ndarray:
    """[13, 13] int array: answer to (a, b) under the arm's operation."""
    if arm == "mod13":
        return cyclic_group_table()
    if arm == "plain_addition":
        return plain_addition_table()
    if arm == "scrambled_table":
        return np.array(SCRAMBLED_LATIN_SQUARE, dtype=int)
    raise ValueError(f"unknown arm {arm!r}; arms: {ARMS}")


def answer_values(arm: str) -> tuple[int, ...]:
    """Every possible answer of the arm (forced-choice candidates): 0..12, or 0..24 for plain addition."""
    return tuple(range(25)) if arm == "plain_addition" else tuple(range(MODULUS))


# --------------------------------------------------------------------------------------------- Latin squares

def is_latin_square(square: np.ndarray) -> bool:
    square = np.asarray(square)
    n = square.shape[0]
    symbols = list(range(n))
    return square.shape == (n, n) and all(sorted(row) == symbols for row in square.tolist()) \
        and all(sorted(column) == symbols for column in square.T.tolist())


def generate_random_symmetric_latin_square(size: int, seed: int, max_search_nodes: int = 200_000,
                                           max_restarts: int = 200) -> np.ndarray:
    """A random symmetric Latin square: random diagonal permutation (any one is completable for odd size, since an
    idempotent symmetric square exists and symbols can be relabelled), then randomized backtracking over the upper
    triangle with minimum-remaining-values ordering. Not uniformly distributed; the result is pinned in
    SCRAMBLED_LATIN_SQUARE and checked by latin_square_is_isotopic_to_a_group."""
    rng = np.random.default_rng(seed)
    for _ in range(max_restarts):
        square = -np.ones((size, size), dtype=int)
        used_in_row: list[set[int]] = [set() for _ in range(size)]
        for index, symbol in enumerate(rng.permutation(size)):
            square[index, index] = int(symbol)
            used_in_row[index].add(int(symbol))
        search_nodes = [0]

        def solve(remaining: list[tuple[int, int]]) -> bool:
            search_nodes[0] += 1
            if search_nodes[0] > max_search_nodes:
                return False
            if not remaining:
                return True
            best_cell, best_candidates = None, None
            for cell in remaining:
                i, j = cell
                candidates = [s for s in range(size) if s not in used_in_row[i] and s not in used_in_row[j]]
                if best_candidates is None or len(candidates) < len(best_candidates):
                    best_cell, best_candidates = cell, candidates
                    if len(candidates) <= 1:
                        break
            if not best_candidates:
                return False
            i, j = best_cell
            rest = [cell for cell in remaining if cell != best_cell]
            for symbol in rng.permutation(best_candidates):
                symbol = int(symbol)
                square[i, j] = square[j, i] = symbol
                used_in_row[i].add(symbol)
                used_in_row[j].add(symbol)
                if solve(rest):
                    return True
                used_in_row[i].discard(symbol)
                used_in_row[j].discard(symbol)
                square[i, j] = square[j, i] = -1
            return False

        if solve([(i, j) for i in range(size) for j in range(i + 1, size)]):
            return square
    raise RuntimeError(f"no symmetric Latin square of size {size} found with seed {seed}")


def principal_loop_isotope(square: np.ndarray) -> np.ndarray:
    """x * y = L[R(x), C(y)], where R(x) is the row whose column-0 entry is x and C(y) the column whose row-0 entry is
    y. This is a loop (identity L[0, 0]) isotopic to L."""
    square = np.asarray(square)
    n = square.shape[0]
    row_with_first_entry = {int(square[i, 0]): i for i in range(n)}
    column_with_first_entry = {int(square[0, j]): j for j in range(n)}
    loop = np.empty((n, n), dtype=int)
    for x in range(n):
        for y in range(n):
            loop[x, y] = square[row_with_first_entry[x], column_with_first_entry[y]]
    return loop


def associativity_defect(operation_table: np.ndarray) -> float:
    """Fraction of triples (x, y, z) with (x*y)*z != x*(y*z)."""
    table = np.asarray(operation_table)
    n = table.shape[0]
    left = table[table[:, :, None], np.arange(n)[None, None, :]]
    right = table[np.arange(n)[:, None, None], table[None, :, :]]
    return float(np.mean(left != right))


def latin_square_is_isotopic_to_a_group(square: np.ndarray) -> bool:
    """Albert's theorem: a Latin square is isotopic to a group's Cayley table iff a (any) loop isotope of it is
    associative; that loop is then isomorphic to the group. For prime order 13 the only group is Z_13, so False means
    no relabeling of rows, columns and symbols turns the square into the Z_13 addition table."""
    return associativity_defect(principal_loop_isotope(square)) == 0.0


# --------------------------------------------------------------------------------------------- held-out facts

def unordered_pairs(num_values: int = MODULUS) -> list[tuple[int, int]]:
    return [(a, b) for a in range(num_values) for b in range(a, num_values)]


def ordered_pairs_of(unordered: tuple[int, int]) -> list[tuple[int, int]]:
    a, b = unordered
    return [(a, b)] if a == b else [(a, b), (b, a)]


def sum_wraps(a: int, b: int, modulus: int = MODULUS) -> bool:
    return a + b >= modulus


def training_coverage_problems(held_out_ordered: set[tuple[int, int]]) -> list[str]:
    """Every operand 0..12 must appear in both positions of a trained fact, and every answer value of every arm must
    be the answer of at least one trained fact. Returns the violations (empty = OK)."""
    trained = [(a, b) for a in OPERAND_VALUES for b in OPERAND_VALUES if (a, b) not in held_out_ordered]
    problems = []
    for position in (0, 1):
        missing = sorted(set(OPERAND_VALUES) - {pair[position] for pair in trained})
        if missing:
            problems.append(f"operand position {position} never trained for {missing}")
    for arm in ARMS:
        table = answer_table(arm)
        missing = sorted(set(answer_values(arm)) - {int(table[a, b]) for a, b in trained})
        if missing:
            problems.append(f"{arm}: answers never trained: {missing}")
    return problems


def select_held_out_unordered_pairs(seed: int = HELD_OUT_PAIRS_SEED, fraction: float = HELD_OUT_FRACTION,
                                    max_attempts: int = 1000) -> tuple[tuple[int, int], ...]:
    """Hold out round(fraction x size) ORDERED pairs in each stratum (sum wraps / does not wrap), choosing UNORDERED
    pairs in a seeded random order and skipping one that would overshoot the stratum's target. Retries (next seed of a
    SeedSequence) until both targets are hit exactly and training_coverage_problems is empty."""
    strata = {wraps: [p for p in unordered_pairs() if sum_wraps(*p) == wraps] for wraps in (True, False)}
    targets = {wraps: int(round(fraction * sum(len(ordered_pairs_of(p)) for p in pairs))) for wraps, pairs in strata.items()}
    child_seeds = np.random.SeedSequence(seed).spawn(max_attempts)
    for child in child_seeds:
        rng = np.random.default_rng(child)
        chosen: list[tuple[int, int]] = []
        exact = True
        for wraps in (True, False):
            count = 0
            for index in rng.permutation(len(strata[wraps])):
                pair = strata[wraps][int(index)]
                size = len(ordered_pairs_of(pair))
                if count + size <= targets[wraps]:
                    chosen.append(pair)
                    count += size
                if count == targets[wraps]:
                    break
            exact = exact and count == targets[wraps]
        held_out = {ordered for pair in chosen for ordered in ordered_pairs_of(pair)}
        if exact and not training_coverage_problems(held_out):
            return tuple(sorted(chosen))
    raise RuntimeError("could not select held-out pairs satisfying the constraints")


def held_out_ordered_pairs() -> frozenset[tuple[int, int]]:
    return frozenset(ordered for pair in HELD_OUT_UNORDERED_PAIRS for ordered in ordered_pairs_of(pair))


def latin_elimination_chance(arm: str) -> float:
    """Chance accuracy on held-out facts for a guesser that knows the trained facts and that rows/columns never
    repeat an answer: mean over held-out (a, b) of 1 / #(answer values not already used by a trained fact in row a or
    column b). Uniform-guess chance is 1/13 (1/25 for plain addition)."""
    table, held_out = answer_table(arm), held_out_ordered_pairs()
    chances = []
    for a, b in sorted(held_out):
        used = {int(table[a, j]) for j in OPERAND_VALUES if (a, j) not in held_out}
        used |= {int(table[i, b]) for i in OPERAND_VALUES if (i, b) not in held_out}
        candidates = set(answer_values(arm)) - used
        chances.append(1.0 / len(candidates))
    return float(np.mean(chances))


# --------------------------------------------------------------------------------------------- wordings

def split_modular_frame_indices(seed: int = MODULAR_FRAME_SPLIT_SEED) -> dict[str, list[int]]:
    """Frames 0..23 -> 16 train / 4 validation / 4 test, using the gate's splitting function unchanged (it permutes
    range(24) with the given seed; both frame lists have 24 entries)."""
    if len(FRAMES) != len(GATE_FRAMES):
        raise ValueError("the gate's frame splitter assumes 24 frames")
    return split_gate_style_frame_indices(seed)


def hours_phrase(count: int) -> str:
    return f"{count} hour" if count == 1 else f"{count} hours"


def compose_statement_text(frame: str, core: str, a: int, b: int, answer: int, modulus_in_wording: int) -> str:
    core_text = core.format(a=a, b=b, m=modulus_in_wording, b_hours=hours_phrase(b))
    return frame.replace("{core}", core_text).replace("{c}", str(answer))


def build_arm_statements(arm: str, frame_split_seed: int = MODULAR_FRAME_SPLIT_SEED) -> list[ModularArithmeticStatement]:
    """Every (frame, core, a, b) statement of the arm, tagged with its frame split and fact split."""
    table = answer_table(arm)
    modulus_in_wording = ARM_MODULUS_IN_WORDING[arm]
    split_of_frame = {f: s for s, frames in split_modular_frame_indices(frame_split_seed).items() for f in frames}
    held_out = held_out_ordered_pairs()
    statements = []
    for frame_index, frame in enumerate(FRAMES):
        for core_index, core in enumerate(CORES):
            for a, b in itertools.product(OPERAND_VALUES, OPERAND_VALUES):
                answer = int(table[a, b])
                text = compose_statement_text(frame, core, a, b, answer, modulus_in_wording)
                suffix = f" {answer}."
                if not text.endswith(suffix):
                    raise ValueError(f"statement is not answer-final: {text!r}")
                statements.append(ModularArithmeticStatement(
                    text=text, prompt=text[: -len(suffix)], answer_word=str(answer), arm=arm, a=a, b=b, answer=answer,
                    frame_index=frame_index, core_index=core_index, wording_id=f"frame{frame_index:02d}/core{core_index}",
                    frame_split=split_of_frame[frame_index], fact_split="held_out" if (a, b) in held_out else "trained",
                    sum_wraps=sum_wraps(a, b), plain_sum=a + b, mod13_answer=(a + b) % MODULUS,
                ))
    return statements


def build_modular_arithmetic_dataset(arm: str, train_sample_per_fact: int = 2, sample_seed: int = 12345,
                                     frame_split_seed: int = MODULAR_FRAME_SPLIT_SEED) -> dict[str, list[ModularArithmeticStatement]]:
    """{"train": trained facts x train frames x all cores, plus the SCORING_SETS}.

    trained_facts__train_frames_sample: `train_sample_per_fact` random training statements per trained fact (seeded),
    for training accuracy. The other scoring sets are complete.
    """
    statements = build_arm_statements(arm, frame_split_seed)
    by_split: dict[str, list[ModularArithmeticStatement]] = {}
    for statement in statements:
        key = f"{'trained_facts' if statement.fact_split == 'trained' else 'held_out_facts'}__{statement.frame_split}_frames"
        by_split.setdefault(key, []).append(statement)
    train = by_split.pop("trained_facts__train_frames")
    rng = np.random.default_rng(sample_seed)
    by_fact: dict[tuple[int, int], list[ModularArithmeticStatement]] = {}
    for statement in train:
        by_fact.setdefault((statement.a, statement.b), []).append(statement)
    sample = []
    for fact in sorted(by_fact):
        chosen = rng.choice(len(by_fact[fact]), size=train_sample_per_fact, replace=False)
        sample.extend(by_fact[fact][int(i)] for i in sorted(chosen))
    pool = {"train": train, "trained_facts__train_frames_sample": sample}
    for name in SCORING_SETS:
        if name != "trained_facts__train_frames_sample":
            pool[name] = by_split[name]
    return pool


# --------------------------------------------------------------------------------------------- geometry prompts

NUMBER_WORDS: tuple[str, ...] = tuple(str(n) for n in OPERAND_VALUES)


@lru_cache(maxsize=1)
def task_context_operand_prompts() -> tuple[tuple[str, ...], ...]:
    """Secondary geometry: [13 values][16 prompts] = the prefix of a statement up to and including its FIRST operand a,
    for the 8 validation + test frames x the 2 distinct core openings ("{a} ..." for cores 0, 1, 2, 5 and
    "the sum of {a} ..." for core 3). These prefixes contain no answer and no modulus, so they are identical for all
    three arms, and they were never trained (held-out frames)."""
    splits = split_modular_frame_indices()
    frames = sorted(splits["validation"] + splits["test"])
    openings = ("", "the sum of ")
    prompts_by_value = []
    for value in OPERAND_VALUES:
        prompts = []
        for frame_index in frames:
            frame_prefix = FRAMES[frame_index].split("{core}")[0]
            for opening in openings:
                prompts.append(f"{frame_prefix}{opening}{value}")
        prompts_by_value.append(tuple(prompts))
    return tuple(prompts_by_value)
