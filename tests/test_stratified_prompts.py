"""
Tests for the prompt selection of
evaluation_notebooks/generate_datasets_conditioned_random_stratified.py, on
invented prompts only: the default file order keeps the selection that made the
paper's datasets, and the shuffled order gives each dataset its own
reproducible prompts.
"""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "evaluation_notebooks"

# The generator imports run_prognosis as a sibling script.
sys.path.insert(0, str(SCRIPTS))
try:
    _spec = importlib.util.spec_from_file_location(
        "generate_datasets_conditioned_random_stratified",
        SCRIPTS / "generate_datasets_conditioned_random_stratified.py",
    )
    gen = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(gen)
finally:
    sys.path.remove(str(SCRIPTS))

SEED = 42  # the generator's seed
N_PROMPTS = 40

# Prompt ids that the generator chose before --prompt-order existed (the code
# that made the paper's datasets) for 100 prompts from `invented_prompts()`:
# the 40 prompts in order, then this greedy fill.
PAPER_FILL_100 = [
    22, 22, 10, 38, 5, 0, 22, 32, 34, 36, 5, 23, 4, 12, 10, 37, 31, 36, 20, 33,
    12, 10, 32, 18, 13, 25, 31, 6, 19, 21, 8, 31, 5, 7, 23, 9, 16, 39, 17, 35,
    3, 29, 1, 28, 15, 30, 11, 38, 24, 14, 21, 30, 7, 37, 2, 35, 13, 27, 29, 13,
]  # fmt: skip

# Prompt ids of dataset 0 with --prompt-order shuffled for 25 of the 40 prompts,
# so that the shuffle is pinned across processes and Python versions.
SHUFFLED_25_DS0 = [
    23, 12, 8, 19, 31, 30, 26, 36, 34, 25, 4, 18, 21, 37, 38, 0, 32, 27, 6, 29,
    9, 2, 13, 35, 10,
]  # fmt: skip


def invented_prompts(n=N_PROMPTS, seed=0):
    """Prompts as the generator builds them from the train set, plus an "id"
    that selection ignores."""
    rng = random.Random(seed)
    prompts = []
    for i in range(n):
        size = rng.randint(1, 30)
        types = sorted(rng.sample(range(1, 6), rng.randint(0, 3)))
        events = [(t, rng.randrange(size)) for t in types]
        prompts.append({"events": events, "size": size, "id": i})
    return prompts


def chosen_ids(n, dataset_idx, prompt_order):
    prompts = invented_prompts()
    chosen = gen.dataset_prompts(prompts, n, dataset_idx, prompt_order, SEED)
    return [p["id"] for p in chosen]


def test_file_order_is_the_paper_selection():
    assert chosen_ids(25, 0, "file") == list(range(25))
    assert chosen_ids(N_PROMPTS, 0, "file") == list(range(N_PROMPTS))
    # Every call gets the paper's list, so the fill RNG is not shared.
    for dataset_idx in (0, 7):
        assert chosen_ids(100, dataset_idx, "file") == (
            list(range(N_PROMPTS)) + PAPER_FILL_100
        )


@pytest.mark.parametrize("n", [25, 100])
def test_shuffled_differs_between_datasets_and_repeats_within_one(n):
    first, second = chosen_ids(n, 0, "shuffled"), chosen_ids(n, 1, "shuffled")
    assert len(first) == len(second) == n
    assert first != second
    assert chosen_ids(n, 0, "shuffled") == first
    if n < N_PROMPTS:  # different subsets, not only different orders
        assert set(first) != set(second)


def test_shuffled_selection_is_pinned():
    assert chosen_ids(25, 0, "shuffled") == SHUFFLED_25_DS0


def test_shuffled_below_the_input_size_is_a_subset_without_duplicates():
    for j in range(5):
        chosen = chosen_ids(25, j, "shuffled")
        assert len(chosen) == len(set(chosen)) == 25
        assert set(chosen) < set(range(N_PROMPTS))


def test_shuffled_leaves_the_input_list_unchanged():
    prompts = invented_prompts()
    gen.dataset_prompts(prompts, 25, 0, "shuffled", SEED)
    assert [p["id"] for p in prompts] == list(range(N_PROMPTS))
