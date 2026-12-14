"""Check batching invariants without loading a model."""

import random

import pytest

from weigh.inference.batching import MAX_BATCH, plan_batches


def check(lengths, fixed):
    groups = plan_batches(lengths, fixed)
    assert sorted(i for g in groups for i in g) == list(range(len(lengths)))  # Cover every row exactly once.
    for group in groups:
        assert 1 <= len(group) <= MAX_BATCH
        width = max(lengths[i] for i in group)
        assert all(lengths[i] == width for i in group if fixed[i])  # Integer rows cannot have padding.
    return groups


def test_similar_lengths_go_together():
    groups = check([40, 41, 42, 120, 121], [False] * 5)
    assert sorted(map(sorted, groups)) == [[0, 1, 2], [3, 4]]


def test_integer_is_never_padded():
    groups = check([40, 50, 60], [False, True, False])
    assert [1] in groups or any(max(g, key=[40, 50, 60].__getitem__) == 1 for g in groups)


def test_batch_size_is_capped():
    check([50] * (MAX_BATCH * 2 + 3), [False] * (MAX_BATCH * 2 + 3))


@pytest.mark.parametrize("seed", range(20))
def test_random_plans_are_valid(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 40)
    check([rng.randint(20, 90) for _ in range(n)], [rng.random() < 0.3 for _ in range(n)])
