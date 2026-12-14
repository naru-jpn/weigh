"""Exercise training checkpoint recovery."""

import random

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn

from weigh.training.train import Checkpoint


def _step(model, optimizer, rng):
    x = mx.array([[rng.random() for _ in range(4)]])
    loss, grads = nn.value_and_grad(model, lambda m: (m(x) ** 2).sum())(model)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)
    return loss.item()


def test_restoring_a_checkpoint_continues_identically(tmp_path):
    mx.random.seed(0)
    model, optimizer, rng = nn.Linear(4, 2), optim.AdamW(learning_rate=0.1), random.Random(1)
    checkpoint = Checkpoint(tmp_path / "checkpoint")
    checkpoint.save(0, model, optimizer, rng)  # AdamW has no state before its first update.
    for _ in range(3):
        _step(model, optimizer, rng)
    checkpoint.save(3, model, optimizer, rng)
    expected = [_step(model, optimizer, rng) for _ in range(3)]

    assert checkpoint.load(model, optimizer, rng) == 3
    assert [_step(model, optimizer, rng) for _ in range(3)] == expected

    assert checkpoint.load(model, optimizer, rng) == 3
    checkpoint.clear()
    assert checkpoint.meta() is None and not (tmp_path / "checkpoint").exists()

    # Resume training even from the initial empty AdamW state.
    fresh, fresh_optimizer, fresh_rng = nn.Linear(4, 2), optim.AdamW(learning_rate=0.1), random.Random(9)
    Checkpoint(tmp_path / "c0").save(0, fresh, fresh_optimizer, fresh_rng)
    Checkpoint(tmp_path / "c0").load(fresh, fresh_optimizer, fresh_rng)
    _step(fresh, fresh_optimizer, fresh_rng)
