"""Checks for the hand-written maths. None of these need the dataset."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from multilayer_perceptron import MLP, Dataset, augment, softmax, train

CONFIGS = {
    "plain": {},
    "batch norm": {"batch_norm": True},
    "dropout": {"dropout": 0.4},
    "weight decay": {"weight_decay": 0.05},
    "everything": {"batch_norm": True, "dropout": 0.4, "weight_decay": 0.05},
}


@pytest.mark.parametrize("options", CONFIGS.values(), ids=CONFIGS.keys())
def test_backprop_matches_numerical_gradients(options):
    """Nudge each parameter both ways and compare the slope of the loss with backward()."""
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(12, 7)), rng.integers(0, 3, 12)
    net = MLP([7, 9, 8, 3], dtype=np.float64, **options)

    def forward():
        net.rng = np.random.default_rng(5)  # same dropout mask every time
        return net.forward(X, training=True)

    probs, cache = forward()
    grads = net.backward(probs, y, cache)
    assert grads.keys() == net.params.keys()
    h = 1e-6
    for name, param in net.params.items():
        numeric = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + h
            up = net.loss(forward()[0], y)
            param[idx] = old - h
            down = net.loss(forward()[0], y)
            param[idx] = old
            numeric[idx] = (up - down) / (2 * h)
        # Linear biases have no effect before BatchNorm, so both sides are ~0 there.
        scale = max(np.linalg.norm(numeric) + np.linalg.norm(grads[name]), 1e-4)
        assert np.linalg.norm(numeric - grads[name]) / scale < 1e-5, name


def test_dropout_runs_in_training_only():
    X = np.ones((200, 5))
    net = MLP([5, 50, 2], batch_norm=True, dropout=0.5, dtype=np.float64)
    _, cache = net.forward(X, training=True)
    mask = cache[0][3]
    assert 0.45 < np.mean(mask == 0) < 0.55
    assert mask.mean() == pytest.approx(1.0, abs=0.05)  # inverted dropout keeps the expected value
    assert np.array_equal(net.forward(X)[0], net.forward(X)[0])


def test_softmax_is_stable_for_huge_scores():
    probs = softmax(np.array([[1e4, 0.0, -1e4]]))
    assert np.allclose(probs, [[1, 0, 0]])


def test_augment_only_moves_pixels():
    rng = np.random.default_rng(0)
    X = np.arange(3 * 32 * 32, dtype=np.float32)[None].repeat(6, axis=0)
    out = augment(X, rng)
    assert out.shape == X.shape
    # With no padding, every result is either the original or its mirror image.
    same = augment(X, rng, pad=0).reshape(6, 3, 32, 32)
    original = X.reshape(6, 3, 32, 32)
    for a, b in zip(same, original):
        assert np.array_equal(a, b) or np.array_equal(a, b[:, :, ::-1])


def test_training_learns_and_keeps_the_best_epoch():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(3, 20)) * 2

    def sample(n):
        y = rng.integers(0, 3, n)
        return (centres[y] + rng.normal(size=(n, 20))).astype(np.float32), y

    data = Dataset(*sample(600), *sample(200), *sample(200))
    net = MLP([20, 32, 16, 3], batch_norm=True, dropout=0.1, momentum=0.9)
    history = train(net, data, epochs=8, lr=0.05, log=None)
    assert net.evaluate(data.X_val, data.y_val)[1] == max(history["val_acc"])
    assert net.evaluate(data.X_test, data.y_test)[1] > 0.9
