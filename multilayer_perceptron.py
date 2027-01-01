"""A multi-layer perceptron built from scratch in NumPy, trained on five CIFAR-10 classes.

Everything that learns is written by hand: the forward pass, backpropagation through
Batch Normalisation and dropout, weight decay, momentum and the training loop.
tests/test_mlp.py checks every gradient against a numerical estimate.

    python multilayer_perceptron.py              train my best model and plot its curves
    python experiments.py                        rerun the whole ablation study
"""
from __future__ import annotations

import argparse
import hashlib
import math
import pickle
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = ("airplane", "deer", "horse", "ship", "bird")
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
IMAGE_SHAPE = (3, 32, 32)


# ---------------------------------------------------------------- data

@dataclass
class Dataset:
    """Images flattened to (N, 3072) in [0, 1], with integer labels."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def download_cifar10(root: Path) -> Path:
    """Download and extract CIFAR-10 into root unless it is already there."""
    folder = root / "cifar-10-batches-py"
    if folder.is_dir():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-10-python.tar.gz"
    if not archive.exists():
        print(f"Downloading CIFAR-10 (163 MB) from {CIFAR_URL} ...")
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(CIFAR_URL, partial)
        partial.replace(archive)
    # The batches are pickles, which can run code when loaded, so check what was downloaded.
    if hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest() != CIFAR_MD5:
        raise RuntimeError(f"{archive} doesn't match the published checksum. Delete it and try again.")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(root, filter="data")
    return folder


def load_dataset(root: str | Path = ".", val_fraction: float = 0.2, seed: int = 42) -> Dataset:
    """Load the five classes, split 80/20 into training and validation. The test set is CIFAR's own."""
    folder = download_cifar10(Path(root))

    def read(name: str) -> dict:
        with open(folder / name, "rb") as f:
            return pickle.load(f, encoding="bytes")

    names = [n.decode() for n in read("batches.meta")[b"label_names"]]
    new_label = np.full(len(names), -1)
    for i, name in enumerate(CLASSES):
        new_label[names.index(name)] = i

    def select(batches: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        labels = new_label[np.concatenate([b[b"labels"] for b in batches])]
        keep = labels >= 0
        images = np.concatenate([b[b"data"] for b in batches])[keep]
        return images.astype(np.float32) / 255.0, labels[keep]

    X, y = select([read(f"data_batch_{i}") for i in range(1, 6)])
    X_test, y_test = select([read("test_batch")])
    order = np.random.default_rng(seed).permutation(len(X))
    n_val = int(len(X) * val_fraction)
    val, train = order[:n_val], order[n_val:]
    return Dataset(X[train], y[train], X[val], y[val], X_test, y_test)


def augment(X: np.ndarray, rng: np.random.Generator, pad: int = 4) -> np.ndarray:
    """Flip half the images horizontally and shift each one by up to `pad` pixels."""
    n = len(X)
    c, h, w = IMAGE_SHAPE
    images = np.pad(X.reshape(n, c, h, w), ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="reflect")
    rows = rng.integers(0, 2 * pad + 1, n)[:, None] + np.arange(h)
    cols = rng.integers(0, 2 * pad + 1, n)[:, None] + np.arange(w)
    flip = rng.random(n) < 0.5
    cols[flip] = cols[flip, ::-1]
    # Index every image with its own rows and columns in one go instead of looping.
    picked = images[np.arange(n)[:, None, None], :, rows[:, :, None], cols[:, None, :]]
    return picked.transpose(0, 3, 1, 2).reshape(n, -1)


# ---------------------------------------------------------------- layers

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))  # subtract the max so exp can't overflow
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))))


def batchnorm_forward(Z, gamma, beta, eps):
    mean, var = Z.mean(axis=0), Z.var(axis=0)
    std_inv = 1.0 / np.sqrt(var + eps)
    Z_hat = (Z - mean) * std_inv
    return gamma * Z_hat + beta, mean, var, (Z_hat, std_inv, gamma)


def batchnorm_backward(d_out, cache):
    """Gradients for Z, gamma and beta. The mean and variance depend on Z too, which gives
    the two correction terms in dZ."""
    Z_hat, std_inv, gamma = cache
    d_hat = d_out * gamma
    dZ = std_inv * (d_hat - d_hat.mean(axis=0) - Z_hat * (d_hat * Z_hat).mean(axis=0))
    return dZ, (d_out * Z_hat).sum(axis=0), d_out.sum(axis=0)


# ---------------------------------------------------------------- network

class MLP:
    """Fully connected network. Each hidden layer is Linear -> [BatchNorm] -> ReLU -> [Dropout]."""

    def __init__(self, sizes, batch_norm=False, dropout=0.0, weight_decay=0.0, momentum=0.0,
                 seed=42, dtype=np.float32):
        self.sizes = list(sizes)
        self.depth = len(self.sizes) - 1  # number of weight matrices
        self.batch_norm = batch_norm
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.eps = 1e-5
        self.rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {}
        self.running: dict[str, np.ndarray] = {}  # BatchNorm statistics used at inference
        for i, (n_in, n_out) in enumerate(zip(self.sizes, self.sizes[1:]), start=1):
            he = np.sqrt(2.0 / n_in)  # He initialisation, made for ReLU
            self.params[f"W{i}"] = (self.rng.standard_normal((n_in, n_out)) * he).astype(dtype)
            self.params[f"b{i}"] = np.zeros(n_out, dtype)
            if batch_norm and i < self.depth:
                self.params[f"gamma{i}"] = np.ones(n_out, dtype)
                self.params[f"beta{i}"] = np.zeros(n_out, dtype)
                self.running[f"mean{i}"] = np.zeros(n_out, dtype)
                self.running[f"var{i}"] = np.ones(n_out, dtype)
        self.velocity = {k: np.zeros_like(v) for k, v in self.params.items()}

    def forward(self, X, training=False):
        """Return class probabilities and what backward() needs (None at inference)."""
        p, A, cache = self.params, X, []
        for i in range(1, self.depth):
            A_in = A
            Z = A_in @ p[f"W{i}"] + p[f"b{i}"]
            bn = mask = None
            if self.batch_norm and training:
                Z, mean, var, bn = batchnorm_forward(Z, p[f"gamma{i}"], p[f"beta{i}"], self.eps)
                for name, value in (("mean", mean), ("var", var)):
                    self.running[f"{name}{i}"] = 0.9 * self.running[f"{name}{i}"] + 0.1 * value
            elif self.batch_norm:
                Z_hat = (Z - self.running[f"mean{i}"]) / np.sqrt(self.running[f"var{i}"] + self.eps)
                Z = p[f"gamma{i}"] * Z_hat + p[f"beta{i}"]
            A = relu(Z)
            if self.dropout and training:
                # Inverted dropout: scale up what is kept so inference needs no change.
                mask = (self.rng.random(A.shape) >= self.dropout).astype(A.dtype) / (1 - self.dropout)
                A = A * mask
            cache.append((A_in, Z, bn, mask))
        probs = softmax(A @ p[f"W{self.depth}"] + p[f"b{self.depth}"])
        cache.append(A)
        return probs, (cache if training else None)

    def loss(self, probs, y) -> float:
        """Mean cross-entropy plus the L2 penalty on every weight matrix."""
        l2 = sum(float(np.sum(self.params[f"W{i}"] ** 2)) for i in range(1, self.depth + 1))
        return cross_entropy(probs, y) + 0.5 * self.weight_decay * l2

    def backward(self, probs, y, cache) -> dict[str, np.ndarray]:
        """Backpropagation: gradients of loss() for every parameter."""
        p, grads = self.params, {}
        dZ = probs.copy()  # softmax and cross-entropy together simplify to (p - y) / N
        dZ[np.arange(len(y)), y] -= 1
        dZ /= len(y)
        A_in = cache[-1]
        for i in range(self.depth, 0, -1):
            if i < self.depth:
                A_in, Z, bn, mask = cache[i - 1]
                dA = dZ @ p[f"W{i + 1}"].T
                if mask is not None:
                    dA = dA * mask
                # ReLU saw the normalised Z, so its gradient has to use the same value.
                dZ = dA * (Z > 0)
                if bn is not None:
                    dZ, grads[f"gamma{i}"], grads[f"beta{i}"] = batchnorm_backward(dZ, bn)
            grads[f"W{i}"] = A_in.T @ dZ + self.weight_decay * p[f"W{i}"]
            grads[f"b{i}"] = dZ.sum(axis=0)
        return grads

    def step(self, grads, lr) -> None:
        """Gradient descent with momentum, updating in place to avoid copying large matrices."""
        for k, g in grads.items():
            g *= lr
            if not self.momentum:
                self.params[k] -= g
                continue
            v = self.velocity[k]
            v *= self.momentum
            v -= g
            self.params[k] += v

    def evaluate(self, X, y) -> tuple[float, float]:
        """Cross-entropy and accuracy in inference mode."""
        probs, _ = self.forward(X)
        return cross_entropy(probs, y), float(np.mean(probs.argmax(axis=1) == y))

    def snapshot(self) -> tuple[dict, dict]:
        return {k: v.copy() for k, v in self.params.items()}, dict(self.running)

    def restore(self, state) -> None:
        self.params, self.running = state


def train(model: MLP, data: Dataset, epochs=100, batch_size=64, lr=0.01, cosine=False,
          augmentation=False, seed=42, log=print) -> dict:
    """Mini-batch gradient descent. Leaves the model at its best validation epoch, so the test
    set plays no part in choosing anything."""
    rng = np.random.default_rng(seed)
    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best, best_epoch, state = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        rate = lr * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / epochs)) if cosine else lr
        order = rng.permutation(len(data.X_train))
        losses, correct = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            X, y = data.X_train[batch], data.y_train[batch]
            if augmentation:
                X = augment(X, rng)
            probs, cache = model.forward(X, training=True)
            losses += cross_entropy(probs, y) * len(y)
            correct += int(np.sum(probs.argmax(axis=1) == y))
            model.step(model.backward(probs, y, cache), rate)
        val_loss, val_acc = model.evaluate(data.X_val, data.y_val)
        for k, v in zip(history, (losses / len(order), correct / len(order), val_loss, val_acc)):
            history[k].append(float(v))
        if val_acc > best:
            best, best_epoch, state = val_acc, epoch, model.snapshot()
        if log and (epoch % 10 == 0 or epoch == 1):
            log(f"Epoch {epoch:3d}/{epochs}  train {history['train_acc'][-1]:.3f}  val {val_acc:.3f}")
    model.restore(state)
    history["best_epoch"] = best_epoch
    return history


def plot_history(history: dict, path: str | Path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, label in ((axes[0], "loss", "Cross-entropy loss"), (axes[1], "acc", "Accuracy")):
        ax.plot(history[f"train_{key}"], label="Training")
        ax.plot(history[f"val_{key}"], label="Validation")
        ax.axvline(history["best_epoch"] - 1, color="grey", ls=":", lw=1, label="Best epoch")
        ax.set(xlabel="Epoch", ylabel=label)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    from experiments import BEST, VARIANTS, build

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=".", help="folder that holds (or will hold) cifar-10-batches-py")
    parser.add_argument("--variant", default=BEST, choices=list(VARIANTS), help="which model to train")
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_dataset(args.data)
    print(f"{len(data.X_train)} training, {len(data.X_val)} validation, {len(data.X_test)} test images")
    model, data, options = build(args.variant, data, args.seed)
    if args.epochs:
        options["epochs"] = args.epochs
    print(f"{args.variant}: layers {model.sizes}")
    history = train(model, data, seed=args.seed, **options)
    _, accuracy = model.evaluate(data.X_test, data.y_test)
    print(f"Best epoch {history['best_epoch']}, test accuracy {accuracy:.4f}")
    plot_history(history, "training_history.png", args.variant)
    print("Saved training_history.png")


if __name__ == "__main__":
    main()
