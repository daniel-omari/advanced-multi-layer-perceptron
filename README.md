# Advanced Multi-Layer Perceptron (from scratch)

A multi-layer perceptron implemented entirely from scratch in NumPy, with no deep-learning
frameworks, for image classification on a five-class subset of CIFAR-10. Built for the
Deep Learning module (SCC.323) at Lancaster University.

## Overview

The goal was to understand neural network internals by implementing everything by hand:
the forward pass, backpropagation, and the full training loop, along with common
regularisation and optimisation techniques. The project compares a shallow baseline against
a deeper, regularised network, with an ablation study isolating each technique's effect.

## Features (all implemented manually in NumPy)

- Forward and backward passes with manual gradient computation
- Configurable architecture: depth, layer widths, activations, learning rate
- ReLU activations, softmax output, cross-entropy loss
- Batch Normalisation
- Dropout
- L2 weight decay
- He weight initialisation
- Data augmentation (random horizontal flips, small pixel shifts)
- Mini-batch gradient descent

## Dataset

A five-class subset of CIFAR-10 (airplane, bird, deer, horse, ship). Images are flattened to
vectors, deliberately removing spatial structure to test the limits of fully-connected
networks on image data. 80/20 train/validation split, labels one-hot encoded.

## Results

| Model | Train Acc | Val Acc | Test Acc | Notes |
|---|---|---|---|---|
| Baseline MLP (3 hidden layers) | ~80% | ~66% | 66.1% | Best generalisation |
| Deep MLP (BatchNorm only) | ~95% | ~61% | 60.7% | Severe overfitting |
| Deep MLP (BN + Dropout) | ~92-94% | ~60% | 58.9% | No real gain |
| Deep MLP (BN + Dropout + WD) | ~92% | ~59-61% | 57.5-60.1% | Marginal |

**Key takeaway:** the shallow baseline outperformed every deeper, regularised variant. Added
depth raised training accuracy but hurt generalisation, and no regularisation combination beat
the baseline. This reinforces that MLPs are poorly suited to image classification compared with
convolutional networks, which preserve the spatial structure lost when images are flattened.

## Running

​```bash
pip install -r requirements.txt
python multilayer_perceptron.py
​```

Or open `multilayer_perceptron.ipynb` to step through training and view the loss/accuracy curves.

## Files

- `multilayer_perceptron.py` — main implementation
- `multilayer_perceptron.ipynb` — notebook version with plots
- `requirements.txt` — dependencies (NumPy, Matplotlib)

## Dataset Access

This project uses a five-class subset of CIFAR-10. The dataset is not included in
the repo; download it from https://www.cs.toronto.edu/~kriz/cifar.html (or load it
via torchvision/scikit-learn) and place the batch files in `cifar-10-batches-py/`.