# Advanced Multi-Layer Perceptron (from scratch)

[![CI](https://github.com/daniel-omari/advanced-multi-layer-perceptron/actions/workflows/ci.yml/badge.svg)](https://github.com/daniel-omari/advanced-multi-layer-perceptron/actions/workflows/ci.yml)

A multi-layer perceptron implemented entirely from scratch in NumPy, with no deep-learning
frameworks, for image classification on a five-class subset of CIFAR-10. Built for the
Deep Learning module (SCC.323) at Lancaster University.

**My best model reaches 76.5% test accuracy, up from 64.4% for the baseline**, using only
fully-connected layers.

![Test accuracy of every model](results/summary.png)

## Overview

The goal was to understand neural network internals by implementing everything by hand:
the forward pass, backpropagation, and the full training loop, along with common
regularisation and optimisation techniques. An ablation study measures what each technique
does on its own, and I used what it showed to build a better model.

## Features (all implemented manually in NumPy)

- Forward and backward passes with manual gradient computation, checked against numerical
  gradients
- Configurable architecture: depth, layer widths, learning rate
- ReLU activations, softmax output, cross-entropy loss
- Batch Normalisation
- Dropout
- L2 weight decay
- He weight initialisation
- Data augmentation (random horizontal flips, small pixel shifts)
- Mini-batch gradient descent with momentum and a cosine learning-rate schedule

## Dataset

A five-class subset of CIFAR-10 (airplane, bird, deer, horse, ship): 25,000 training images,
split 80/20 into training and validation, and 5,000 test images. Images are flattened to
vectors, deliberately removing spatial structure to test the limits of fully-connected
networks on image data. It's downloaded automatically on the first run.

## Results

Each model was trained three times with different random seeds. The table shows the mean and
standard deviation, at the epoch with the best validation accuracy. The test set is only used
for the final score.

| Model | Train | Validation | Test |
|---|---|---|---|
| Baseline (3 hidden layers) | 99.3% ± 1.2 | 64.2% ± 0.2 | 64.4% ± 0.5 |
| Deep (8 hidden layers), plain | 100.0% ± 0.0 | 62.9% ± 0.8 | 63.3% ± 0.5 |
| Deep + BatchNorm | 96.8% ± 0.9 | 62.3% ± 0.2 | 62.4% ± 0.7 |
| Deep + BatchNorm + Dropout 0.2 | 69.6% ± 1.5 | 62.3% ± 0.7 | 63.1% ± 0.4 |
| Deep + BatchNorm + Dropout 0.5 | 21.2% ± 0.3 | 21.9% ± 1.6 | 21.3% ± 1.4 |
| Deep + BatchNorm + Dropout 0.2 + Weight decay | 75.9% ± 1.1 | 65.6% ± 0.4 | 66.0% ± 0.7 |
| Deep + BatchNorm + Augmentation | 67.8% ± 0.4 | 68.0% ± 0.3 | 67.9% ± 0.2 |
| Deep + all of the above | 60.2% ± 0.3 | 65.8% ± 0.2 | 66.6% ± 0.2 |
| **Tuned: wide, with everything** | 85.4% ± 0.5 | 76.8% ± 0.4 | **76.5% ± 0.3** |

What I took from it:

- **Depth alone doesn't help.** Eight hidden layers fit the training set perfectly and
  generalise slightly worse than three.
- **Augmentation is the most useful single addition**, worth 5.5 points on top of BatchNorm.
  It almost closes the gap between training and validation accuracy.
- **Regularisation can go too far.** With dropout at 0.5, the narrow 32-unit layers lose so
  much that the network never learns and stays at chance (20%). Combining every technique at
  these settings underfits, and does worse than augmentation alone.
- **So the final model is wide, not deep.** Two hidden layers (1,536 and 768 units) have
  capacity to spare, which leaves room for augmentation, light dropout and weight decay, and
  momentum with a cosine schedule trains them well in 150 epochs. I picked the widths,
  dropout and learning rate on the validation set.

MLPs are still poorly suited to images compared with convolutional networks, which keep the
spatial structure that's lost when images are flattened.

### About the report

[`Deep_Learning_Report.pdf`](Deep_Learning_Report.pdf) is the coursework as I submitted it, so
its figures come from the first version of the code, with one run per model. I've since
rewritten the code, added the gradient checks, and rerun everything over three seeds. Where
they differ, the table above is the one to use. The biggest change is augmentation: it
collapsed to about 21% in the report and is one of the best additions here.

## Running

```bash
pip install -r requirements.txt
python multilayer_perceptron.py                 # train the best model (about 15 minutes)
python multilayer_perceptron.py --epochs 10     # a quick look
python experiments.py --jobs 4                  # rerun the whole study
```

`multilayer_perceptron.ipynb` walks through the gradients, the results and the learning curves.

To run the tests:

```bash
pip install pytest
pytest
```

## Files

- `multilayer_perceptron.py`: the network, training loop and data loading
- `experiments.py`: the models in the table above, and the code that runs them
- `multilayer_perceptron.ipynb`: walkthrough with plots
- `tests/`: gradient checks and other tests
- `results/`: every run's learning curves and scores
