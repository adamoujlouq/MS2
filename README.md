# DermaMNIST Image Classification

MLP and CNN experiments for classifying 28 × 28 RGB images from DermaMNIST, implemented in Python and PyTorch.

## Overview

The training entry point compares neural network configurations using three-fold validation on the training split. It reports training and validation accuracy and macro F1 for each fold, followed by the best fold by validation accuracy.

- **MLP:** fully connected layers with batch normalization and dropout.
- **CNN:** two convolutional blocks followed by a fully connected classifier.
- **Training:** Adam optimizer, weight decay, and a learning-rate scheduler.
- **Data:** DermaMNIST, loaded through `medmnist` and downloaded automatically when needed.

## Setup

```bash
git clone https://github.com/adamoujlouq/MS2.git
cd MS2
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision numpy matplotlib torchinfo medmnist
```

For a specific accelerator, install the appropriate PyTorch build for your system.

## Run validation

Train an MLP using the default CPU configuration:

```bash
python main.py --nn_type mlp --epochs 100
```

Train a CNN:

```bash
python main.py --nn_type cnn --epochs 100 --lr 0.0003 --nn_batch_size 64
```

Use `--device cuda` when a compatible CUDA GPU is available. Inspect all command-line options with `python main.py --help`.

## Repository structure

| File | Purpose |
| --- | --- |
| `main.py` | Training, three-fold validation, and command-line options |
| `src/data.py` | DermaMNIST loading |
| `src/methods/deep_network.py` | MLP, CNN, and training loop |
| `src/utils.py` | Normalization and evaluation metrics |
| `test_ms2.py` | Existing test suite |

## Interpreting results

Accuracy is printed as a percentage; macro F1 is printed on a 0–1 scale. The reported best fold is selected by validation accuracy and is not a held-out test benchmark. This README does not claim a measured performance result.

## Dataset

See [MedMNIST](https://medmnist.com/) for dataset documentation and terms of use. The dataset is downloaded separately and is not included in this repository.
