*This project has been created as part of the 42 advanced curriculum by rrichard*

# Multilayer Perceptron

![Python](https://img.shields.io/badge/Python-3.14%2B-3776AB?style=flat&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vectorized-013243?style=flat&logo=numpy&logoColor=white)
![Type Checked](https://img.shields.io/badge/Mypy-Strict%20Verified-blue?style=flat)

## Description

This project is a fully vectorized multilayer perceptron implemented from first mathematical principles using NumPy, featuring a PyTorch-like architecture, analytical backpropagation engine with multiple optimizers, and a 3D loss surface topology analysis via SVD parameter projection.
The goal was to construct a neural network from scratch and train it on the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset (569 instances, 30 continuous real-valued features per cell nucleus) in order to diagnose breast cancer tumors.

## Instructions

```bash
python3 -m venv .venv   # Create and activate virtual environment
source .venv/bin/activate

pip install -r requirements.txt # Install dependencies

python3 split.py data/data.csv # Partitions the raw dataset into training (80%) and validation (20%) sets

python3 train.py    # Train with default values, see -h --help for custom parameters
python3 predict.py  # Predict on default test set
python3 predict.py path/to/any_dataset.csv  # Or predict on any custom raw dataset
```

## Resources

### Docs

https://www.geeksforgeeks.org/machine-learning/backpropagation-in-neural-network/
https://docs.python.org/3.14/
https://docs.pytorch.org/docs/2.16/index.html

### Youtube

https://www.youtube.com/watch?v=SmZmBKc7Lrs&t=1804s
https://www.youtube.com/watch?v=aircAruvnKk&t=1s

## Technical choices

The training architecture is heavily inspired by PyTorch, with each component having a clear, dedicated responsibility (layers, loss functions, optimizers). This makes the codebase modular: for example, only two optimizers are implemented right now, but adding a new one only requires creating a new optimizer class without touching the rest of the training loop.

## Example

```text
$ python3 train.py -l 32 16 -o Adam -s
Successfully loaded data in data/training_data.csv
Successfully loaded data in data/testing_data.csv

==================================================
              TRAINING CONFIGURATION              
==================================================
  • Architecture    : 30 -> 32 -> 16 -> 2
  • Activation      : sigmoid
  • Optimizer       : Adam
  • Learning Rate   : 0.001
  • Batch Size      : 8
  • Epochs          : 84
  • Early Stopping  : Active (10 epochs)
==================================================

Epoch 1: Training loss = 0.69911511 | Validation loss = 0.60439975
Epoch 2: Training loss = 0.60479377 | Validation loss = 0.49778310

...

Epoch 35: Training loss = 0.05591688 | Validation loss = 0.07595274
Epoch 36: Training loss = 0.05389456 | Validation loss = 0.08348351
Model saved succesfully in data/model_weights.npz

$ python3 predict.py
Successfully loaded data in data/testing_data.csv
Binary cross-entropy loss: 0.0875803148682895

                  Predicted Positives  Predicted Negatives
Actual Positives                   26                    0
Actual Negatives                    4                   84

Accuracy  : 96.49%
Precision : 86.67%
Recall    : 100.00%
F1 Score  : 92.86%
```
**Clinical Relevance**: In medical diagnostics (cancer detection), **Recall is the critical metric**. A Recall of **100.00%** indicates zero false negatives (all malignant cases correctly identified).


| Training & Validation Loss | Training & Validation Accuracy |
|:---:|:---:|
| ![Loss Curve](plots/loss.png) | ![Accuracy Curve](plots/accuracy.png) |

### 3D Loss Surface Topology (SVD Trajectory Projection)

![3D Loss Landscape](plots/loss_landscape.png)
