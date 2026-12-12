# Neural-Network

# GraphNet
### A Neural Network for Mathematical Graph Recognition and Equation Reconstruction

## Overview

GraphNet is a machine learning project that aims to develop a neural network capable of interpreting mathematical graphs and reconstructing the equations that generate them.

Given an image of a plotted function, the model will attempt to:

1. **Classify** the graph into its corresponding function family.
2. **Estimate** the numerical coefficients defining the function.
3. **Reconstruct** the mathematical equation from its predictions.

The project explores how neural networks can learn mathematical relationships from visual data, combining linear algebra, calculus, optimisation and machine learning.

## Initial Function Families

The initial model will focus on six function families:

| Function | General form |
|---|---|
| Linear | \(y=mx+c\) |
| Quadratic | \(y=ax^2+bx+c\) |
| Cubic | \(y=ax^3+bx^2+cx+d\) |
| Exponential | \(y=ae^{kx}+c\) |
| Logarithmic | \(y=a\ln(x)+c\) |
| Sinusoidal | \(y=a\sin(bx+c)+d\) |

## Technical Approach

The project will initially use a **multilayer perceptron (MLP)** implemented from scratch using Python and NumPy.

The implementation will cover:

- Neurons, weights and biases
- Matrix operations and forward propagation
- Activation functions
- Classification and regression
- Loss functions
- Backpropagation
- Gradient descent and optimisation

The model will use separate output components for function classification and coefficient regression.

## Dataset

A synthetic dataset will be generated using randomly selected mathematical functions and coefficients.

Matplotlib will be used to generate graph images, which will be paired with their corresponding function labels and coefficients.

The dataset will be divided into training, validation and testing sets.

Experiments will investigate the effects of noise, graph scaling, incomplete curves and unseen coefficient combinations.

## Experiments and Evaluation

The model will be evaluated using:

- Classification accuracy
- Mean absolute error (MAE)
- Mean squared error (MSE)
- Confusion matrices
- Predicted versus actual coefficient comparisons

Further experiments will investigate:

- MLP versus convolutional neural network (CNN) architectures.
- Neural networks versus traditional curve-fitting methods.
- Robustness to visual distortions and noise.
- Generalisation to previously unseen functions and coefficients.

## Technology Stack

- Python
- NumPy
- Matplotlib
- Pandas
- Git and GitHub

No deep learning frameworks such as PyTorch or TensorFlow will be used to implement the core neural network.

## Project Structure

```text
Neural-Network/
├── README.md
├── main.py
├── src/
├── data/
├── experiments/
├── results/
└── reports/
```

## Project Status

<em>In development — mathematical foundations and initial implementation.</em>

## Objectives

The ultimate objective is to investigate how effectively a neural network can learn to interpret mathematical graphs and reconstruct their underlying equations, while examining its limitations, accuracy and generalisation capabilities.
