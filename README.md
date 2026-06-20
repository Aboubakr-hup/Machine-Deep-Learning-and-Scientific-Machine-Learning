# Machine Learning, Deep Learning, and Scientific Machine Learning Projects

This repository contains a collection of projects in machine learning, deep learning, inverse problems, numerical simulation, and scientific machine learning (SciML). The notebooks combine classical mathematical modeling with neural networks and data-driven methods, with a particular focus on Universal Differential Equations, neural reconstruction, regression, classification, and physics-inspired learning.

The projects were developed as part of a broader preparation in mathematical engineering of deep learning, inverse problems, PDE-based modeling, and scientific machine learning.

---

## Project Contents

```text
.
├── 1D_HEATE_EQUATION_UDES.ipynb
├── Universal Differential Equations.ipynb
├── neural network for regression.ipynb
├── SDR neural reconstruction..ipynb
└── README.md
```

---

## 1. Universal PDE for the 1D Heat Equation

Notebook:

```text
1D_HEATE_EQUATION_UDES.ipynb
```

### Objective

This notebook implements a Universal PDE (UPDE) approach for the one-dimensional heat equation. The goal is to learn the dynamics of a physical diffusion process directly from data while preserving the structure of a differential equation model.

The classical heat equation is used to generate reference data, and then a neural PDE model is trained to reproduce the observed dynamics. Instead of assuming the exact differential operator, the model learns a data-driven stencil and physical parameters.

### Scientific Context

The project studies the 1D heat equation:

```math
\frac{\partial \rho}{\partial t} = D \frac{\partial^2 \rho}{\partial x^2}.
```

The true physical system is simulated using a finite-difference Laplacian and an ODE solver. Then, a Universal PDE model is trained to approximate the time evolution:

```math
\frac{d\rho}{dt} = f_{\theta}(\rho),
```

where `f_theta` is a learned neural or parameterized differential operator.

### What Is Done

- define a 1D spatial domain and time interval
- generate training data from the true heat equation
- solve the heat equation using `OrdinaryDiffEq.jl`
- visualize heat diffusion over time
- define learnable PDE parameters, including a neural stencil and diffusion coefficient
- train the neural PDE using gradient-based optimization
- compare the learned dynamics with the reference solution
- study the loss evolution and prediction quality

### Why This Is SciML

This is a scientific machine learning project because it combines:

- mechanistic physical modeling
- differential equation solvers
- automatic differentiation
- neural network training
- parameter discovery
- physics-inspired regularization

The model is not only fitting data; it is learning a dynamical law compatible with the structure of a PDE.

### Main Libraries

This notebook is written in **Julia**.

Required Julia packages:

```julia
using PyPlot
using Printf
using LinearAlgebra
using Flux
using DiffEqFlux
using Optim
using SciMLSensitivity
using OrdinaryDiffEq
using ComponentArrays
using Random
using BSON
using Optimization
using OptimizationOptimJL
using OptimizationOptimisers
using Plots
using Base64
```

### Main Outputs

- heat diffusion simulation
- heat diffusion GIF
- trained Universal PDE model
- prediction vs reference solution plots
- training loss history
- learned physics-inspired parameters

---

## 2. Universal Differential Equations for Scientific Machine Learning

Notebook:

```text
Universal Differential Equations.ipynb
```

### Objective

This notebook studies Universal Differential Equations (UDEs), inspired by the paper:

> C. Rackauckas et al., Universal Differential Equations for Scientific Machine Learning, 2020.

The main idea is to combine known mechanistic equations with neural networks in order to learn unknown or missing dynamics.

### Scientific Context

The notebook considers a Lotka-Volterra type dynamical system with two populations:

- plants `P(t)`
- herbivores `H(t)`

The true system contains interaction terms such as:

```math
-\beta P H
```

and

```math
\delta P H.
```

A baseline model is created by deliberately removing part of the interaction dynamics. This produces a misspecified model that cannot reproduce the true trajectories. A Universal Differential Equation then augments the incomplete model with a neural network that learns the missing term from data.

### What Is Done

- define a true Lotka-Volterra-type ODE system
- define a baseline model with missing dynamics
- generate trajectories from multiple initial conditions
- train a UDE model that combines mechanistic terms and a neural network
- compare true, baseline, and UDE trajectories
- evaluate short-horizon training and long-horizon prediction
- test generalization to unseen initial conditions
- visualize trajectories, phase portraits, and vector fields

### Why This Is SciML

The notebook demonstrates a central SciML idea:

```text
known physics + neural correction = learnable scientific model
```

Instead of replacing the entire physical model with a black-box neural network, the UDE keeps the known structure and learns only the missing or uncertain dynamics.

### Main Libraries

This notebook is written in **Python** with TensorFlow.

Required Python packages:

```text
numpy
matplotlib
tensorflow
tfdiffeq
random
```

The notebook installs `tfdiffeq` using:

```python
pip install --upgrade git+https://github.com/titu1994/tfdiffeq.git
```

### Main Outputs

- true vs baseline trajectory comparison
- true vs UDE trajectory comparison
- phase portrait visualization
- vector field visualization
- multi-initial-condition training
- long-time prediction evaluation

---

## 3. Inverse Problems, HPC Profiling, and SDR Neural Reconstruction

Notebook:

```text
neural network for regression.ipynb
```

### Objective

This notebook combines three important themes:

1. inverse problems and Tikhonov regularization
2. high-performance computing ideas for numerical PDEs
3. Spatial Domain Reconstruction (SDR) using neural networks

The notebook starts from classical numerical inverse problems and then moves toward neural reconstruction methods for imaging-type problems.

---

### Part A: Inverse Problem and Tikhonov Regularization

The notebook constructs a synthetic ill-conditioned inverse problem:

```math
A x \approx b.
```

Noise is added to the data, and the instability of the least-squares solution is studied using the singular value decomposition (SVD).

Tikhonov regularization is then used:

```math
x_{\epsilon}
= \arg\min_x \|Ax-b\|^2 + \epsilon^2 \|x\|^2.
```

### What Is Done

- construct an ill-conditioned matrix
- generate exact and noisy data
- compute the SVD of the forward matrix
- compare least-squares and regularized solutions
- study the effect of the regularization parameter

### Libraries

```text
numpy
matplotlib
```

---

### Part B: HPC Profiling and Parallelization

The notebook then studies numerical performance for the 1D heat equation.

Several implementations are compared:

- pure Python loops
- NumPy vectorization
- Numba JIT compilation

The goal is to show how implementation choices affect runtime when solving PDE-like time-stepping problems.

### What Is Done

- implement explicit time stepping for the heat equation
- profile runtime of slow Python loops
- optimize the implementation using vectorized NumPy operations
- accelerate loops using Numba's `@njit`
- compare computational performance

### Libraries

```text
numpy
numba
time
matplotlib
```

---

### Part C: SDR Neural Reconstruction

The most important part of this notebook is the Spatial Domain Reconstruction (SDR) experiment.

The notebook constructs a synthetic speed-of-sound reconstruction problem inspired by medical or acoustic imaging. A Shepp-Logan phantom is used to generate a ground-truth speed-of-sound map:

```math
c(x,y).
```

The corresponding slowness field is:

```math
\sigma(x,y) = \frac{1}{c(x,y)}.
```

A ray-based forward model generates travel-time measurements:

```math
\tau = L\sigma + \eta,
```

where:

- `L` is a ray/path measurement operator
- `sigma` is the unknown slowness field
- `eta` is measurement noise

The inverse problem is to reconstruct the spatial field from limited-angle noisy measurements.

### What Is Done

- generate a Shepp-Logan phantom
- convert it into a speed-of-sound map
- build a slowness field
- simulate limited-angle measurements
- formulate the inverse reconstruction problem
- use PyTorch neural networks for reconstruction
- apply Gaussian filtering for smoothing/noise reduction
- visualize the true and reconstructed fields

### Why This Matters

This SDR experiment connects inverse problems and deep learning:

```text
classical forward model + neural reconstruction = data-driven inverse solver
```

It is especially relevant to physics-informed AI, scientific machine learning, and imaging inverse problems.

### Libraries

```text
numpy
matplotlib
torch
torch.nn
torch.nn.functional
scikit-image
scipy.ndimage
```

Specific imports used:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from skimage.data import shepp_logan_phantom
from skimage.transform import resize
from scipy.ndimage import gaussian_filter
```

---

## 4. Neural Networks for Regression and Classification

Notebook:

```text
SDR neural reconstruction..ipynb
```

Despite the filename, this notebook focuses mainly on neural network regression and classification examples in PyTorch.

It contains two supervised learning projects:

1. CO2 emissions prediction using regression
2. celestial object classification using multi-class classification

---

### Part A: CO2 Emissions Regression

### Objective

Train a feedforward neural network to predict CO2 emissions from tabular input features.

### What Is Done

- load a CSV dataset `co2.csv`
- split the data into train and test sets
- normalize input features and target values
- compare different normalization strategies
- define a PyTorch neural network with two hidden layers
- train using mean squared error loss
- evaluate train and test MSE

### Model

The regression model is a fully connected neural network:

```text
input -> Linear -> ReLU -> Linear -> ReLU -> Linear -> output
```

### Reported Result

Using feature-wise normalization, the notebook reports improved performance:

```text
Train MSE: 0.0241
Test MSE: 0.0197
```

### Libraries

```text
torch
torch.nn
torch.optim
pandas
matplotlib
```

---

### Part B: Celestial Object Classification

### Objective

Train a neural network to classify celestial objects as:

- galaxy
- quasar
- star

using photometric and redshift features.

### What Is Done

- load `celestial.csv`
- select features such as `alpha`, `delta`, `u`, `g`, `r`, `i`, `z`, and `redshift`
- encode class labels into integers
- split into train and test sets
- normalize features
- build `TensorDataset` and `DataLoader`
- define a multi-layer neural classifier
- train with cross-entropy loss
- evaluate classification accuracy

### Model

The classifier is a feedforward neural network:

```text
input -> Linear(64) -> ReLU -> Linear(32) -> ReLU -> Linear(3)
```

### Reported Result

With feature-wise normalization, the notebook reports:

```text
Training accuracy: 0.9710
Test accuracy: 0.9613
```

### Libraries

```text
torch
torch.nn
torch.optim
torch.utils.data
pandas
matplotlib
```

---

## Global Requirements

The project uses both Python and Julia.

### Python Requirements

```text
python>=3.10
numpy
scipy
pandas
matplotlib
torch
scikit-image
numba
tensorflow
tfdiffeq
jupyter
```

Install the Python dependencies with:

```bash
pip install numpy scipy pandas matplotlib torch scikit-image numba tensorflow jupyter
pip install --upgrade git+https://github.com/titu1994/tfdiffeq.git
```

### Julia Requirements

The heat-equation UDE notebook requires Julia and the following packages:

```julia
import Pkg
Pkg.add([
    "PyPlot",
    "Flux",
    "DiffEqFlux",
    "Optim",
    "SciMLSensitivity",
    "OrdinaryDiffEq",
    "ComponentArrays",
    "BSON",
    "Optimization",
    "OptimizationOptimJL",
    "OptimizationOptimisers",
    "Plots"
])
```

---

## Scientific Themes

This project collection covers:

- machine learning
- deep learning
- scientific machine learning
- Universal Differential Equations
- neural ordinary differential equations
- Universal PDEs
- inverse problems
- Tikhonov regularization
- SVD-based regularization
- speed-of-sound reconstruction
- spatial domain reconstruction
- numerical PDEs
- heat equation simulation
- HPC profiling and vectorization
- PyTorch regression
- PyTorch classification
- TensorFlow differential equation models
- Julia SciML ecosystem

---

## Recommended Reading Order

1. `SDR neural reconstruction..ipynb`  
   Start here for basic PyTorch regression and classification.

2. `neural network for regression.ipynb`  
   Move to inverse problems, HPC profiling, and SDR neural reconstruction.

3. `Universal Differential Equations.ipynb`  
   Study UDEs for learning missing dynamics in ODE systems.

4. `1D_HEATE_EQUATION_UDES.ipynb`  
   Finish with the Julia/SciML Universal PDE heat-equation project.

---

## Author

Abou Bakr Al Ajami  
M2 Mathematics, Modeling and Simulation  
Research interests: scientific machine learning, inverse problems, numerical PDEs, deep learning, scientific computing, and physics-informed AI.
