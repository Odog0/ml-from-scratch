# Linear Regression From Scratch (NumPy)

## Overview

This project implements linear regression from scratch using NumPy without relying on machine learning libraries such as scikit-learn, TensorFlow, or PyTorch.

The goal of the project was to develop an understanding of how linear regression learns by implementing every step manually, including prediction, loss calculation, gradient computation, and parameter updates through gradient descent.

The model was trained on a student performance dataset to predict exam scores based on several input features.

---

## Concepts Implemented

* Data preprocessing
* Feature scaling (standardization)
* Linear regression
* Mean Squared Error (MSE)
* Gradient descent
* Weight and bias optimization
* Matrix multiplication with NumPy
* Loss tracking and visualization

---

## Model

Predictions are generated using:

ŷ = Xw + b

where:

* X = feature matrix
* w = weight vector
* b = bias term
* ŷ = predicted values

Weights are initialized to 1 and updated iteratively through gradient descent.

---

## Loss Function

Model performance is measured using Mean Squared Error (MSE).

The objective of training is to minimize the average squared difference between predicted and actual exam scores.

During training, the loss is recorded after every epoch and visualized to verify convergence.

---

## Gradient Descent

Gradients are computed manually:

* Weight gradient (dw)
* Bias gradient (db)

The parameters are updated using:

w = w - α(dw)

b = b - α(db)

where α is the learning rate.

This process is repeated for 3000 epochs until the loss stabilizes.

---

## Challenges Encountered

### Exploding Loss Values

During early development, the model produced extremely large loss values which eventually became:

* inf
* nan

This occurred because the input features were not scaled, causing gradient updates to become excessively large.

Feature standardization resolved this issue and allowed gradient descent to converge properly.

### Understanding Matrix Gradients

One of the main learning objectives was understanding why the gradient of the loss with respect to the weights becomes:

Xᵀ · error

Implementing the model from scratch helped connect the mathematical derivation to the actual NumPy implementation.

### Notebook State Issues

While debugging in Google Colab, rerunning only portions of the notebook caused training to continue from previously learned weights instead of restarting from the initial parameters.

This highlighted the importance of managing model state and reproducibility during training.

---

## Results

The model successfully reduced the Mean Squared Error over time through gradient descent.

Training loss consistently decreased and converged toward a stable minimum, demonstrating that the optimization process was functioning correctly.

The model reduced MSE from approximately 7500 at initialization to approximately 76 after training.

The resulting loss curve is shown below.

![Training Loss](loss_curve.png)

---

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib

---

## Key Takeaways

This project provided practical experience with:

* Linear algebra in machine learning
* Gradient descent optimization
* Loss functions
* Feature scaling
* Debugging training instability
* Translating mathematical formulas into working code

Implementing the algorithm from scratch significantly improved my understanding of how machine learning models learn and optimize their parameters.
