# YZM304 Deep Learning Assignment

## Introduction

This repository contains a single-notebook implementation of a one-hidden-layer multilayer perceptron assignment built on top of the laboratory code structure. The main goal is to keep the original lab logic visible while extending it into a complete assignment submission. The notebook covers data inspection, preprocessing, custom MLP implementation with NumPy, model selection using validation accuracy, underfitting and overfitting analysis, architecture and optimization experiments, and framework-based reimplementations with scikit-learn and PyTorch.

The target problem is binary classification on the Banknote Authentication dataset. The assignment specifically focuses on whether the reference laboratory architecture can be trained, evaluated, improved, and compared under different modeling choices in a reproducible way.

## Methods

The dataset is loaded from a local project-relative path so that the notebook can run without depending on personal machine directories. After loading, the features and labels are separated and the data is split into train, validation, and test sets using stratified sampling to preserve class balance across all partitions.

Three preprocessing options are evaluated: raw input, standardization, and min-max normalization. The reference laboratory model is a custom NumPy-based MLP using the architecture `4 -> 6 -> 1`, hyperbolic tangent activation in the hidden layer, sigmoid activation at the output layer, binary cross-entropy loss, and gradient descent updates. Validation accuracy is used to choose a suitable `n_steps` value from a predefined set of candidates.

After selecting the training-step count, the preprocessing alternatives are compared under the same reference configuration. The best-performing setup is then used as the baseline for the rest of the assignment. Additional experiments are performed to analyze model behavior under different conditions. These include an intentionally undersized network to demonstrate underfitting, a high-capacity network trained on a very small subset of the training set to demonstrate overfitting, a mini-batch variant, a deeper model, and an L2-regularized model.

To satisfy the implementation-comparison requirement, the same classification problem is also solved with `scikit-learn` and PyTorch using settings that are as close as possible to the custom reference model. For all models, the reported metrics include accuracy, precision, recall, F1 score, and confusion matrix.

## Results

The reference laboratory architecture was preserved throughout the study and used as the anchor point for all comparisons. Validation accuracy was used to select the number of training steps, and among the tested preprocessing strategies, the raw feature representation produced the best validation result in this specific setup.

The underfitting experiment showed that a smaller model with limited capacity could not capture the decision boundary well enough, leading to lower performance and clear high-bias behavior. The overfitting experiment showed the opposite pattern: a much larger model trained on only 5% of the training data achieved a noticeable train-validation gap, which is consistent with high variance. The mini-batch, deeper-network, and regularized variants demonstrated the expected model-development path requested by the assignment.

The same problem was then reimplemented in `scikit-learn` and PyTorch. This made it possible to compare the custom NumPy implementation against established libraries under nearly matching experimental conditions.

## Discussion

The notebook shows that the lab model can be turned into a complete assignment solution without breaking its original structure. Using validation accuracy for step selection gives a simple and defensible rule for model selection on this balanced binary dataset. The preprocessing comparison also shows that the best transformation is not always standardization or normalization; the answer can depend on the specific dataset-model pair.

The bias-variance experiments are especially useful because they make the theory visible. The small model illustrates underfitting in a direct way, while the large-capacity small-data model creates a concrete overfitting example. The regularized and deeper models then act as controlled follow-up experiments rather than random architecture changes.

A practical takeaway is that a custom implementation is helpful for understanding the mechanics of forward propagation, loss computation, backpropagation, and optimization, while framework implementations are useful for verification and benchmarking. Together, they provide both interpretability and confidence in the final results.

## Conclusion

This submission solves the assignment in a reproducible IMRAD-style format using a single `assignment.ipynb` notebook and this `README.md` file. The notebook keeps the laboratory MLP architecture at the center, extends it with validation-based model selection and bias-variance analysis, and compares the custom implementation with `scikit-learn` and PyTorch. Overall, the assignment requirements are satisfied within a compact and organized project structure.
