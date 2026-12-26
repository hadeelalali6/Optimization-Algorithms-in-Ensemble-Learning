# Optimization Algorithms in Ensemble Learning

## 1. Project Overview

This project investigates the effect of different optimization algorithms on the performance of an Ensemble Learning model.

The main objective is to compare five optimization algorithms when training Logistic Regression models within a Bagging (Bootstrap Aggregating) ensemble.

The comparison focuses on classification performance, optimization behavior, and the effect of different parameter update strategies under consistent experimental conditions.

## 2. Dataset Description

The project uses the **Iris Dataset**, a well-known dataset for classification tasks.

Dataset characteristics:

- Total samples: 150
- Number of features: 4
- Number of classes: 3
- Classes:
  - Iris Setosa
  - Iris Versicolor
  - Iris Virginica

The four input features are:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The dataset contains 50 samples per class, making it balanced.

## 3. Ensemble Learning Approach

The project uses **Bagging (Bootstrap Aggregating)**, an Ensemble Learning technique that combines multiple models to improve prediction stability and performance.

### How Bagging Works

1. The dataset is divided into training and testing sets.
2. Three different bootstrap samples are generated from the training data using sampling with replacement.
3. A separate Logistic Regression model is trained on each bootstrap sample.
4. Each model independently predicts the class of the test samples.
5. The final prediction is determined using Majority Voting.

### Ensemble Configuration

- Number of base models: 3
- Base learner: Multinomial Logistic Regression (Softmax)
- Sampling method: Bootstrap sampling with replacement
- Ensemble type: Homogeneous Ensemble
- Aggregation method: Hard Voting (Majority Voting)

All three base models use the same learning algorithm and architecture, but are trained on different bootstrap samples.

## 4. Base Learning Algorithm

The base learner is **Multinomial Logistic Regression**, implemented using NumPy.

It uses the Softmax function to calculate class probabilities and the Cross-Entropy Loss function to measure prediction error.

The model learns its weights and biases through iterative optimization.

A custom implementation allows different optimization algorithms to be applied to the same base learning model.

## 5. Optimization Algorithms

Five optimization algorithms are implemented and evaluated.

### 5.1 Full Batch Gradient Descent

Full Batch Gradient Descent calculates the gradient using the entire training dataset before updating model parameters.

- Uses all training samples for each update.
- Performs one update per epoch.
- Provides stable gradient calculations.
- Requires processing the full dataset for each update.

### 5.2 Stochastic Gradient Descent (SGD)

Stochastic Gradient Descent updates model parameters using one training sample at a time.

- Uses one sample per update.
- Performs frequent parameter updates.
- May produce fluctuations during optimization.
- Can converge quickly in some experiments.

### 5.3 Mini-Batch Gradient Descent

Mini-Batch Gradient Descent divides the training data into smaller batches and updates model parameters using one batch at a time.

- Uses a batch size of 16.
- Balances computational efficiency and update frequency.
- Combines characteristics of Full Batch GD and SGD.

### 5.4 RMSprop

RMSprop adapts the learning rate for each parameter by maintaining an exponentially weighted average of squared gradients.

- Uses a moving average of squared gradients.
- Adjusts parameter updates based on gradient magnitudes.
- Helps control large or inconsistent updates.

### 5.5 Adam

Adam combines momentum and adaptive learning-rate techniques.

It maintains moving averages of both gradients and squared gradients, applying bias correction before updating model parameters.

- Uses first-moment estimation.
- Uses second-moment estimation.
- Applies bias correction.
- Adapts parameter updates during training.

## 6. Experimental Setup

To ensure a fair comparison, the same experimental configuration is used across all five optimization algorithms.

| Parameter | Value |
|---|---|
| Dataset | Iris |
| Train/Test Split | 75% / 25% |
| Random State | 42 |
| Stratification | Enabled |
| Training Samples | 112 |
| Testing Samples | 38 |
| Number of Bootstrap Models | 3 |
| Bootstrap Sample Size | 112 |
| Bootstrap Seeds | 101, 202, 303 |
| Base Learner | Multinomial Logistic Regression |
| Weight Initialization | Zeros |
| Learning Rate | 0.05 |
| Epochs | 300 |
| Mini-Batch Size | 16 |

StandardScaler is fitted on the training data only and then applied to the test data to avoid data leakage.

### Number of Parameter Updates

| Optimization Algorithm | Updates per Epoch | Updates per Model |
|---|---:|---:|
| Full Batch GD | 1 | 300 |
| SGD | 112 | 33,600 |
| Mini-Batch GD | 7 | 2,100 |
| RMSprop | 7 | 2,100 |
| Adam | 7 | 2,100 |

The number of updates differs according to the optimization algorithm because each algorithm uses a different update strategy. Therefore, training time should be interpreted together with the number of parameter updates.

## 7. Evaluation Metrics

The models are evaluated using the following classification metrics:

- **Accuracy:** Measures the proportion of correctly classified samples.
- **Macro Precision:** Calculates precision independently for each class and averages the results equally.
- **Macro Recall:** Calculates recall independently for each class and averages the results equally.
- **Macro F1-Score:** Calculates the F1-Score for each class and takes the unweighted average.

Additional evaluation outputs include:

- Confusion Matrix
- Classification Report
- Training Loss Curves
- Training Time

## 8. Experimental Results and Comparison

The following table presents the final results of the five Bagging Ensemble experiments.

### Ensemble Performance Comparison

| Optimization Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
|---|---:|---:|---:|---:|
| Full Batch GD | 84.21% | 85.05% | 84.62% | 84.52% |
| SGD | 94.74% | 95.05% | 94.66% | 94.75% |
| Mini-Batch GD | 94.74% | 95.05% | 94.66% | 94.75% |
| RMSprop | 92.11% | 92.46% | 92.31% | 92.30% |
| Adam | 92.11% | — | — | 92.30% |

### Results Analysis

**Full Batch Gradient Descent**

Achieved 84.21% ensemble accuracy. It produced the lowest accuracy among the five experiments in this evaluation.

**Stochastic Gradient Descent (SGD)**

Achieved 94.74% accuracy and a 94.75% Macro F1-Score, demonstrating strong classification performance.

**Mini-Batch Gradient Descent**

Achieved the same ensemble accuracy and Macro F1-Score as SGD, while using batches of 16 samples for each update.

**RMSprop**

Achieved 92.11% accuracy and a 92.30% Macro F1-Score, producing competitive results through adaptive parameter updates.

**Adam**

Achieved 92.11% accuracy and a 92.30% Macro F1-Score, performing similarly to RMSprop in this experiment.

### Overall Comparison

SGD and Mini-Batch Gradient Descent achieved the highest ensemble accuracy, with 94.74%.

However, these results do not establish that one optimization algorithm is universally better than the others. Performance depends on the dataset, model configuration, hyperparameters, and experimental conditions.

## 9. Conclusion

This project demonstrates how different optimization algorithms can influence the performance of Logistic Regression models within a Bagging Ensemble.

The experiments show that SGD and Mini-Batch Gradient Descent achieved the highest classification accuracy in the selected Iris dataset configuration.

The results also highlight the importance of consistent experimental conditions when comparing optimization algorithms and demonstrate how different parameter update strategies influence model training and classification performance.

Overall, the project provides a practical comparison of five optimization algorithms within a common Ensemble Learning framework.
