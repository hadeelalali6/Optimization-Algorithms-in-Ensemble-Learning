# Optimization Algorithms in Ensemble Learning

## 1. Project Overview

This project compares five optimization algorithms within a Bagging Ensemble Learning model using Multinomial Logistic Regression.

The main objective is to evaluate how different optimization algorithms affect classification performance under consistent experimental conditions.

The five algorithms evaluated are:

1. Full Batch Gradient Descent
2. Stochastic Gradient Descent (SGD)
3. Mini-Batch Gradient Descent
4. RMSprop
5. Adam

## 2. Dataset Description

The project uses the **Iris Dataset**, a classification dataset containing measurements of three iris flower species.

Dataset characteristics:

| Characteristic | Value |
|---|---:|
| Total Samples | 150 |
| Number of Features | 4 |
| Number of Classes | 3 |
| Samples per Class | 50 |

The four features are:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The target classes are Setosa, Versicolor, and Virginica.

## 3. Ensemble Learning Approach

The project uses **Bagging (Bootstrap Aggregating)** with Multinomial Logistic Regression as the base learner.

The ensemble consists of three independent Logistic Regression models. Each model is trained using a different bootstrap sample generated from the training dataset with replacement.

The final prediction is determined through **Hard Voting (Majority Voting)**, where the predicted class receiving the majority of votes is selected.

### Ensemble Configuration

| Parameter | Value |
|---|---|
| Ensemble Method | Bagging |
| Base Learner | Multinomial Logistic Regression |
| Number of Base Models | 3 |
| Bootstrap Sampling | With Replacement |
| Aggregation Method | Majority Voting |
| Ensemble Type | Homogeneous Ensemble |

## 4. Experimental Setup

The same experimental configuration is maintained across all five optimization algorithms to ensure a consistent comparison.

| Parameter | Value |
|---|---|
| Dataset | Iris |
| Train/Test Split | 75% / 25% |
| Random State | 42 |
| Stratification | Enabled |
| Training Samples | 112 |
| Testing Samples | 38 |
| Bootstrap Sample Size | 112 |
| Bootstrap Seeds | 101, 202, 303 |
| Learning Rate | 0.05 |
| Epochs | 300 |
| Weight Initialization | Zeros |
| Mini-Batch Size | 16 |

StandardScaler is fitted on the training data only and then applied to the test data to avoid data leakage.

### Optimization Algorithms

The five experiments use the following update configurations:

| Algorithm | Updates per Epoch | Updates per Model |
|---|---:|---:|
| Full Batch GD | 1 | 300 |
| SGD | 112 | 33,600 |
| Mini-Batch GD | 7 | 2,100 |
| RMSprop | 7 | 2,100 |
| Adam | 7 | 2,100 |

The number of updates differs because each optimization algorithm follows a different update strategy.

## 5. Evaluation Metrics

The experiments use the following evaluation metrics:

- **Accuracy:** Measures the percentage of correctly classified samples.
- **Macro Precision:** Calculates the average precision across all classes.
- **Macro Recall:** Calculates the average recall across all classes.
- **Macro F1-Score:** Calculates the average F1-Score across all classes.

Additional evaluation outputs include:

- Confusion Matrix
- Classification Report
- Training Loss Curves
- Training Time

## 6. Experimental Results and Comparison

The following table presents the final results of the five Bagging Ensemble experiments.

### Bagging Ensemble Performance Comparison

| Optimization Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
|---|---:|---:|---:|---:|
| Full Batch GD | 84.21% | 85.05% | 84.62% | 84.52% |
| SGD | 94.74% | 95.05% | 94.66% | 94.75% |
| Mini-Batch GD | 94.74% | 95.05% | 94.66% | 94.75% |
| RMSprop | 92.11% | 92.46% | 92.31% | 92.30% |
| Adam | 92.11% | 92.46% | 92.31% | 92.30% |

### Results Analysis

**Full Batch Gradient Descent**

Achieved an ensemble accuracy of 84.21%, the lowest result among the five experiments.

**Stochastic Gradient Descent (SGD)**

Achieved 94.74% accuracy and a 94.75% Macro F1-Score.

**Mini-Batch Gradient Descent**

Achieved the same results as SGD, with 94.74% accuracy and a 94.75% Macro F1-Score.

**RMSprop**

Achieved 92.11% accuracy and a 92.30% Macro F1-Score.

**Adam**

Achieved 92.11% accuracy and a 92.30% Macro F1-Score, matching the RMSprop results in this experiment.

### Overall Comparison

SGD and Mini-Batch Gradient Descent achieved the highest classification performance, with an ensemble accuracy of 94.74%.

RMSprop and Adam achieved identical ensemble results, with 92.11% accuracy.

Full Batch Gradient Descent achieved 84.21% accuracy.

These findings reflect the results of the selected Iris dataset, model configuration, and experimental settings. They do not establish a universal ranking of optimization algorithms.

## 7. Conclusion

This project provides a comparative evaluation of five optimization algorithms within a Bagging Ensemble Learning framework using Multinomial Logistic Regression.

Based on the experimental results, SGD and Mini-Batch Gradient Descent achieved the highest ensemble accuracy and Macro F1-Score.

The experiments demonstrate that the choice of optimization algorithm can influence classification performance, even when the dataset, base learner, and main experimental settings remain consistent.
