# Homogeneous Bagging Using Different Optimization Algorithms

## 1. Project Overview

This project investigates the performance of different optimization algorithms within a Homogeneous Bagging ensemble learning framework for breast cancer classification.

The main objective is to compare five optimization algorithms in terms of classification performance, training efficiency, and convergence behavior.

The project uses the Breast Cancer Wisconsin Diagnostic Dataset to classify tumors as either Benign or Malignant.

## 2. Dataset Description

**Dataset:** Breast Cancer Wisconsin Diagnostic Dataset

**Source:** Kaggle – UCI Machine Learning Repository

**Dataset Characteristics:**
- Total Records: 569
- Number of Features: 30 numerical features
- Target Variable: Diagnosis
- Classes:
  - Benign (B) = 0
  - Malignant (M) = 1

The `id` and `Unnamed: 32` columns were removed during preprocessing.

## 3. Algorithms Implemented

The project implements five optimization algorithms using a Logistic Regression base learner implemented with NumPy.

The algorithms are:

1. Full Batch Gradient Descent
2. Stochastic Gradient Descent (SGD)
3. Mini-Batch Gradient Descent
4. RMSprop
5. Adam

All five algorithms are evaluated within the same Homogeneous Bagging framework.

## 4. Methodology

### 4.1 Data Preprocessing
- Removed unnecessary columns.
- Encoded the target variable.
- Separated features and target labels.
- Applied StandardScaler to normalize numerical features.

### 4.2 Data Splitting

The dataset was divided into three subsets:

| Dataset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

The scaler was fitted using the training data only.

### 4.3 Homogeneous Bagging

The ensemble consists of 10 base learners using the same Logistic Regression architecture.

The process includes:
- Generating bootstrap samples from the training dataset.
- Training an independent base learner on each bootstrap sample.
- Combining predictions using majority voting.
- Using average predicted probabilities to resolve voting ties.

### 4.4 Model Training

Each optimization algorithm trains the same type of base learner using a different parameter update strategy.

Validation loss and early stopping are used to monitor model training.

## 5. Evaluation Metrics

The algorithms are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Training Time
- Average Best Epoch

Confusion matrices and training loss curves are also used to analyze model performance.

## 6. Experimental Results

The comparison showed the following results:

| Optimizer | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Full Batch GD | 98.84% | 100% | 96.88% | 98.41% |
| SGD | 100% | 100% | 100% | 100% |
| Mini-Batch GD | 100% | 100% | 100% | 100% |
| RMSprop | 100% | 100% | 100% | 100% |
| Adam | 100% | 100% | 100% | 100% |

### Training Time Comparison

| Optimizer | Training Time |
|---|---:|
| Full Batch GD | 0.631 seconds |
| SGD | 5.143 seconds |
| Mini-Batch GD | 1.822 seconds |
| RMSprop | 1.498 seconds |
| Adam | 2.325 seconds |

RMSprop achieved the shortest training time among the algorithms with perfect classification metrics, while Full Batch Gradient Descent had the shortest overall training time.

## 7. Conclusion

This project demonstrates how different optimization algorithms affect the performance and computational efficiency of a Homogeneous Bagging ensemble.

Although four algorithms achieved perfect classification metrics on the testing dataset, their training times and convergence behavior differed.

The results highlight the importance of evaluating optimization algorithms using multiple performance and efficiency measures rather than relying on accuracy alone.

The reported results are based on one train-validation-test split and should be interpreted within the limits of this experimental setup.

---

**Project Type:** Academic Project

**Course:** Optimization Algorithms
