# Optimization Algorithms in Ensemble Learning

## 1. Project Overview

The project builds a **Bagging Ensemble Learning Model using Multinomial Logistic Regression** and compares five optimization algorithms under the same experimental conditions.

The purpose is to evaluate how different optimization algorithms affect the classification performance of the same ensemble model.

The five optimization algorithms are:

- Full Batch Gradient Descent
- Stochastic Gradient Descent (SGD)
- Mini-Batch Gradient Descent
- RMSprop
- Adam

## 2. Dataset Description

The dataset used is the **Iris Dataset**, which contains measurements of three iris flower species.

| Dataset Information | Value |
|---|---:|
| Total Samples | 150 |
| Number of Features | 4 |
| Number of Classes | 3 |
| Samples per Class | 50 |

**Input Features:**

1. Sepal Length
2. Sepal Width
3. Petal Length
4. Petal Width

**Target Classes:**

- Setosa
- Versicolor
- Virginica

The dataset is balanced because each class contains 50 samples. Therefore, there is no class imbalance in the original dataset.

## 3. Project Workflow

The project follows five main steps:

| Step | Description |
|---|---|
| 1. Data Preparation | Load the Iris dataset, split it into training and testing sets, and apply StandardScaler. |
| 2. Bootstrap Sampling | Generate three different bootstrap samples from the training data using sampling with replacement. |
| 3. Model Training | Train three independent Multinomial Logistic Regression models using the selected optimization algorithm. |
| 4. Ensemble Prediction | Combine the predictions of the three models using Majority Voting. |
| 5. Evaluation | Evaluate the ensemble using classification metrics, confusion matrices, and training loss curves. |

### Ensemble Configuration

| Parameter | Value |
|---|---|
| Ensemble Method | Bagging |
| Base Learner | Multinomial Logistic Regression |
| Number of Base Models | 3 |
| Bootstrap Sampling | With Replacement |
| Ensemble Type | Homogeneous |
| Voting Method | Hard Voting (Majority Voting) |

Each base model is trained on a different bootstrap sample generated from the same training dataset.

## 4. Experimental Configuration

The following settings were kept consistent across all five experiments.

| Parameter | Value |
|---|---|
| Train/Test Split | 75% / 25% |
| Random State | 42 |
| Training Samples | 112 |
| Testing Samples | 38 |
| Bootstrap Sample Size | 112 |
| Bootstrap Seeds | 101, 202, 303 |
| Weight Initialization | Zeros |
| Learning Rate | 0.05 |
| Epochs | 300 |
| Mini-Batch Size | 16 |

### Parameter Updates

| Optimization Algorithm | Effective Batch Size | Updates per Epoch | Total Updates per Model |
|---|---:|---:|---:|
| Full Batch GD | 112 | 1 | 300 |
| SGD | 1 | 112 | 33,600 |
| Mini-Batch GD | 16 | 7 | 2,100 |
| RMSprop | 16 | 7 | 2,100 |
| Adam | 16 | 7 | 2,100 |

### Training Loss and Epochs

The training loss curves show the following behavior:

| Optimization Algorithm | Loss Curve Behavior | Epochs Completed |
|---|---|---:|
| Full Batch GD | Smooth and gradual decrease | 300 |
| SGD | Rapid decrease followed by gradual convergence | 300 |
| Mini-Batch GD | Smooth overall decrease | 300 |
| RMSprop | Overall decrease with minor fluctuations | 300 |
| Adam | Rapid initial decrease followed by gradual convergence | 300 |

**Early Stopping:** No patience parameter or Early Stopping mechanism was defined in the five experiments. Therefore, all models completed the full 300 epochs.

## 5. Experimental Results

### Bagging Ensemble Performance Comparison

The following table presents the final results of the three-model ensemble for each optimization algorithm.

| Optimization Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Training Time (s) |
|---|---:|---:|---:|---:|---:|
| Full Batch GD | 84.21% | 85.05% | 84.62% | 84.52% | 0.1357 |
| SGD | 94.74% | 95.05% | 94.66% | 94.75% | 4.3736 |
| Mini-Batch GD | 94.74% | 95.05% | 94.66% | 94.75% | 0.4240 |
| RMSprop | 92.11% | 92.46% | 92.31% | 92.30% | 0.5218 |
| Adam | 92.11% | 92.46% | 92.31% | 92.30% | 0.5400 |

*Training Time represents the total time required to train the three base models in each ensemble. It does not include the complete data preparation and evaluation process.*

### Results Summary

| Observation | Result |
|---|---|
| Highest Accuracy | SGD and Mini-Batch GD: 94.74% |
| Highest Macro Precision | SGD and Mini-Batch GD: 95.05% |
| Highest Macro Recall | SGD and Mini-Batch GD: 94.66% |
| Highest Macro F1-Score | SGD and Mini-Batch GD: 94.75% |
| Lowest Ensemble Accuracy | Full Batch GD: 84.21% |
| Fastest Training Time | Full Batch GD: 0.1357 seconds |
| Slowest Training Time | SGD: 4.3736 seconds |

SGD and Mini-Batch GD achieved identical classification metrics, but Mini-Batch GD required substantially less training time in the recorded experiment.

### Confusion Matrices

Rows represent the actual classes, and columns represent the predicted classes.

**Full Batch Gradient Descent**

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 12 | 0 | 0 |
| Versicolor | 0 | 9 | 4 |
| Virginica | 0 | 2 | 11 |

**Stochastic Gradient Descent (SGD)**

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 11 | 1 | 0 |
| Versicolor | 0 | 12 | 1 |
| Virginica | 0 | 0 | 13 |

**Mini-Batch Gradient Descent**

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 11 | 1 | 0 |
| Versicolor | 0 | 12 | 1 |
| Virginica | 0 | 0 | 13 |

**RMSprop**

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 12 | 0 | 0 |
| Versicolor | 0 | 12 | 1 |
| Virginica | 0 | 2 | 11 |

**Adam**

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 12 | 0 | 0 |
| Versicolor | 0 | 12 | 1 |
| Virginica | 0 | 2 | 11 |

Each confusion matrix contains 38 test samples.

## 6. Conclusion

The experimental results show that:

- **SGD and Mini-Batch GD** achieved the highest classification performance, with 94.74% accuracy and 94.75% Macro F1-Score.
- **Mini-Batch GD** achieved the same classification results as SGD with a considerably shorter recorded training time.
- **RMSprop and Adam** achieved identical ensemble metrics, with 92.11% accuracy.
- **Full Batch GD** achieved the lowest accuracy, 84.21%, but had the shortest recorded training time.

Based on these experiments, Mini-Batch Gradient Descent provides the strongest balance between classification performance and training time among the five tested algorithms.

These findings apply to the Iris dataset and the specific experimental configuration used in this project.
