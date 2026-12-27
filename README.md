# Optimization Algorithms in Ensemble Learning

## 1. Project Overview

This project implements a **Bagging Ensemble Learning Model using Multinomial Logistic Regression** and compares five optimization algorithms under the same experimental conditions.

The main objective is to evaluate how different optimization algorithms affect the classification performance and training time of the same ensemble model.

The five optimization algorithms are:

- Full Batch Gradient Descent
- Stochastic Gradient Descent (SGD)
- Mini-Batch Gradient Descent
- RMSprop
- Adam

## 2. Dataset Description

The project uses the **Iris Dataset**, which contains 150 flower samples belonging to three different species.

| Dataset Information | Value |
|---|---:|
| Total Samples | 150 |
| Number of Features | 4 |
| Number of Classes | 3 |
| Samples per Class | 50 |

**Features:**
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

**Target Classes:**
- Setosa
- Versicolor
- Virginica

The dataset is balanced, with 50 samples for each class.

## 3. Project Workflow

The project follows these steps:

**1. Data Preparation**

- Loading the Iris dataset.
- Preprocessing the data.
- Splitting the dataset into 75% training and 25% testing.
- Applying StandardScaler, fitted on the training data and then applied to the testing data.

The resulting dataset contains:
- Training set: 112 samples (75% approximately).
- Testing set: 38 samples (25% approximately).

**2. Bootstrap Sampling**

Three bootstrap samples are generated from the training set using sampling with replacement.

Each bootstrap sample contains 112 samples. Different random seeds (101, 202, and 303) are used to generate the three samples.

**3. Model Training**

Three independent Multinomial Logistic Regression models are trained, with each model using a different bootstrap sample.

The five experiments differ only in the optimization algorithm used for training.

**4. Ensemble Prediction**

The predictions of the three models are combined using **Majority Voting (Hard Voting)** to produce the final ensemble prediction.

**5. Model Evaluation**

The ensemble models are evaluated using Accuracy, Macro Precision, Macro Recall, and Macro F1-Score. Training time, loss curves, and confusion matrices are also examined.

## 4. Experimental Configuration

The following main settings are used consistently across the five experiments:

| Parameter | Value |
|---|---|
| Dataset | Iris |
| Train/Test Split | 75% / 25% |
| Random State | 42 |
| Training Samples | 112 |
| Testing Samples | 38 |
| Number of Base Models | 3 |
| Bootstrap Sample Size | 112 |
| Bootstrap Seeds | 101, 202, 303 |
| Base Learner | Multinomial Logistic Regression |
| Learning Rate | 0.05 |
| Epochs | 300 |
| Mini-Batch Size | 16 |

### Training Loss

Across the five experiments, the training loss generally decreased as training progressed. The loss curves showed an overall downward trend, indicating that the models were learning and approaching convergence.

All five experiments completed the full 300 epochs.

## 5. Experimental Results

The following table summarizes the final performance of the five Bagging Ensemble models on the 38 testing samples.

| Optimization Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Training Time (s) |
|---|---:|---:|---:|---:|---:|
| Full Batch GD | 84.21% | 85.05% | 84.62% | 84.52% | 0.1357 |
| SGD | 94.74% | 95.05% | 94.66% | 94.75% | 4.3736 |
| Mini-Batch GD | 94.74% | 95.05% | 94.66% | 94.75% | 0.4240 |
| RMSprop | 92.11% | 92.46% | 92.31% | 92.30% | 0.5218 |
| Adam | 92.11% | 92.46% | 92.31% | 92.30% | 0.5400 |

*Training time represents the total time required to train the three base models in each ensemble.*

### Confusion Matrix Summary

Each confusion matrix evaluates the predictions across the three Iris classes, using the same 38 test samples.

| Optimization Algorithm | Correct Predictions | Incorrect Predictions |
|---|---:|---:|
| Full Batch GD | 32 | 6 |
| SGD | 36 | 2 |
| Mini-Batch GD | 36 | 2 |
| RMSprop | 35 | 3 |
| Adam | 35 | 3 |

## 6. Conclusion

The experimental results show that **SGD and Mini-Batch Gradient Descent achieved the highest classification performance**, with 94.74% accuracy and 94.75% Macro F1-Score.

However, Mini-Batch Gradient Descent achieved the same classification results as SGD with a much shorter training time (0.4240 seconds compared with 4.3736 seconds).

RMSprop and Adam produced identical ensemble results, achieving 92.11% accuracy. Full Batch Gradient Descent achieved 84.21% accuracy, but required the shortest training time.

**Overall, Mini-Batch Gradient Descent provided the best balance between classification performance and training time in these experiments.**
