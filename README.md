# Optimization Algorithms in Ensemble Learning

## 1. Project Overview

The main idea of this project is to build a **Bagging Ensemble Learning Model using Multinomial Logistic Regression** and compare the performance of five different optimization algorithms.

The objective is to investigate how changing the optimization algorithm affects the performance of the same ensemble model under consistent experimental conditions.

The five optimization algorithms used in this project are:

1. Full Batch Gradient Descent
2. Stochastic Gradient Descent (SGD)
3. Mini-Batch Gradient Descent
4. RMSprop
5. Adam

All five experiments use the same dataset, train/test split, base learner, and bootstrap samples to make the comparison consistent.

## 2. Dataset Description

The dataset used in this project is the **Iris Dataset**.

It contains 150 samples, four numerical features, and three target classes.

| Dataset Characteristic | Description |
|---|---|
| Total Samples | 150 |
| Number of Features | 4 |
| Number of Classes | 3 |
| Samples per Class | 50 |

The four features are:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The three target classes are:

- Setosa
- Versicolor
- Virginica

The dataset is balanced because each class contains 50 samples. Therefore, there is no class imbalance in the original dataset.

## 3. Project Workflow

The project follows these main steps:

**Step 1: Data Preparation**

The Iris dataset is loaded and divided into training and testing sets using a stratified 75% / 25% split.

The training data contains 112 samples, while the testing data contains 38 samples.

StandardScaler is fitted using the training data only, and the same transformation is applied to the testing data.

**Step 2: Bootstrap Sampling**

Three different bootstrap samples are generated from the training dataset using sampling with replacement.

Each bootstrap sample contains 112 observations.

The same three bootstrap samples are used across all five experiments to maintain consistency.

**Step 3: Model Training**

Three independent Multinomial Logistic Regression models are trained in each experiment.

Each model uses a different bootstrap sample, and the optimization algorithm is changed between experiments.

**Step 4: Ensemble Prediction**

After training, the three models predict the classes of the testing samples.

The final ensemble prediction is obtained using Hard Voting (Majority Voting).

**Step 5: Model Evaluation**

The ensemble predictions are evaluated using Accuracy, Macro Precision, Macro Recall, and Macro F1-Score.

Confusion matrices, classification reports, and training loss curves are also generated.

## 4. Experimental Configuration

The following settings are kept consistent across all five experiments.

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
| Ensemble Method | Bagging |
| Voting Method | Hard Voting (Majority Voting) |
| Weight Initialization | Zeros |
| Learning Rate | 0.05 |
| Epochs | 300 |
| Mini-Batch Size | 16 |

### Parameter Updates

| Optimization Algorithm | Updates per Epoch | Updates per Model |
|---|---:|---:|
| Full Batch GD | 1 | 300 |
| SGD | 112 | 33,600 |
| Mini-Batch GD | 7 | 2,100 |
| RMSprop | 7 | 2,100 |
| Adam | 7 | 2,100 |

The number of updates differs according to the optimization algorithm, while the main experimental settings remain the same.

## 5. Experimental Results

The following table summarizes the final performance of the five Bagging Ensemble models on the testing dataset.

### Performance Comparison

| Optimization Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
|---|---:|---:|---:|---:|
| Full Batch GD | 84.21% | 85.05% | 84.62% | 84.52% |
| SGD | 94.74% | 95.05% | 94.66% | 94.75% |
| Mini-Batch GD | 94.74% | 95.05% | 94.66% | 94.75% |
| RMSprop | 92.11% | 92.46% | 92.31% | 92.30% |
| Adam | 92.11% | 92.46% | 92.31% | 92.30% |

### Results Discussion

**Full Batch Gradient Descent**

Achieved 84.21% accuracy, with 84.52% Macro F1-Score. It recorded the lowest ensemble accuracy among the five experiments.

**Stochastic Gradient Descent (SGD)**

Achieved 94.74% accuracy and 94.75% Macro F1-Score.

**Mini-Batch Gradient Descent**

Achieved the same results as SGD, with 94.74% accuracy and 94.75% Macro F1-Score.

**RMSprop**

Achieved 92.11% accuracy and 92.30% Macro F1-Score.

**Adam**

Achieved the same ensemble performance as RMSprop, with 92.11% accuracy and 92.30% Macro F1-Score.

Overall, SGD and Mini-Batch Gradient Descent achieved the highest classification performance in these experiments.

## 6. Confusion Matrices

The following confusion matrices show the classification results of each ensemble model.

Rows represent the actual classes, while columns represent the predicted classes.

### 6.1 Full Batch Gradient Descent

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 12 | 0 | 0 |
| Versicolor | 0 | 9 | 4 |
| Virginica | 0 | 2 | 11 |

Correct predictions: 32 out of 38.

### 6.2 Stochastic Gradient Descent (SGD)

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 11 | 1 | 0 |
| Versicolor | 0 | 12 | 1 |
| Virginica | 0 | 0 | 13 |

Correct predictions: 36 out of 38.

### 6.3 Mini-Batch Gradient Descent

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 11 | 1 | 0 |
| Versicolor | 0 | 12 | 1 |
| Virginica | 0 | 0 | 13 |

Correct predictions: 36 out of 38.

### 6.4 RMSprop

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 12 | 0 | 0 |
| Versicolor | 0 | 12 | 1 |
| Virginica | 0 | 2 | 11 |

Correct predictions: 35 out of 38.

### 6.5 Adam

| Actual / Predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 12 | 0 | 0 |
| Versicolor | 0 | 12 | 1 |
| Virginica | 0 | 2 | 11 |

Correct predictions: 35 out of 38.

## 7. Conclusion

This project compared five optimization algorithms within the same Bagging Ensemble Learning framework using Multinomial Logistic Regression and the Iris dataset.

Based on the experimental results, SGD and Mini-Batch Gradient Descent achieved the highest performance, with 94.74% accuracy and 94.75% Macro F1-Score.

RMSprop and Adam achieved identical results, with 92.11% accuracy, while Full Batch Gradient Descent achieved 84.21%.

The confusion matrices also show that SGD and Mini-Batch Gradient Descent correctly classified 36 out of 38 testing samples.

These results demonstrate that the choice of optimization algorithm can affect the performance of an ensemble model, even when the dataset, base learner, and main experimental conditions remain consistent.

The comparison reflects the results of this specific Iris dataset experiment and does not imply that one optimization algorithm is always better than the others.
