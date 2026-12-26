# Optimization Algorithms in Ensemble Learning

## 1. Project Overview

This project investigates the effect of different optimization algorithms on the performance of an Ensemble Learning model.

The main objective is to compare five optimization algorithms when training Logistic Regression models within a Bagging (Bootstrap Aggregating) ensemble.

The project focuses on understanding how different weight update strategies affect classification performance, convergence, and training time under consistent experimental conditions.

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

The four input features represent measurements of iris flowers:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The target variable represents the flower species.

The dataset contains 50 samples per class, making it balanced.

## 3. Ensemble Learning Approach

The project uses **Bagging (Bootstrap Aggregating)**, which is an Ensemble Learning technique that combines multiple models to improve prediction stability and performance.

### How Bagging Works in This Project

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

The base learner is a **Multinomial Logistic Regression** classifier implemented using NumPy.

It uses the Softmax function to calculate class probabilities and the Cross-Entropy Loss function to measure prediction error.

The model learns its weights and biases through iterative optimization.

A custom implementation allows the project to apply and compare different optimization algorithms using the same base learning model.

## 5. Optimization Algorithms

Five optimization algorithms are implemented and evaluated.

### 5.1 Full Batch Gradient Descent

Full Batch Gradient Descent calculates the gradient using the entire training sample before updating the model parameters.

- Uses all training samples for each update.
- Performs one update per epoch.
- Provides stable gradient calculations.
- Can require more computation per update.

### 5.2 Stochastic Gradient Descent (SGD)

Stochastic Gradient Descent updates model parameters using one training sample at a time.

- Uses one sample per update.
- Performs frequent parameter updates.
- Can introduce fluctuations during optimization.
- May converge quickly in some experiments.

### 5.3 Mini-Batch Gradient Descent

Mini-Batch Gradient Descent divides the training data into smaller batches and updates the model using one batch at a time.

- Uses a batch size of 16.
- Balances computational efficiency and update frequency.
- Provides a compromise between Full Batch GD and SGD.

### 5.4 RMSprop

RMSprop adapts the learning rate for each parameter by maintaining an exponentially weighted average of squared gradients.

- Uses a moving average of squared gradients.
- Adjusts parameter updates based on gradient magnitudes.
- Helps control large or inconsistent updates.

### 5.5 Adam

Adam combines momentum and adaptive learning-rate techniques.

It maintains moving averages of both gradients and squared gradients, applying bias correction before updating the model parameters.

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

The number of updates differs according to the optimization algorithm.

| Algorithm | Updates per Epoch | Updates per Model |
|---|---:|---:|
| Full Batch GD | 1 | 300 |
| SGD | 112 | 33,600 |
| Mini-Batch GD | 7 | 2,100 |
| RMSprop | 7 | 2,100 |
| Adam | 7 | 2,100 |

Although the number of epochs and learning rate are kept consistent, the number of parameter updates differs because each optimization algorithm uses a different update strategy.

Therefore, training time should be interpreted together with the number of updates.

## 7. Project Structure

The project is organized into five experiment notebooks:

| Notebook | Description |
|---|---|
| `01 Bagging Full Batch Gradient Descent.ipynb` | Implements Bagging using Full Batch Gradient Descent. |
| `02 Bagging Stochastic Gradient Descent.ipynb` | Implements Bagging using SGD. |
| `03 Bagging Mini Batch Gradient Descent.ipynb` | Implements Bagging using Mini-Batch Gradient Descent. |
| `04 Bagging RMSProp.ipynb` | Implements Bagging using RMSprop. |
| `05 Bagging Adam.ipynb` | Implements Bagging using Adam. |

Each notebook independently performs model training, evaluation, and result generation.

## 8. Evaluation Metrics

The models are evaluated using the following classification metrics:

- **Accuracy:** Measures the proportion of correctly classified samples.
- **Macro Precision:** Calculates precision independently for each class and averages the results equally.
- **Macro Recall:** Calculates recall independently for each class and averages the results equally.
- **Macro F1-Score:** Calculates the F1-score for each class and takes the unweighted average.

Additional evaluation outputs include:

- Confusion Matrix
- Classification Report
- Training Loss Curves
- Training Time

## 9. Experimental Results and Comparison

The following table presents the final Bagging Ensemble results obtained from the five experiments.

### Ensemble Performance Comparison

| Optimization Algorithm | Accuracy | Macro F1-Score |
|---|---:|---:|
| Full Batch GD | 84.21% | 84.52% |
| SGD | 94.74% | 94.75% |
| Mini-Batch GD | 94.74% | 94.75% |
| RMSprop | 92.11% | 92.30% |
| Adam | 92.11% | 92.30% |

### Results Analysis

**Full Batch Gradient Descent**

Achieved an ensemble accuracy of 84.21%. It produced the lowest accuracy among the five experiments in this particular evaluation.

**Stochastic Gradient Descent**

Achieved 94.74% accuracy and a 94.75% Macro F1-Score. It demonstrated strong classification performance in this experiment.

**Mini-Batch Gradient Descent**

Achieved the same ensemble accuracy and Macro F1-Score as SGD. It provided strong performance while using batches of 16 samples for each update.

**RMSprop**

Achieved 92.11% accuracy and a 92.30% Macro F1-Score. Its adaptive update mechanism produced competitive results.

**Adam**

Achieved 92.11% accuracy and a 92.30% Macro F1-Score. It performed similarly to RMSprop in this experiment.

### Overall Comparison

SGD and Mini-Batch Gradient Descent achieved the highest ensemble accuracy in this experiment, with 94.74%.

However, these results do not establish that one optimization algorithm is universally better than the others. Performance depends on the dataset, model configuration, hyperparameters, and experimental conditions.

## 10. Generated Results

Each experiment generates evaluation outputs, including a CSV file containing the corresponding model and ensemble results.

Expected result files:

- `full_batch_bagging_results.csv`
- `sgd_bagging_results.csv`
- `mini_batch_bagging_results.csv`
- `rmsprop_bagging_results.csv`
- `adam_bagging_results.csv`

These files preserve the experimental results and can be used for further analysis and comparison.

## 11. How to Run the Project

### Requirements

- Python 3.x
- Jupyter Notebook or JupyterLab
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

Install the required packages using:

```bash
pip install -r requirements.txt
```

### Execution Steps

1. Clone or download the repository.
2. Install the required dependencies.
3. Open the project directory in Jupyter Notebook.
4. Run the five notebooks in order, from 01 to 05.
5. Review the generated evaluation metrics, confusion matrices, and loss curves.
6. Review the generated CSV result files.

## 12. Conclusion

This project demonstrates how different optimization algorithms can influence the performance of Logistic Regression models within a Bagging Ensemble.

The experiments show that SGD and Mini-Batch Gradient Descent achieved the highest accuracy in the selected Iris dataset configuration.

The project also demonstrates the importance of using consistent experimental conditions when comparing optimization algorithms and highlights how parameter update strategies influence model training and classification performance.

Overall, the project provides a practical comparison of five optimization algorithms within a common Ensemble Learning framework.
