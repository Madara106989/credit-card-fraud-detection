# Credit Card Fraud Detection

## Overview

This project uses Machine Learning to detect fraudulent credit card transactions from a highly imbalanced dataset.

The objective is to identify fraud transactions while minimizing missed fraud cases and unnecessary false alarms.

---


## Dataset
## Dataset

Dataset Source:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset is not included in this repository due to its size and licensing considerations.

Download the dataset from Kaggle and place:

creditcard.csv

in the project root directory before running the script.

Dataset Statistics:

* Total Transactions: 284,807
* Genuine Transactions: 284,315
* Fraudulent Transactions: 492
* Fraud Rate: 0.17%

The dataset is highly imbalanced, making accuracy an unreliable evaluation metric.

---

## Technologies Used

* Python
* Pandas
* Scikit-Learn
* Random Forest Classifier

---

## Workflow

1. Load Dataset
2. Train-Test Split using Stratified Sampling
3. Scale Amount and Time features
4. Train Random Forest Classifier
5. Evaluate using:

   * Confusion Matrix
   * Precision
   * Recall
   * F1 Score
   * ROC-AUC Score

---

## Models Evaluated

### Logistic Regression

* ROC-AUC ≈ 0.956
* Lower fraud detection capability

### Random Forest

* ROC-AUC ≈ 0.976
* Better fraud detection performance
* Improved Recall and F1 Score

---

## Hyperparameter Experiments

The following parameters were tested:

* max_depth
* n_estimators
* class_weight

Final selected configuration:

* n_estimators = 100
* max_depth = 10

This configuration provided the best balance between model performance and training time.

---

## Results

## Results

Final Model Configuration:

* Random Forest Classifier
* n_estimators = 100
* max_depth = 10

Performance:

* Precision (Fraud Class): 94%
* Recall (Fraud Class): 82%
* F1-Score (Fraud Class): 87%
* ROC-AUC Score: 0.9743

Confusion Matrix:

| Actual / Predicted | Genuine | Fraud |
| ------------------ | ------- | ----- |
| Genuine            | 56859   | 5     |
| Fraud              | 18      | 80    |

Key Observation:

The model correctly identified 80 out of 98 fraudulent transactions while generating only 5 false fraud alerts.


## Key Learning Outcomes

* Handling Imbalanced Datasets
* Data Leakage Prevention
* Feature Scaling
* Stratified Train-Test Split
* Precision vs Recall Tradeoff
* ROC-AUC Evaluation
* Hyperparameter Tuning using GridSearchCV
* Business-Oriented Model Evaluation

---

## Conclusion

Random Forest outperformed Logistic Regression for this fraud detection problem.

The project demonstrates how evaluation metrics such as Recall and ROC-AUC are more meaningful than Accuracy when working with highly imbalanced datasets.
