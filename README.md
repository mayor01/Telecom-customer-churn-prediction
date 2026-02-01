# Customer Churn Prediction using Machine Learning

![Python](https://img.shields.io/badge/-Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/-Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/-NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/-Scikit--Learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/-XGBoost-FF6600?style=flat-square&logo=xgboost&logoColor=white)
![Jupyter](https://img.shields.io/badge/-Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

A machine learning project that predicts customer churn using multiple classification models, featuring class imbalance handling with SMOTE and hyperparameter optimization.

-----

## Overview

This project focuses on predicting customer churn using multiple machine learning classification models. The aim is to identify customers who are likely to leave a service, enabling proactive retention strategies.

The project was developed as part of an academic assessment and extended to demonstrate real-world machine learning practices, including class imbalance handling and hyperparameter optimisation.

-----

## Problem Statement

Customer churn occurs when customers stop using a company’s service. Predicting churn accurately allows organisations to take targeted actions to retain customers and reduce revenue loss.

This project builds and compares several classification models to predict customer churn based on historical customer data.

-----

## Dataset

The dataset contains customer information such as:

- Demographics
- Account details
- Service usage patterns

The target variable (churn) is imbalanced, with fewer churned customers compared to non-churned customers.

-----

## Models Implemented

The following machine learning models were trained and evaluated:

|Model                     |Description                |
|--------------------------|---------------------------|
|Logistic Regression       |Baseline linear classifier |
|K-Nearest Neighbours (KNN)|Instance-based learning    |
|Random Forest             |Ensemble of decision trees |
|XGBoost                   |Gradient boosting algorithm|

For each model, three experimental configurations were applied:

1. **Baseline model** — Trained using default parameters
1. **Hyperparameter-tuned model** — Optimised using cross-validation
1. **SMOTE-enhanced model** — Trained on balanced dataset using SMOTE

-----

## Handling Class Imbalance

The dataset exhibited significant class imbalance, which can bias models toward the majority class.

To address this:

- SMOTE (Synthetic Minority Over-sampling Technique) was applied
- SMOTE was used only on the training dataset to prevent data leakage

The impact of SMOTE was evaluated by comparing model performance metrics before and after balancing, with particular focus on recall and F1-score for the churned class.

-----

## Hyperparameter Tuning

Hyperparameter tuning was performed using cross-validation to identify optimal parameter combinations for each model.

- Randomised search was used where appropriate for computational efficiency
- Tuning helped reduce overfitting and improve model generalisation

-----

## Evaluation Metrics

Models were evaluated using multiple metrics to ensure balanced assessment:

|Metric          |Purpose                          |
|----------------|---------------------------------|
|Accuracy        |Overall correctness              |
|Precision       |Positive prediction accuracy     |
|Recall          |Ability to find all positives    |
|F1-Score        |Balance of precision and recall  |
|Confusion Matrix|Detailed classification breakdown|

Special attention was given to recall and F1-score, as correctly identifying churned customers is more important than overall accuracy in this context.

-----

## Results and Discussion

- Hyperparameter tuning improved performance across all models compared to baseline implementations
- Applying SMOTE significantly improved recall and F1-score for the minority (churned) class
- Tree-based models, particularly Random Forest and XGBoost, showed the strongest performance after tuning and SMOTE application
- Improvements in recall were accompanied by a slight trade-off in precision, highlighting the importance of aligning evaluation metrics with business objectives

-----

## Tools and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- imbalanced-learn (SMOTE)
- Matplotlib / Seaborn

-----

## Project Structure

```
├── E4187608_Gideon Ojo_Code.ipynb    # Main Jupyter notebook
├── .gitignore                         # Git ignore file
└── README.md                          # Project documentation
```

-----

## How to Run

```bash
# Clone the repository
git clone https://github.com/mayor01/Telecom-customer-churn-prediction.git

# Navigate to the project
cd Telecom-customer-churn-prediction

# Install required packages
pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn

# Open Jupyter Notebook
jupyter notebook
```

Then open the notebook file and run all cells.

-----

## Key Learnings

- Handling imbalanced datasets with SMOTE
- Comparing multiple ML algorithms systematically
- Hyperparameter tuning with cross-validation
- Evaluating models with business-relevant metrics

-----

## Contact

Mayowa — [GitHub](https://github.com/mayor01)
