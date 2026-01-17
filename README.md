# Customer Churn Prediction using Machine Learning

This project focuses on predicting customer churn using multiple machine learning classification models.  
The aim is to identify customers who are likely to leave a service, enabling proactive retention strategies.

The project was developed as part of an academic assessment and extended to demonstrate real-world machine learning practices, including class imbalance handling and hyperparameter optimisation.

---

## Problem Statement

Customer churn occurs when customers stop using a company’s service.  
Predicting churn accurately allows organisations to take targeted actions to retain customers and reduce revenue loss.

This project builds and compares several classification models to predict customer churn based on historical customer data.

---

## Dataset

The dataset contains customer information such as:
- Demographics
- Account details
- Service usage patterns

The target variable (churn) is **imbalanced**, with fewer churned customers compared to non-churned customers.

---

## Models Implemented

The following machine learning models were trained and evaluated:

- Logistic Regression  
- K-Nearest Neighbours (KNN)  
- Random Forest  
- XGBoost  

For **each model**, three experimental configurations were applied:

1. **Baseline model**  
   - Trained using default parameters  

2. **Hyperparameter-tuned model**  
   - Optimised using cross-validation to improve generalisation  

3. **SMOTE-enhanced model**  
   - Trained on a balanced dataset using SMOTE applied to the training data only  

This structured approach allowed a fair comparison of performance before and after optimisation and class imbalance handling.

---

## Handling Class Imbalance

The dataset exhibited significant class imbalance, which can bias models toward the majority class.

To address this:
- **SMOTE (Synthetic Minority Over-sampling Technique)** was applied  
- SMOTE was used **only on the training dataset** to prevent data leakage  

The impact of SMOTE was evaluated by comparing model performance metrics before and after balancing, with particular focus on recall and F1-score for the churned class.

---

## Hyperparameter Tuning

Hyperparameter tuning was performed using cross-validation to identify optimal parameter combinations for each model.

- Randomised search was used where appropriate for computational efficiency  
- Tuning helped reduce overfitting and improve model generalisation  

---

## Evaluation Metrics

Models were evaluated using multiple metrics to ensure balanced assessment:

- Accuracy  
- Precision  
- Recall  
- F1-Score  
- Confusion Matrix  

Special attention was given to **recall and F1-score**, as correctly identifying churned customers is more important than overall accuracy in this context.

---

## Results and Discussion

- Hyperparameter tuning improved performance across all models compared to baseline implementations  
- Applying SMOTE significantly improved recall and F1-score for the minority (churned) class  
- Tree-based models, particularly **Random Forest** and **XGBoost**, showed the strongest performance after tuning and SMOTE application  
- Improvements in recall were accompanied by a slight trade-off in precision, highlighting the importance of aligning evaluation metrics with business objectives  

---

## Tools and Libraries

- Python  
- Pandas  
- NumPy  
- scikit-learn  
- XGBoost  
- imbalanced-learn (SMOTE)  
- Matplotlib / Seaborn  

---

## Project Structure

