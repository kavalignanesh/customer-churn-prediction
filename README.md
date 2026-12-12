cd "$env:USERPROFILE\Documents\Projects\customer-churn-prediction-git"

@'
# Customer Churn Prediction

An end-to-end Machine Learning project that analyzes customer churn patterns and predicts the likelihood of customer attrition using the IBM Telco Customer Churn dataset.

The project combines data analysis, machine learning, SQL analytics, and an interactive Streamlit application to help understand customer churn behavior.

## Project Overview

- Analyzed customer data using Pandas, NumPy, Matplotlib, and Seaborn.
- Performed data cleaning, exploratory data analysis, and feature preprocessing.
- Compared Logistic Regression and Random Forest classifiers.
- Used Scikit-learn pipelines for preprocessing and model training.
- Evaluated models using Accuracy, Precision, Recall, and F1-score.
- Performed hyperparameter tuning and permutation feature importance analysis.
- Used SQLite for customer analytics and prediction history.
- Developed an interactive Streamlit application for churn prediction.

## Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains 7,043 customer records and 21 columns covering customer demographics, subscribed services, contract details, billing information, and churn status.

Target variable: `Churn`

- No: Customer retained
- Yes: Customer churned

## Machine Learning Models

Two classification models were developed and evaluated:

1. Logistic Regression
2. Random Forest Classifier

Random Forest was selected as the final application model.

### Final Random Forest Test Results

| Metric | Score |
|---|---:|
| Accuracy | 75% |
| Churn Precision | 52% |
| Churn Recall | 78% |
| Churn F1-score | 63% |

The model achieved 78% recall for the churn class, indicating its ability to identify a substantial proportion of customers who churned in the test set.

## Key Churn Insights

Analysis of the dataset revealed:

- Month-to-month contracts had a churn rate of approximately 42.71%.
- One-year contracts had a churn rate of approximately 11.27%.
- Two-year contracts had a churn rate of approximately 2.83%.
- Fiber optic customers had a churn rate of approximately 41.89%.
- Customers with shorter tenure showed higher churn rates.

These findings represent patterns in the dataset and do not establish causal relationships.

## Streamlit Application

The application includes five sections:

1. **Dashboard Overview** – Customer statistics and churn visualizations.
2. **Predict Customer Churn** – Enter customer details and obtain a churn prediction.
3. **Business Analytics** – Explore churn patterns and customer segments.
4. **Prediction History** – Review saved predictions and export records.
5. **About Project** – Project information and model performance.

## Project Structure

```text
customer-churn-prediction/
│
├── app.py
├── Telco-Customer-Churn.csv
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── random_forest_churn_pipeline.joblib
│   ├── logistic_regression_churn_pipeline.joblib
│   └── model_metadata.json
│
└── notebooks/
    └── churn_analysis.ipynb