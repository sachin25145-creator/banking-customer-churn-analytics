# Project Report: Customer Segmentation & Churn Pattern Analytics in European Banking

## Abstract
This project explores customer churn patterns in a banking context and demonstrates an analytics workflow with an interactive dashboard and a baseline predictive model. The included demo data is synthetic and should not be represented as real banking observations.

## Problem Statement
Customer attrition can affect revenue, service efficiency, and customer lifetime value. The project demonstrates how demographic, engagement, and product-related variables can be explored to identify segments that may warrant retention attention.

## Objectives
- Summarize customer retention and churn using KPIs.
- Explore churn patterns across geography, age, product count, and activity.
- Train and evaluate a baseline Logistic Regression classifier.
- Communicate findings through an interactive Streamlit dashboard.

## Dataset
10,000 synthetically generated records with CustomerId, CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, and Exited.

## Methodology
1. Generate demo data and inspect columns.
2. Filter and summarize records in the dashboard.
3. Compare churn rates across selected groups.
4. Preprocess numeric and categorical features.
5. Split into train and test sets using stratification.
6. Train Logistic Regression and report Accuracy, Precision, Recall, F1, and ROC-AUC.
7. Discuss retention recommendations cautiously.

## Limitations
The synthetic dataset is illustrative; results do not establish real-world banking churn drivers. A public or authorized dataset, source documentation, and validation would be needed for real claims.

## Conclusion
The project provides an accessible end-to-end example of data analysis, visualization, and predictive modeling, with a deployable Streamlit interface.
