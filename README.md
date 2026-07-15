# Behavioral Scoring: Bank Client Default Prediction

<img width="1570" height="906" alt="image" src="https://github.com/user-attachments/assets/586453bc-a30e-4a85-8ee1-c9e7230b5b34" />


An advanced machine learning project focused on predicting the probability of bank client default based on their behavioral, transactional, and macroeconomic data. The project involves complex data engineering, class imbalance handling, and model calibration to ensure reliable probability estimates for business decision-making.

## Project Description
The goal of this project is to develop a behavioral scoring model that predicts whether a client will experience a credit default (defined as a delay of 90+ days) within the next 12 months. The model leverages a comprehensive dataset combining eight different sources, including loan payment history, monthly transaction logs across various MCC categories, client demographics, credit ratings, and macroeconomic indicators. 

The business objective is to accurately rank clients by risk and establish an optimal decision threshold that maximizes the approval rate while keeping the default rate among approved clients below a strict business constraint (5%).

## Goals and Objectives
- Perform comprehensive Exploratory Data Analysis (EDA) across multiple interconnected datasets.
- Engineer complex features, including debt-to-income ratio, spending-to-income ratio, transaction dynamics, and credit utilization.
- Handle significant class imbalance (defaults represent ~8.6% of the dataset).
- Train and evaluate baseline and advanced models (Logistic Regression, Random Forest).
- Optimize hyperparameters using the Optuna framework.
- Calibrate model probabilities using Isotonic Regression to ensure predictions reflect true default likelihoods.
- Determine the optimal classification threshold based on specific business constraints (Approval Rate $\ge$ 65%, Missed Default Rate $\le$ 5%).

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn (RandomForestClassifier, LogisticRegression, Pipeline, ColumnTransformer, IsotonicRegression)
- Optuna (for hyperparameter tuning)
- Matplotlib, Seaborn

## Project Structure
- `bank_behavioral_scoring.ipynb` — The main Jupyter Notebook containing the end-to-end pipeline: data preprocessing, feature engineering, modeling, calibration, and threshold optimization.
- `data/` — (Placeholder) Directory for the 8 CSV files used in the project (e.g., `ds_15_transactions.csv`, `ds_15_loan_payment_credit.csv`, etc.).

## Data Availability
The raw data used in this project is proprietary and cannot be shared publicly. The datasets were provided by Yandex Practicum as part of a closed educational course and are subject to confidentiality restrictions.


## Results
The final model, a calibrated **Random Forest Classifier**, successfully met all business requirements. By utilizing Isotonic Regression, the model's predicted probabilities were aligned with actual default frequencies. The optimal decision threshold was identified, achieving an Approval Rate of over 65% while strictly maintaining the Missed Default Rate below the 5% threshold on the calibration set. The model's stability was confirmed through confusion matrix analysis across different data splits.
