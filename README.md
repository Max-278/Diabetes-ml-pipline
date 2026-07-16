# Diabetes Detection — End-to-End Machine Learning Pipeline

An end-to-end machine learning pipeline that predicts diabetes risk from **100,000 health records**, built as my final-year Data Science dissertation at Keele University.

## Overview
The goal was to detect diabetes early from routine clinical and lifestyle data. The pipeline runs the full workflow — data cleaning, feature engineering, model training, evaluation and interpretation — and compares eight classifiers to find the strongest performer.

## Highlights
- **100,000** real-world-style health records processed end to end
- **51 engineered features** built from 33 raw variables using clinical domain knowledge
- **8 models benchmarked:** Logistic Regression, Random Forest, XGBoost, SVM, KNN, Decision Tree, Naïve Bayes, Neural Network
- **90%+ accuracy and AUC** on the best-performing model
- Cross-validation, hyperparameter tuning, and error analysis throughout

## Dataset
`diabetes_dataset.csv` — 31 columns spanning demographics, lifestyle (activity, sleep, diet, smoking), and clinical measures (BMI, blood pressure, cholesterol, glucose, HbA1c). Target: `diagnosed_diabetes`. The data is synthetic/anonymised at row level (no personal identifiers).

## Method
1. **Cleaning & EDA** — type handling, missing values, distributions, class balance.
2. **Feature engineering** — clinically informed ratios and derived indicators (33 → 51 features).
3. **Modelling** — trained 8 classifiers with a consistent train/validation/test split.
4. **Evaluation** — accuracy, precision, recall, ROC/AUC; cross-validation and hyperparameter tuning.
5. **Interpretation** — feature importance and error analysis to understand model behaviour.

## Results
The full analysis, charts and model comparison are in:
- `diabetes_pipeline_report.html` — interactive notebook export (open in a browser)
- `diabetes_pipeline_report.pdf` — static report

## Tech stack
Python · pandas · NumPy · scikit-learn · XGBoost · matplotlib

## Key takeaway
Domain-driven feature engineering moved performance more than model choice — a reminder that understanding the biology behind the data matters as much as the algorithm.

---
*Author: Varun Suresh · BSc Data Science & Human Biology, Keele University*
