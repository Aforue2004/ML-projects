# Fraud Detection with Machine Learning

This project applies data analysis and machine learning techniques to detect fraudulent transactions in a financial dataset.

##  Dataset
- Source: [Kaggle - Fraud Detection Dataset](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset)
- The dataset contains transaction details such as:
  - `type` (transaction type)
  - `amount` (transaction amount)
  - `isFraud` (label: fraud = 1, not fraud = 0)
  - `isFlaggedFraud` (flagged suspicious by system)

## Tools & Libraries
- Python 3.11 
- pandas, numpy  
- matplotlib, seaborn  
- scikit-learn  

## Exploratory Data Analysis (EDA)
- Checked dataset shape, info, and summary statistics.
- Examined fraud distribution:
  - Fraudulent transactions are very rare (~0.1%).
- Visualized:
  - Transaction types distribution.
  - Fraud rate by transaction type.
  - Transaction amount distribution (log-scaled).

##  Machine Learning 
- Data preprocessing (encoding categorical variables, scaling).
- Train/test split.
- Models tested:
  - Logistic Regression
- Evaluation metrics:
  - Accuracy, Precision, Recall, F1-score
  - Confusion Matrix


