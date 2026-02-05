# Loan Default Prediction using Machine Learning

This project provides a simple, end-to-end example for predicting loan default risk using a logistic regression model.
It includes training and prediction scripts along with a sample dataset.

## Project Structure

```
.
├── data/
│   └── sample_loans.csv
├── models/
├── src/
│   └── loan_default/
│       ├── data_utils.py
│       ├── predict.py
│       └── train.py
├── notebooks/
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies and the package:

```bash
pip install -r requirements.txt
pip install -e .
```

## Train the Model

```bash
python -m loan_default.train --data data/sample_loans.csv --model models/loan_default_model.joblib
```

The training script prints a classification report and saves the trained model.

## Run Predictions

```bash
python -m loan_default.predict --model models/loan_default_model.joblib --input data/sample_loans.csv --output outputs/predictions.csv
```

This writes a CSV with predicted class labels and probabilities.

## Notes

- The sample dataset is intentionally small; replace it with your own dataset for real modeling.
- Feature columns expected by the model: `age`, `income`, `loan_amount`, and `credit_score`.
