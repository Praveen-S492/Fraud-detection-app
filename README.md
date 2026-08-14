# Fraud Detection App

A machine learning web app that flags potentially fraudulent financial transactions in real time. Built with scikit-learn and deployed with Streamlit.

**Live demo:** https://fraud-detection-app-v7bgjfkmwybdcaxqdyegep.streamlit.app/

## Overview

This project trains a classification model on a large-scale financial transactions dataset to predict whether a given transaction is fraudulent. The trained model is deployed as an interactive web app where a user can input transaction details and get an instant fraud prediction.

## Dataset

The model was trained on a synthetic financial transactions dataset (~6.36 million rows) with the following fields:

- `step` — time step of the transaction
- `type` — transaction type (PAYMENT, TRANSFER, CASH_OUT, DEBIT)
- `amount` — transaction amount
- `oldbalanceOrg` / `newbalanceOrig` — sender's balance before/after the transaction
- `oldbalanceDest` / `newbalanceDest` — receiver's balance before/after the transaction
- `isFraud` — target label (1 = fraud, 0 = legitimate)

The dataset is highly imbalanced: only about 0.13% of transactions are fraudulent.

Dataset source: [Kaggle - Fraud Detection Dataset](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset)

## Model

The model is a scikit-learn `Pipeline` consisting of:

- **Preprocessing** (`ColumnTransformer`):
  - `StandardScaler` on numeric features (`amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`)
  - `OneHotEncoder` on the categorical `type` feature
- **Classifier**: `LogisticRegression` with `class_weight='balanced'` to address the severe class imbalance

The trained pipeline is serialized with `joblib` and loaded directly by the Streamlit app for inference.

### Performance

- **Accuracy:** 94.47%
- **Fraud class recall:** 94% (the model catches the large majority of actual fraud cases)
- **Fraud class precision:** 2% (a large number of false positives — flags many legitimate transactions as fraud)

This precision/recall trade-off is a known limitation of using `class_weight='balanced'` on such an extreme imbalance (roughly 1 fraud case per 770 legitimate transactions). It prioritizes catching fraud over minimizing false alarms.

## Tech Stack

- **Python**
- **Pandas / NumPy** — data loading and manipulation
- **scikit-learn** — preprocessing pipeline and logistic regression model
- **Joblib** — model serialization
- **Streamlit** — interactive web app / deployment
- **Matplotlib / Seaborn** — exploratory data analysis and visualization

## Running Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/Praveen-S492/Fraud-detection-app.git
   cd Fraud-detection-app
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # Mac/Linux
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the app:
   ```bash
   streamlit run fraud_detection.py
   ```

The app will open in your browser at `http://localhost:8501`.

## Project Structure

```
├── analysis_model.ipynb          # Data exploration, preprocessing, and model training
├── fraud_detection.py            # Streamlit app for real-time predictions
├── fraud_detection_pipeline.pkl  # Trained scikit-learn pipeline (saved with joblib)
├── requirements.txt              # Python dependencies
└── README.md
```

## Future Improvements

- Address the low precision on the fraud class with alternative approaches (e.g. tree-based models, SMOTE oversampling, or threshold tuning) to reduce false positives
- Add engineered features such as balance deltas
- Add model evaluation visuals (confusion matrix, ROC curve) directly in the app
