# Bank-Deposit-Prediction

Predicts whether a customer is likely to subscribe to a bank deposit scheme using a Random Forest Classifier based on demographic, financial, and campaign-related information.

## Features

- Data Cleaning and Preprocessing
- Handling Missing Values and Duplicates
- Removal of Unknown Categories
- Age and Balance Categorization
- Categorical Data Encoding
- Random Forest Classification
- Model Evaluation using Accuracy Score
- Confusion Matrix Analysis
- Classification Report Generation

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset

The dataset contains customer information such as:

- Age
- Job Type
- Marital Status
- Education Level
- Account Balance
- Housing Loan Status
- Personal Loan Status
- Call Duration
- Deposit Subscription Status (Target Variable)

## Machine Learning Workflow

1. Load Dataset
2. Data Cleaning
3. Remove Unknown Records
4. Exploratory Data Analysis
5. Feature Engineering
6. Encode Categorical Variables
7. Train-Test Split
8. Train Random Forest Model
9. Evaluate Model Performance

## Model

Algorithm Used:

- Random Forest Classifier

## Evaluation Metrics

- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1 Score

## Project Structure

```text
Bank-Deposit-Prediction/
│
├── code.py
├── bank_decision_tree_classifier.csv
└── README.md
```

## Results

The Random Forest model was evaluated using a test dataset and performance metrics including accuracy, precision, recall, and F1-score.

**Model Accuracy:** 71%

## Future Improvements

- Use One-Hot Encoding instead of Label Encoding
- Hyperparameter Tuning using GridSearchCV
- Feature Importance Analysis
- Cross Validation
- Compare with Decision Tree, XGBoost, and Logistic Regression
- Deploy using Streamlit

## Author

Dhananjay Divekar
