# Credit Risk Analysis Project

## Introduction
This project focuses on developing and evaluating a machine learning model to assess credit risk using historical loan data from a peer-to-peer lending platform. The primary objective is to determine borrower creditworthiness and accurately predict the likelihood of loan default.

## Dataset
The dataset consists of the following features:

- `loan_size`: The size of the loan
- `interest_rate`: The interest rate of the loan
- `borrower_income`: The income of the borrower
- `debt_to_income`: The ratio of the borrower's debt to their income
- `num_of_accounts`: The number of accounts the borrower has
- `derogatory_marks`: The number of derogatory marks on the borrower's credit history
- `total_debt`: The total debt of the borrower
- `loan_status`: The target variable, indicating whether the loan is healthy (0) or high-risk (1)

## Steps

### 1. Data Exploration and Preprocessing
The dataset is loaded and examined to understand its structure, distributions, and statistical properties. Features and target variables are separated for modeling.
- Load the dataset
- Explore the dataset structure and statistics
- Split the data into features (X) and target (y)

### 2. Feature Engineering
-All numerical features are standardized using StandardScaler to ensure uniform feature contribution during model training.

### 3. Handling Imbalanced Data
- Oversample the minority class (high-risk loans) using SMOTE

### 4. Model Training and Evaluation
- Split the resampled data into train and test sets
- Train a logistic regression model on the training data
- Evaluate the model's performance on the test data using classification report and confusion matrix

### 5. Hyperparameter Tuning
- Perform grid search cross-validation to tune the hyperparameters of the logistic regression model

### 6. Model Comparison
- Train a random forest classifier
- Calculate and compare the ROC AUC scores of logistic regression and random forest

### 7. Model Interpretability
- Calculate and print the feature importances using permutation importance

### 8. Exploratory Data Analysis (EDA)
- Generate a correlation matrix to visualize feature relationships
- Create a box plot for outlier detection

### 9. Feature Selection
- Compute mutual information between features and the target variable
- Select the top k features based on mutual information scores

### 10. Ensemble Methods (XGBoost)
- Train an XGBoost classifier
- Evaluate the XGBoost model's performance using the classification report

### 11. Hyperparameter Tuning (XGBoost)
- Perform randomized search cross-validation to tune the hyperparameters of the XGBoost model

### 12. Cross-Validation
- Perform 5-fold cross-validation for the logistic regression model
- Print the cross-validation scores and the mean score

### 13. Final Outcome
- Select the best-performing model (tuned XGBoost)
- Make predictions on the test data
- Print the final classification report

## Results
The optimized XGBoost model achieves near-perfect performance, with an accuracy of 1.00 and exceptional precision, recall, and F1-scores for both healthy and high-risk loan categories. This demonstrates strong predictive power in identifying potential defaults.

## Conclusion
This project presents an end-to-end credit risk modeling pipeline, incorporating data preprocessing, imbalance handling, feature engineering, multiple machine learning models, hyperparameter tuning, and interpretability techniques. By leveraging advanced ensemble methods like XGBoost and rigorous evaluation strategies, the project effectively addresses the complexities of credit risk prediction and delivers a highly reliable classification model.