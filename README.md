# Wine Quality Prediction

This project is a Machine Learning pipeline designed to predict the quality of red wine based on its physiochemical properties using standard data science practices.

## Overview
The dataset contains various chemical features of red wine (e.g., fixed acidity, citric acid, pH, alcohol content) and an associated quality rating (scored from 3 to 8). 

The pipeline explores the data, groups quality ratings into categorical classifications (Poor, Good, Premium), mathematically balances the dataset, and ultimately trains models to predict these categories.

## Key Features
1. **Exploratory Data Analysis (EDA):** Visualizing distributions and constructing correlation heatmaps using `seaborn` and `matplotlib`. Identifying and removing extreme outliers using the Interquartile Range (IQR) method.
2. **Train-Test Integrity & SMOTE:** To address the severe class imbalance in red wine ratings, the Synthetic Minority Over-sampling Technique (SMOTE) is strictly applied *after* splitting the data, ensuring the testing set remains completely unseen by the synthetic upsampler.
3. **Machine Learning Classifiers:** Several models are fitted and evaluated for benchmark testing:
   - Logistic Regression
   - Decision Tree Classifier
   - K-Nearest Neighbors (KNN)
   - Random Forest Classifier (100 estimators)
4. **Model Serialization:** The best performing model logic is saved as a `.pkl` file via `joblib` so it can be deployed rapidly into an API backend.

## Setup & Execution

1.  **Install Dependencies:** Ensure you have Python installed, then install all necessary modules natively via Terminal or Command Prompt:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Dataset Details:** Ensure the `red-winequality.csv` dataset is present in the path referenced at the top of your notebook.

3.  **Usage:** Launch Jupyter Notebook or double-click `wineprediction.ipynb` in VS Code to run the analytical cells sequentially from top to bottom!
