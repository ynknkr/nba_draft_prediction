# NBA Draft Prediction

## 1. Project Overview

### Objective

Predict whether a college basketball player will be selected in the NBA Draft using historical player performance statistics.

### Business Problem

NBA teams invest significant resources in scouting and player evaluation. A predictive model can assist decision-makers by identifying players with a high probability of being drafted based on measurable performance indicators. 

## 2. Dataset

- Source: https://www.kaggle.com/competitions/uts-36120-25-sp/data
- Target Variable: `Drafted`
- Class Distribution:
    - Drafted players represented less than 1% of all observations.
    - The dataset was a highly imbalanced classification problem.

## 3. Project Workflow

![Workflow](images/nba_workflow.png)

*Figure 1. Overall Workflow used in this project*

## 4. Exploratory Data Analysis

### Key Findings

- The target variable was highly imbalanced.
![EDA](images/target_distribution.png) 

*Figure 2. Target Class Distribution*

- `porpag`, `dunksmade`, `dunksmiss_dunksmade` and `ht_inches` showed strong relationships with target.
- `conference` also contained predictive power.

### Candidate Features

| Numerical             | Categorical           |
| --------------------- | --------------------- |
| porpag                | conf                  |
| dunksmade             |                       |
| dunksmiss_dunksmade   |                       |
| pts                   |                       |
| ast                   |                       |
| bpm                   |                       |
| obpm                  |                       |
| dbpm                  |                       |
| TS_per                |                       |
| ht_inches             |                       |

## 5. Data Preparation

### Duplicate Removal

- Removed 2,462 fully duplicated records.
- Duplicate `player_id`s were retained as they represented different seasons rather than duplicate observations.

### Height Feature Engineering

The original `ht` feature contained inconsistent formats such as:

```text
11-May
2-Jun
1-Jul
Apr-00
-
0
```

- Unexpected values such as 'Apr-00', '0', '-' and missing values were converted to null values.
- Height values were converted into total inches (`ht_inches`) to create a continuous numerical feature suitable for machine learning models.

### Missing Data

- Missing values were mainly observed in dunk-related features, player height, and several advanced performance metrics.
- Missing values were handled during preprocessing using median (numerial) and most-frequent (categorical) imputation.

### Preprocessing Pipeline

**Numerical Features**

- Median Imputation
- StandardScaler

**Categorical Feature**

- Most Frequent Imputation
- One-Hot Encoding

## 6. Modeling

### Cross Validation Strategy

- Stratified 5-Fold Cross Validation
- Evaluation Metric: ROC-AUC

### Baseline Model

| Model                 | ROC-AUC   |
| --------------------- | --------- |
| Dummy Classifier      | 0.5000    |

### Model Experiments

| Model                 | Mean ROC-AUC   |
| --------------------- | -------------- |
| Logistic Regression   | 0.9886         |
| Random Forest         | 0.9856         |
| XGBoost Classifier    | 0.9861         |

### Final Model

Logistic Regression achieved the highest cross-validated ROC-AUC while remaining simple and interpretable. The final pipeline was saved using Joblib for future inference.

## 7. Model Evaluation

### ROC Curve
![ROC Curve](images/roc_curve.png) 

*Figure 3. ROC Curve of the Final Logistic Regression Model*

### Precision-Recall Curve
![PR Curve](images/pr_curve.png)

*Figure 4. Precision-Recall Curve of the Final Logistic Regression Model*

### Threshold Comparison

| Threshold   | Precision   | Recall   | F1-Score   |
| ----------- | ----------- | -------- | ---------- |
| 0.50        | 0.14        | 0.94     | 0.25       |
| 0.70        | 0.19        | 0.87     | 0.31       |
| 0.80        | 0.22        | 0.82     | 0.34       |
| 0.90        | 0.28        | 0.78     | 0.41       |
| 0.95        | 0.34        | 0.71     | 0.46       |

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

*Figure 5. Confusion Matrix using the selected threshold of 0.95*

### Logistic Regression Coefficient Analysis

![Coefficient Analysis](images/cf_plot.png)

*Figure 6. Numerical Feature Coefficients of the Final Logistic Regression Model*

## 8. Conclusion

- Logistic Regression achieved the best performance (ROC-AUC = **0.9886**).
- Threshold optimisation improved the F1-score from **0.25** to **0.46**.
- `porpag`, `ht_inches`, and `dbpm` were among the strongest numerical predictors.
- The final model identified **26 potential NBA Draft candidates** from the unseen 2020 test dataset.

Overall, the project demonstrates a complete machine learning workflow from exploratory analysis and feature engineering to model development, evaluation, and prediction.

## 9. Tools & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook

## 10. Repository Structure

```text
.
├── data
│   └── raw
├── images                      # Figures used in REAME
├── notebooks                   # EDA and Modeling Notebooks
│   ├── 01_EDA.ipynb
│   └── 02_Modeling.ipynb
├── outputs                     # Saved Model
├── README.md
├── requirements.txt
└── src
```