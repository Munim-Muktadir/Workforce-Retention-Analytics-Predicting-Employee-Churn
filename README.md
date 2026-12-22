# Workforce Retention Analytics: Predicting Employee Churn

**Course:** MIS444, Predictive Analytics in Business
**Problem type:** Binary classification (`left`: 1 = employee left, 0 = employee stayed)
**Tools:** Python, Jupyter Notebook, scikit-learn

---

## 1. Project Overview

Replacing an employee is expensive: recruiting, training and lost productivity all add up. This project uses machine learning to predict **which employees are likely to leave**, so HR can step in early with targeted retention actions.

The full workflow follows the course requirements: data collection, preprocessing, EDA, feature selection, model building, optimization, evaluation, and business insights.

## 2. Dataset

- **Source:** [Kaggle: HR Analytics](https://www.kaggle.com/datasets/giripujar/hr-analytics)
- **File:** `MIS444_Dataset.csv`
- **Size:** 14,999 employee records, 10 columns (11,991 rows after removing duplicates)

| Column | Description |
|---|---|
| `satisfaction_level` | Employee satisfaction score (0 to 1) |
| `last_evaluation` | Score from the last performance evaluation (0 to 1) |
| `number_project` | Number of projects the employee worked on |
| `average_montly_hours` | Average monthly working hours (renamed to `average_monthly_hours` in the notebook) |
| `time_spend_company` | Years at the company |
| `Work_accident` | Workplace accident (1 = yes, 0 = no) |
| `promotion_last_5years` | Promoted in the last 5 years (1 = yes, 0 = no) |
| `Department` | Department of the employee |
| `salary` | Salary level (low / medium / high) |
| `left` | **Target:** 1 = left, 0 = stayed |

## 3. Methodology

| Step | What was done |
|---|---|
| **Data preprocessing** | Checked missing values (none), fixed a misspelled column name, removed 3,008 duplicate rows, capped outliers with the IQR method, one-hot encoded `Department` and `salary`, split 70/30 (stratified) |
| **EDA** | Target distribution, feature distributions, churn rate by projects, tenure, salary and department, satisfaction vs hours scatter plot, correlation heatmap |
| **Feature selection** | Random Forest importance (training data only); kept the 5 features above average importance. Accuracy is the same as with all 18 features |
| **Models** | Logistic Regression (with polynomial features), Decision Tree, Random Forest |
| **Optimization** | GridSearchCV with 5-fold cross-validation (scored on F1) for all three models |
| **Evaluation** | Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrix, ROC curves, 5-fold cross-validation |

**Selected features:** `satisfaction_level`, `number_project`, `time_spend_company`, `average_monthly_hours`, `last_evaluation`

## 4. Results

Test-set results after optimization. Precision, Recall and F1 are averaged over both classes (stayed and left):

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (polynomial, tuned) | 97.80% | 96.35% | 95.66% | 96.00% | 97.51% |
| Decision Tree (tuned) | 98.19% | 97.25% | 96.17% | 96.70% | 97.28% |
| **Random Forest (tuned)** | **98.58%** | **98.58%** | **96.27%** | **97.38%** | **98.13%** |

**Best model: Random Forest.** 5-fold cross-validation gives about 98.4% accuracy with a standard deviation of about 0.2%, so the result is stable.

**Leaver class only (the employees who actually left):**

| Model | Precision | Recall | F1-score |
|---|---|---|---|
| Logistic Regression (polynomial, tuned) | 94.20% | 92.46% | 93.32% |
| Decision Tree (tuned) | 95.86% | 93.13% | 94.48% |
| Random Forest (tuned) | 98.58% | 92.80% | 95.60% |

The best model caught 554 of the 597 leavers in the test set, with only 8 false alarms. Leaver recall stays at about 93% because roughly 7% of leavers look like typical stayers on every available feature.

## 5. Key Findings

- **Satisfaction is the strongest predictor** (about 37% of the model's decisions), followed by number of projects (21%), tenure (16%), monthly hours (14%) and last evaluation (12%).
- **Workload is U-shaped:** employees with 2 projects churn at 54%, with 3 to 4 projects at 1% to 6%, and with 6 to 7 projects at 45% to 100%.
- **Year 5 is the danger zone:** churn peaks at 45% at five years of tenure.
- **Three leaver groups exist:** burnt-out high performers, disengaged low performers, and satisfied but heavily-worked top performers.
- **Salary matters:** low-salary employees churn at 20.5%, versus 4.8% for high-salary employees. Department has only a weak effect.
- **Plain Logistic Regression scores only about 81%** because churn depends on interactions between features. Adding polynomial terms lifts it to about 98%.

## 6. Business Recommendations

1. Run a quarterly **early-warning dashboard** and send the high-risk list to HR.
2. **Balance workloads:** flag employees with 6 or more projects or 240+ monthly hours.
3. **Re-engage under-utilised staff** (employees with only 2 projects).
4. Build a **career path for years 3 to 5**, when churn peaks.
5. Track **satisfaction** with short quarterly pulse surveys.
6. Review **pay** for low-salary roles that appear often in the high-risk list.

The model should be used to support employees, never to penalise them.

## 7. How to Run

1. Clone or download this repository.
2. Install the requirements:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. Keep `MIS444_Dataset.csv` in the same folder as the notebook.
4. Start Jupyter and open the notebook:
   ```
   jupyter notebook
   ```
5. Run all cells from the top (Kernel, then Restart & Run All).

**Requirements:** Python 3.9 or newer, pandas, numpy, matplotlib, seaborn, scikit-learn.

## 8. Repository Structure

```
.
├── Employee_Churn_Prediction_MIS444.ipynb   # Full project notebook
├── MIS444_Dataset.csv                       # Dataset
└── README.md                                # This file
```

## 9. Limitations

- This is a well-known public dataset with very clean patterns, so around 98% accuracy is achievable. Real HR data is noisier and would score lower.
- It is unknown when satisfaction was recorded. If it was recorded after the decision to leave, the model could not give an early warning.
- Duplicate rows were assumed to be data errors. Some may be genuine employees with similar profiles.
- Correlation is not causation: the model shows who is at risk, not necessarily why.
- The polynomial Logistic Regression is hard to interpret, so the Random Forest importance chart is used to explain the drivers of churn.

**Possible improvements:** gradient boosting (XGBoost), SHAP explanations, additional features such as manager quality or market pay, and fairness checks across employee groups before deployment.
