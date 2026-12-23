# Credit Card Fraud Detection

Howdy stranger! This is a small project on credit card fraud detection, based on the well-known [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle.

The goal is not to chase 100% accuracy (a model that never flags anything already gets 99.8%), but to work in a setting that is very common in detection problems: a dataset dominated by the negative class. I have worked with messy data before, but heavy class imbalance is newer to me, so this project is a way to build some hands-on experience with it.

## Dataset

284,807 European card transactions made over two days in September 2013, of which only **492 (0.17%) are frauds**. Features `V1`–`V28` are PCA components (anonymised for confidentiality), plus `Time`, `Amount` and the target `Class`.

The CSV is not included in the repo (~150 MB): download `creditcard.csv` from Kaggle and place it in the project folder.

## Project structure

- **`EDA.ipynb`**: exploratory data analysis. It starts from the basic checks (missing values, data types) and moves on to the most informative features and how to handle possible outliers.
- **`baselines.ipynb`**: preprocessing, models and results analysis.

## Approach

- Stratified 80/20 train-test split and `RobustScaler` fitted on the training set only.
- Three ways of handling the imbalance, applied to the training set only: no resampling (with class weights), random undersampling and SMOTE.
- Three models for each setting: Logistic Regression, Random Forest and XGBoost.
- Evaluation with metrics suited to imbalanced data (Precision, Recall, F1, AUC-ROC and especially **AUC-PR**), plus an **economic analysis** that uses the actual amount of each transaction to estimate how much money every model saves.

## Main results

| Model | Precision | Recall | F1 | AUC-PR | Net savings* |
|---|---|---|---|---|---|
| Logistic Regression | 0.82 | 0.55 | 0.66 | 0.69 | $3,518 |
| Random Forest | 0.91 | 0.70 | 0.79 | 0.82 | $4,578 |
| **XGBoost** | 0.84 | 0.81 | **0.82** | 0.83 | **$6,091** |
| SMOTE XGBoost | 0.42 | 0.86 | 0.57 | **0.84** | $6,070 |

\* Fraud blocked minus investigation cost, assuming $5 per alert, on a test set with 98 frauds worth $8,928 in total. All metrics use the default 0.5 threshold.

Key takeaways:
- **Tree-based models clearly beat logistic regression**, which suggests that fraud patterns are non-linear.
- **AUC-ROC is misleading** here: every model scores above 0.95. AUC-PR is a much more informative metric.
- **Undersampling hurts**: it throws away 99.8% of the legitimate transactions, lowers AUC-PR and floods the reviewers with false alarms, to the point that some undersampled models cost more than they save.
- **SMOTE preserves the ranking ability** of the models (same AUC-PR), but inflates their probabilities: the drop in precision is a threshold problem, not a modelling one.
- From an economic point of view, XGBoost and SMOTE XGBoost are almost equivalent; which one is better depends on the actual cost of reviewing an alert, that I just assumed.

## Possible next steps

- Tune the decision threshold on a validation set, maximising net savings instead of F1.
- Use cross-validation to get more robust estimates (the test set contains only 98 frauds).
- Feature importance analysis.
