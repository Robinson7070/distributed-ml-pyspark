# Distributed Machine Learning with PySpark

Eight weeks of applied machine learning using Apache PySpark MLlib
on real-world datasets ranging from 768 records to 1 million rows.

---

## Portfolio Overview

| Week | Algorithm | Dataset | Scale | Key Metric |
|------|-----------|---------|-------|------------|
| 2 | Exploratory Data Analysis | Airline Delays | 400K records | 7 analytical questions |
| 3 | Multiple Linear Regression | Property Prices | 1M records | R², RMSE |
| 4 | Logistic Regression + Chi-Square | Diabetes (Pima) | 768 records | ROC-AUC, F1 |
| 5 | Decision Tree + One-vs-Rest | Multi-class | Synthetic | Weighted F1 |
| 6 | TF-IDF & Word2Vec | News Categories | NLP | Classification Accuracy |
| 8 | Naïve Bayes (3 variants) | Enron Emails | 50K emails | Precision, Recall, F1 |
| 9 | Linear SVM | IMDB Reviews | 50K reviews | Accuracy, F1 |
| 10 | Linear Regression + GBT | Bitcoin Historical | Time-series | RMSE, Directional Accuracy |

---

## Technical Highlights

- **Full PySpark MLlib pipeline** throughout: `VectorAssembler →
  StandardScaler → Model → Evaluator` applied consistently
- **Distributed processing** on datasets up to 1 million records —
  beyond single-machine memory limits
- **NLP pipeline** — TF-IDF and Word2Vec text vectorisation for
  news category classification
- **Time-series forecasting** — chronological train/test split,
  lag features, rolling statistics for Bitcoin price prediction
- **Ensemble methods** — Gradient Boosted Trees vs Linear Regression
  with directional accuracy evaluation for financial data
- **Three Naïve Bayes variants** compared on Enron spam dataset
- **Data leakage prevention** — time-based splits enforced for
  all sequential data tasks

---

## Key Learnings

**1. Feature engineering beats algorithm choice**
Across every week, feature selection and engineering had a larger
impact on performance than switching algorithms. Most evident in
Week 10 where lag features transformed raw price data into a
learnable supervised problem.

**2. The Spark aggregation pattern**
Aggregate large datasets in Spark, convert only small result
DataFrames to pandas for plotting. Maintains memory efficiency
while preserving full visualisation flexibility.

**3. Evaluation must match the problem**
Regression → RMSE/MAE/R². Binary classification → ROC-AUC,
precision, recall, F1. Time-series → directional accuracy in
addition to numerical error. Wrong metric = misleading results.

**4. Data leakage is the most dangerous failure mode**
Random train-test splits are invalid for time-series. Week 10
demonstrated why chronological splitting is non-negotiable for
any sequential data problem.

**5. Interpretability matters in production**
Decision trees offer human-readable rules. Linear coefficients
show feature directions. GBT feature importances identify key
drivers. For business and regulatory contexts, interpretability
is often as important as accuracy.

---

## Week Highlights

### Week 3 — Linear Regression on 1M Records
Distributed multiple linear regression on a synthetic property
price dataset with 1 million rows. Demonstrated Spark's ability
to process datasets that exceed single-machine RAM, comparing
feature combinations and evaluating with R² and RMSE.

### Week 8 — Naïve Bayes Spam Classification
Three Naïve Bayes variants (Multinomial, Bernoulli, Complement)
compared on the Enron email dataset. Complement NB consistently
outperformed on imbalanced classes — consistent with published
literature on spam classification.

### Week 9 — SVM Sentiment Analysis
Linear SVM on 50,000 IMDB movie reviews. Full NLP preprocessing
pipeline: tokenisation, stop word removal, TF-IDF vectorisation,
L2 normalisation. Evaluated with accuracy, F1, and confusion matrix.

### Week 10 — Bitcoin Time-Series Forecasting
Temporal feature engineering: lag features, rolling means,
rolling standard deviation. Chronological 80/20 split to prevent
leakage. Linear Regression vs GBT compared on RMSE, MAE, and
directional accuracy. GBT feature importance confirmed Lag_1_Close
as the dominant predictor — consistent with efficient market
hypothesis.

---

## Stack

- Apache PySpark 4.0 · PySpark MLlib
- Python 3.x · Pandas · NumPy · Matplotlib · Seaborn
- Google Colab (cloud execution)

---

## How to Run

1. Open the notebook in Google Colab or Kaggle
2. Run the setup cell — PySpark installs automatically via pip
3. Each week is self-contained — run sequentially or jump to
   any week independently
4. Datasets are loaded from public sources or generated
   synthetically within the notebook

---

## Project Context

Individual weekly lab portfolio for **CN7030 Machine Learning on
Big Data**, MSc Artificial Intelligence and Data Science,
University of East London, April 2026.
