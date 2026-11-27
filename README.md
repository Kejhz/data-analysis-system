# Intelligent Data Analysis System

A predictive analysis pipeline built on scikit-learn.

## Pipeline
1. **Preprocessing:** median/most-frequent imputation, one-hot encoding for categoricals, scaling.
2. **Feature engineering:** log transform of strongly right-skewed columns (chosen on training data only), then ANOVA F-test feature selection.
3. **Model selection:** five candidates (logistic regression, RBF SVM, random forest, gradient boosting, k-NN) compared with stratified 5-fold cross-validation on the training split.
4. **Evaluation:** the best model is scored once on a held-out 20% test split with accuracy, precision, recall, F1 and a confusion matrix.

## Run
```bash
pip install -r requirements.txt
python pipeline.py                                   # built-in breast cancer dataset
python pipeline.py --missing 0.05                    # inject 5% missing values
python pipeline.py --csv data.csv --target label     # your own data
python -m pytest tests
```
Outputs go to `results/` (report.json, model_comparison.csv, best_model.joblib).

## Results (UCI Wisconsin diagnostic breast cancer, 569 samples, 30 features)
| Model | CV accuracy | CV F1 |
|---|---|---|
| logistic regression | 0.976 | 0.981 |
| SVM (RBF) | 0.971 | 0.977 |
| random forest | 0.963 | 0.970 |
| k-NN | 0.958 | 0.967 |
| gradient boosting | 0.952 | 0.961 |

Selected model: logistic regression. Held-out test: accuracy 0.974, precision 0.986, recall 0.972, F1 0.979.
The test set is small (114 samples), so treat these as estimates rather than guarantees.
