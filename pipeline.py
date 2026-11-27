"""Predictive analysis pipeline: preprocessing, feature engineering, model selection, evaluation.

Usage:
    python pipeline.py                                  # built-in breast cancer dataset
    python pipeline.py --csv data.csv --target label    # your own CSV
    python pipeline.py --missing 0.05                   # inject 5% missing values to exercise imputation

Model selection uses stratified cross-validation on the training split only.
The held-out test split is used exactly once, for the final report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SEED = 42


class LogSkewed(BaseEstimator, TransformerMixin):
    """Feature engineering: log1p-transform non-negative columns with strong right skew.

    Which columns to transform is learned from the training data only (no leakage).
    """

    def __init__(self, skew_threshold: float = 1.0):
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.cols_ = []
        for j in range(X.shape[1]):
            col = X[:, j]
            col = col[~np.isnan(col)]
            if len(col) > 2 and col.min() >= 0 and pd.Series(col).skew() > self.skew_threshold:
                self.cols_.append(j)
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        for j in self.cols_:
            X[:, j] = np.log1p(X[:, j])
        return X

    def get_feature_names_out(self, names=None):
        return names


def load_data(csv: str | None, target: str | None) -> tuple[pd.DataFrame, pd.Series, str]:
    if csv:
        df = pd.read_csv(csv)
        if target not in df.columns:
            raise ValueError(f"target column '{target}' not found in {csv}")
        df = df.dropna(subset=[target])
        return df.drop(columns=[target]), df[target], Path(csv).name
    from sklearn.datasets import load_breast_cancer

    d = load_breast_cancer(as_frame=True)
    return d.data, d.target, "sklearn breast cancer (UCI Wisconsin diagnostic, 569 samples)"


def inject_missing(X: pd.DataFrame, frac: float, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = X.copy()
    mask = rng.random(X.shape) < frac
    return X.mask(mask)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log_skewed", LogSkewed()),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers = []
    if numeric:
        transformers.append(("num", num_pipe, numeric))
    if categorical:
        transformers.append(("cat", cat_pipe, categorical))
    return ColumnTransformer(transformers)


def candidate_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "svm_rbf": SVC(random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
        "gradient_boosting": GradientBoostingClassifier(random_state=SEED),
        "knn": KNeighborsClassifier(n_neighbors=7),
    }


def make_pipeline(X: pd.DataFrame, model, k_features: int | str = "all") -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor(X)),
        ("select", SelectKBest(f_classif, k=k_features)),
        ("model", model),
    ])


def compare_models(X_train, y_train, folds: int = 5) -> pd.DataFrame:
    """Cross-validate every candidate on the training split and return a ranked table."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    avg = "binary" if y_train.nunique() == 2 else "macro"
    scoring = {
        "accuracy": "accuracy",
        "precision": f"precision_{avg}" if avg == "macro" else "precision",
        "recall": f"recall_{avg}" if avg == "macro" else "recall",
        "f1": f"f1_{avg}" if avg == "macro" else "f1",
    }
    rows = []
    for name, model in candidate_models().items():
        res = cross_validate(make_pipeline(X_train, model), X_train, y_train, cv=cv, scoring=scoring)
        row = {"model": name}
        for m in scoring:
            row[f"cv_{m}"] = res[f"test_{m}"].mean()
        row["cv_f1_std"] = res["test_f1"].std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cv_f1", ascending=False).reset_index(drop=True)


def evaluate(pipe: Pipeline, X_test, y_test) -> dict:
    pred = pipe.predict(X_test)
    avg = "binary" if y_test.nunique() == 2 else "macro"
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, average=avg, zero_division=0),
        "recall": recall_score(y_test, pred, average=avg, zero_division=0),
        "f1": f1_score(y_test, pred, average=avg, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "per_class": classification_report(y_test, pred, output_dict=True, zero_division=0),
    }


def run(csv: str | None = None, target: str | None = None, missing: float = 0.0,
        out_dir: str = "results") -> dict:
    X, y, source = load_data(csv, target)
    if missing > 0:
        X = inject_missing(X, missing)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    comparison = compare_models(X_train, y_train)
    best_name = comparison.loc[0, "model"]

    best = make_pipeline(X_train, candidate_models()[best_name])
    best.fit(X_train, y_train)
    test_metrics = evaluate(best, X_test, y_test)

    report = {
        "dataset": source,
        "samples": int(len(X)),
        "features": int(X.shape[1]),
        "missing_fraction_injected": missing,
        "selected_model": best_name,
        "cv_comparison": comparison.round(4).to_dict(orient="records"),
        "test_metrics": test_metrics,
    }
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    comparison.round(4).to_csv(out / "model_comparison.csv", index=False)
    joblib.dump(best, out / "best_model.joblib")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--target")
    p.add_argument("--missing", type=float, default=0.0)
    p.add_argument("--out", default="results")
    a = p.parse_args()

    r = run(a.csv, a.target, a.missing, a.out)
    print(f"Dataset: {r['dataset']}  ({r['samples']} samples, {r['features']} features)\n")
    print("Cross-validated model comparison (training split, 5-fold):")
    print(pd.DataFrame(r["cv_comparison"]).to_string(index=False), "\n")
    t = r["test_metrics"]
    print(f"Selected model: {r['selected_model']}")
    print(f"Held-out test  accuracy={t['accuracy']:.4f}  precision={t['precision']:.4f}  "
          f"recall={t['recall']:.4f}  f1={t['f1']:.4f}")
    print("Confusion matrix:", t["confusion_matrix"])


if __name__ == "__main__":
    main()
