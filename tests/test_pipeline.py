import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline as p


@pytest.fixture(scope="module")
def data():
    X, y, _ = p.load_data(None, None)
    return X, y


def test_loads_expected_shape(data):
    X, y = data
    assert X.shape == (569, 30) and set(y) == {0, 1}


def test_inject_missing_fraction(data):
    X, _ = data
    Xm = p.inject_missing(X, 0.1)
    frac = Xm.isna().to_numpy().mean()
    assert 0.08 < frac < 0.12
    assert not X.isna().any().any()  # original untouched


def test_preprocessor_handles_missing_and_categoricals():
    X = pd.DataFrame({
        "a": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
        "b": ["x", "y", None, "x", "y", "x"],
    })
    out = p.build_preprocessor(X).fit_transform(X)
    assert not np.isnan(np.asarray(out)).any()
    assert out.shape[0] == 6


def test_log_transform_learns_columns_from_fit_only():
    train = np.array([[0.0, 1], [1.0, 2], [2.0, 3], [1000.0, 4], [2000.0, 5], [5000.0, 6]])
    t = p.LogSkewed().fit(train)
    assert 0 in t.cols_ and 1 not in t.cols_
    assert np.isclose(t.transform(np.array([[3.0, 1.0]]))[0, 0], np.log1p(3.0))


def test_model_comparison_is_ranked(data):
    X, y = data
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=p.SEED)
    table = p.compare_models(X_train, y_train, folds=3)
    assert list(table["cv_f1"]) == sorted(table["cv_f1"], reverse=True)
    assert set(table["model"]) == set(p.candidate_models())


def test_run_reports_all_metrics_and_is_reproducible(tmp_path):
    r1 = p.run(out_dir=str(tmp_path / "a"))
    r2 = p.run(out_dir=str(tmp_path / "b"))
    for k in ("accuracy", "precision", "recall", "f1"):
        assert 0.0 <= r1["test_metrics"][k] <= 1.0
    assert r1["test_metrics"] == r2["test_metrics"]
    assert (tmp_path / "a" / "best_model.joblib").exists()


def test_pipeline_survives_missing_data(tmp_path):
    r = p.run(missing=0.05, out_dir=str(tmp_path))
    assert r["test_metrics"]["f1"] > 0.8
