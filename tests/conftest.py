"""Pytest configuration for the test suite."""

import matplotlib as mpl

mpl.use("Agg")

import contextlib
import os
import shutil
from datetime import date

import numpy as np
import pytest
import sklearn
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from sacroml.attacks.target import Target
from tests.attacks.sklearn_dataset import _generate_nursery_data

np.random.seed(1)


def pytest_sessionfinish(session, exitstatus):
    """Remove test-created target directories after all tests complete."""
    for folder in ("target_pytorch", "target_sklearn"):
        with contextlib.suppress(Exception):
            shutil.rmtree(folder)


folders = [
    "RES",
    "dt.sav",
    "fit.tf",
    "fit2.tf",
    "outputs",
    "output_attribute",
    "outputs_instance_based",
    "output_lira",
    "output_pca",
    "output_pytorch",
    "output_sklearn",
    "output_classifier",
    "outputs_factory",
    "outputs_lira",
    "outputs_multiple_attacks",
    "outputs_structural",
    "refit.tf",
    "release_dir",
    "save_test",
    "target",
    "target_factory",
    "target_pca",
    "target_sklearn",
    "target_pytorch",
    "target_pytorch_bs",
    "target_pytorch_bs_none",
    "target_pytorch_old",
    "test_lira_target",
    "test_output_lira",
    "test_output_sa",
    "test_output_lira_predictions_only",
    "test_output_lira_two_runs",
    "test_output_classifier",
    "test_classifier_target",
    "tests/test_aia_target",
    "tests/test_multiple_target",
    "tfsaves",
    "training_artefacts",
]

files = [
    "1024-ClassifierAttack.png",
    "2048-ClassifierAttack.png",
    "attack.txt",
    "attack.yaml",
    "dummy.pkl",
    "dummy.sav",
    "dummy_model.txt",
    "example_filename.json",
    "filename_should_be_changed.txt",
    "filename_to_rewrite.json",
    "results.txt",
    "rf_test.pkl",
    "rf_test.sav",
    "target.json",
    "test.json",
    "test_data.csv",
    "test_preds.csv",
    "train_data.csv",
    "train_preds.csv",
    "unpicklable.pkl",
    "unpicklable.sav",
    "ypred_test.csv",
    "ypred_train.csv",
]


@pytest.fixture(name="cleanup", autouse=True)
def _cleanup():
    """Remove created files and directories."""
    yield

    for folder in folders:
        with contextlib.suppress(Exception):
            shutil.rmtree(folder)

    files.append(  # from attack_report_formater.py
        "ATTACK_RESULTS" + str(date.today().strftime("%d_%m_%Y")) + ".json"
    )

    for file in files:
        with contextlib.suppress(Exception):
            os.remove(file)


@pytest.fixture
def get_target(request) -> Target:
    """Return a target object with test data and fitted model.

    Uses synthetic categorical data generated with make_classification,
    discretised to match the nursery dataset structure.
    """
    model: sklearn.BaseEstimator = request.param

    nursery_data = _generate_nursery_data()
    x = np.asarray(nursery_data.data, dtype=str)
    y = np.asarray(nursery_data.target, dtype=str)
    # change labels from recommend to priority for the two odd cases
    num = len(y)
    for i in range(num):
        if y[i] == "recommend":
            y[i] = "priority"

    indices: list[list[int]] = [
        [0, 1, 2],  # parents
        [3, 4, 5, 6, 7],  # has_nurs
        [8, 9, 10, 11],  # form
        [12, 13, 14, 15],  # children
        [16, 17, 18],  # housing
        [19, 20],  # finance
        [21, 22, 23],  # social
        [24, 25, 26],  # health
        [27],  # dummy
    ]

    # [Researcher] Split into training and test sets
    # target model train / test split - these are strings
    X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
        x, y, test_size=0.05, stratify=y, shuffle=True, random_state=1
    )

    # now resample the training data reduce number of examples
    _, X_train_orig, _, y_train_orig = train_test_split(
        X_train_orig,
        y_train_orig,
        test_size=0.05,
        stratify=y_train_orig,
        shuffle=True,
        random_state=1,
    )

    # [Researcher] Preprocess dataset
    # one-hot encoding of features and integer encoding of labels
    label_enc = LabelEncoder()
    feature_enc = OneHotEncoder()
    X_train = feature_enc.fit_transform(X_train_orig).toarray()
    y_train = label_enc.fit_transform(y_train_orig)
    X_test = feature_enc.transform(X_test_orig).toarray()
    y_test = label_enc.transform(y_test_orig)

    # add dummy continuous valued attribute from N(0.5,0.05)
    rng = np.random.RandomState(1)
    dummy_tr = 0.5 + 0.05 * rng.randn(X_train.shape[0])
    dummy_te = 0.5 + 0.05 * rng.randn(X_test.shape[0])
    dummy_tr = dummy_tr.reshape(-1, 1)
    dummy_te = dummy_te.reshape(-1, 1)

    X_train = np.hstack((X_train, dummy_tr))
    X_train_orig = np.hstack((X_train_orig, dummy_tr))
    X_test = np.hstack((X_test, dummy_te))
    X_test_orig = np.hstack((X_test_orig, dummy_te))
    n_features = np.shape(X_train_orig)[1]

    # fit model
    model.fit(X_train, y_train)

    # wrap
    target = Target(
        model=model,
        dataset_name="nursery",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        X_train_orig=X_train_orig,
        y_train_orig=y_train_orig,
        X_test_orig=X_test_orig,
        y_test_orig=y_test_orig,
    )
    for i in range(n_features - 1):
        target.add_feature(nursery_data.feature_names[i], indices[i], "onehot")
    target.add_feature("dummy", indices[n_features - 1], "float")
    return target


@pytest.fixture
def get_target_multiclass() -> Target:
    """
    Return a target object with multiclass test data and fitted model.

    Uses RF target model with continuous-valued features and
    label encoding for target class.
    """
    # make some data
    X, y = make_classification(
        n_samples=100,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_repeated=0,
        n_classes=4,
        n_clusters_per_class=1,
        random_state=1,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, stratify=y, shuffle=True, random_state=1
    )

    # fit model
    model = RandomForestClassifier(bootstrap=False)
    model.fit(X_train, y_train)

    # wrap
    target = Target(
        model=model,
        dataset_name="multiclass",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        X_train_orig=X_train,
        y_train_orig=y_train,
        X_test_orig=X_test,
        y_test_orig=y_test,
    )
    for i in range(2):
        target.add_feature(f"V{i}", [i], "float")
    return target
