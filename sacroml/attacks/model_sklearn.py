"""Sklearn target models."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import sklearn

from sacroml.attacks.model import Model, ModelTask

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SklearnModel(Model):
    """Interface to sklearn.base.BaseEstimator models."""

    def __init__(
        self,
        model: sklearn.base.BaseEstimator,
        model_path: str = "",
        model_module_path: str = "",
        model_name: str = "",
        model_task: str = "",
        model_params: dict | None = None,
        train_module_path: str = "",
        train_params: dict | None = None,
    ) -> None:
        """Instantiate a target model.

        Parameters
        ----------
        model : sklearn.base.BaseEstimator
            Scikit-learn model.
        model_path : str
            Path (including extension) of a saved model.
        model_module_path : str
            Path (including extension) of Python module containing model class.
        model_name : str
            Class name of model.
        model_task : str
            Model task: regressor, classifier, etc.
        model_params : dict | None
            Hyperparameters for instantiating the model.
        train_module_path : str
            Path (including extension) of Python module containing train function.
        train_params : dict | None
            Hyperparameters for training the model.
        """
        if not model_task:
            model_task = self.get_model_task(model)
            logger.warning(f"Assuming '{model_task}' model since 'model_task' empty")

        super().__init__(
            model=model,
            model_path=model_path,
            model_module_path=model_module_path,
            model_name=model_name,
            model_task=model_task,
            model_params=model_params,
            train_module_path=train_module_path,
            train_params=train_params,
        )

    def get_generalisation_gap(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> float:
        """Return the model generalisation gap for a set of samples.

        The generalisation gap is the test error minus the train error,
        positive when the model performs worse on unseen data (e.g. due to
        overfitting). Regression uses mean squared error; classification
        uses error = 1 - accuracy.

        Parameters
        ----------
        X_train : np.ndarray
            Features of the training samples to be scored.
        y_train : np.ndarray
            Labels of the training samples to be scored.
        X_test : np.ndarray
            Features of the test samples to be scored.
        y_test : np.ndarray
            Labels of the test samples to be scored.

        Returns
        -------
        float
            Model generalisation gap (test error - train error).
        """
        model = self.model

        if hasattr(model, "score"):
            try:
                if self.model_task in (ModelTask.REGRESSOR, ModelTask.PREPROCESSOR):
                    return float(
                        np.mean(self.get_losses(X_test, y_test))
                        - np.mean(self.get_losses(X_train, y_train))
                    )

                train = model.score(X_train, y_train)
                test = model.score(X_test, y_test)
                return (1.0 - test) - (1.0 - train)

            except sklearn.exceptions.NotFittedError:  # pragma: no cover
                return np.nan

        return np.nan  # pragma: no cover

    def get_losses(self, X: np.ndarray, y: np.ndarray) -> np.array:
        """Return the losses for a given set of samples.

        Parameters
        ----------
        X : np.ndarray
            Features of the records for whicgh losses are required
        y : np.ndarray
            Actual labels

        Returns
        -------
        np.array
            Per-record MSE for regressors,
            1.0 minus the correct-label probability for classifiers,
            or reconstruction MSE for preprocessors.
        """
        if self.model_task == ModelTask.REGRESSOR:
            predictions = np.asarray(self.predict(X)).reshape(len(X), -1)
            labels = np.asarray(y).reshape(len(X), -1)
            return np.mean((predictions - labels) ** 2, axis=1)

        if self.model_task == ModelTask.CLASSIFIER:
            labelidxs = self.get_label_indices(y)
            numrows = len(X)
            allprobs = self.model.predict_proba(X)
            losses = np.zeros(numrows)
            for i in range(numrows):
                losses[i] = 1.0 - allprobs[i, labelidxs[i]]
            return losses

        if self.model_task == ModelTask.PREPROCESSOR:
            recons = self.model.inverse_transform(self.model.transform(X))
            return np.mean((X - recons) ** 2, axis=1)

        raise ValueError(f"Unsupported 'model_task': '{self.model_task}'")

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return the model scores for a set of samples.

        Parameters
        ----------
        X : np.ndarray
            Features of the samples to be scored.
        y : np.ndarray
            Labels of the samples to be scored.

        Returns
        -------
        float
            Model score.
        """
        return self.model.score(X, y)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return the transformed data.

        Parameters
        ----------
        X : np.ndarray
            Data to be transformed.

        Returns
        -------
        np.ndarray
            Transformed data.
        """
        return self.model.transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Return the inverse transformed data.

        Parameters
        ----------
        X : np.ndarray
            Data to be transformed.

        Returns
        -------
        np.ndarray
            Inverse transformed data.
        """
        return self.model.inverse_transform(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the model predictions for a set of samples.

        Parameters
        ----------
        X : np.ndarray
            Features of the samples to be predicted.

        Returns
        -------
        np.ndarray
            Model predictions.
        """
        return self.model.predict(X)

    def fit(self, X: np.ndarray, y: np.ndarray) -> Model:
        """Fit the model.

        Parameters
        ----------
        X : np.ndarray
            Features of the samples to be fitted.
        y : np.ndarray
            Labels of the samples to be fitted.

        Returns
        -------
        self
            Fitted model.
        """
        self.model = sklearn.base.clone(self.model)
        return self.model.fit(X, y)

    def clone(self) -> Model:
        """Return a copy of the model.

        Returns
        -------
        Model
            A cloned model.
        """
        model: sklearn.base.BaseEstimator = sklearn.base.clone(self.model)
        return SklearnModel(model, model_task=self.model_task)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the model predicted probabilities for a set of samples.

        Parameters
        ----------
        X : np.ndarray
            Features of the samples whose probabilities are to be returned.

        Returns
        -------
        np.ndarray
            Predicted probabilities.
        """
        return self.model.predict_proba(X)

    @staticmethod
    def get_model_task(model: sklearn.base.BaseEstimator) -> ModelTask:
        """Return the inferred task of a sklearn model.

        Parameters
        ----------
        model : sklearn.base.BaseEstimator
            Model.

        Returns
        -------
        ModelTask
            The task of the model, e.g., 'classifier'.
        """
        if sklearn.base.is_classifier(model):
            return ModelTask.CLASSIFIER
        if sklearn.base.is_regressor(model):
            return ModelTask.REGRESSOR
        if sklearn.base.is_clusterer(model):
            return ModelTask.CLUSTERER
        if hasattr(model, "transform"):
            return ModelTask.PREPROCESSOR
        return ModelTask.CLASSIFIER

    def get_classes(self) -> np.ndarray:
        """Return the classes the model was trained to predict.

        Returns
        -------
        np.ndarray
            Classes.
        """
        return self.model.classes_

    def set_params(self, **kwargs: object) -> Model:
        """Set the parameters of this model.

        Parameters
        ----------
        **kwargs : dict
            Model parameters.

        Returns
        -------
        self
            Instance of model class.
        """
        return self.model.set_params(**kwargs)

    def get_params(self) -> dict:
        """Get the parameters of this model.

        Returns
        -------
        dict
            Model parameters.
        """
        return self.model.get_params()

    def save(self, path: str) -> None:
        """Save the model to persistent storage.

        Parameters
        ----------
        path : str
            Path including file extension to save model.
        """
        ext: str = Path(path).suffix
        if ext == ".pkl":
            with open(path, "wb") as fp:
                pickle.dump(self.model, fp, protocol=pickle.HIGHEST_PROTOCOL)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported file format for saving a model: {ext}")

    @classmethod
    def load(
        cls,
        model_path: str,
        model_module_path: str,
        model_name: str,
        model_task: str,
        model_params: dict,
        train_module_path: str,
        train_params: dict,
    ) -> SklearnModel:
        """Load the model from persistent storage.

        Parameters
        ----------
        model_path : str
            Path (including file extension) of a saved model.
        model_module_path : str
            Path (including file extension) of Python module containing model class.
        model_name : str
            Class name of model.
        model_task : str
            Model task: regressor, classifier, etc.
        model_params : dict
            Hyperparameters for instantiating the model.
        train_module_path : str
            Path (including extension) of Python module containing train function.
        train_params : dict
            Hyperparameters for training the model.

        Returns
        -------
        SklearnModel
            A loaded sklearn model.
        """
        ext: str = Path(model_path).suffix
        if ext == ".pkl":
            with open(model_path, "rb") as fp:
                model = pickle.load(fp)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported file format for loading a model: {ext}")
        return cls(
            model,
            model_path=model_path,
            model_module_path=model_module_path,
            model_name=model_name,
            model_task=model_task,
            model_params=model_params,
            train_module_path=train_module_path,
            train_params=train_params,
        )
