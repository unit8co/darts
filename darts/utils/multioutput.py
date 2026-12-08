"""
Multi-Output Models for SKLearnModel
------------------------------------
"""

import inspect
from typing import Any

import numpy as np
from joblib import effective_n_jobs
from sklearn.base import is_classifier
from sklearn.multioutput import MultiOutputClassifier as sk_MultiOutputClassifier
from sklearn.multioutput import MultiOutputRegressor as sk_MultiOutputRegressor
from sklearn.multioutput import _fit_estimator
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import (
    _check_method_params,
    check_is_fitted,
    has_fit_parameter,
    validate_data,
)

from darts.logging import raise_log
from darts.utils.data.tabularization.data import _StepwiseFeatureMatrix
from darts.utils.utils import ModelType


def _fit_horizon_estimators(
    X: _StepwiseFeatureMatrix,
    horizon: int,
    param_estimators: list[Any],
    y_horizon: np.ndarray,
    sample_weight_horizon: np.ndarray | None,
    fit_kwargs_per_component: list[dict[str, Any]],
) -> list[Any]:
    """Materialize ``X.horizon(horizon)`` once and fit all component/param estimators for it."""
    X_h = X.horizon(horizon)
    estimators = []
    for c_idx in range(y_horizon.shape[1]):
        sw = (
            sample_weight_horizon[:, c_idx]
            if sample_weight_horizon is not None
            else None
        )
        fit_kw = fit_kwargs_per_component[c_idx]
        for est in param_estimators:
            estimators.append(
                _fit_estimator(
                    est,
                    X_h,
                    y_horizon[:, c_idx],
                    sample_weight=sw,
                    **fit_kw,
                )
            )
    return estimators


def _predict_horizon_estimators(
    X: _StepwiseFeatureMatrix,
    horizon: int,
    estimators: list[Any],
    method: str,
    kwargs: dict[str, Any],
) -> list[Any]:
    """Materialize ``X.horizon(horizon)`` once and run ``method`` for all estimators of that horizon."""
    X_h = X.horizon(horizon)
    return [getattr(e, method)(X_h, **kwargs) for e in estimators]


class MultiOutputMixin:
    """
    Mixin for :class:`sklearn.utils.multioutput._MultiOutputEstimator` with:

    - a modified ``fit()`` method that also slices validation data correctly. The validation data has to be passed as
      parameter ``eval_set`` in ``**fit_params``.
    - a modified ``predict()`` method which also accepts ``**kwargs`` that are passed along.
    """

    estimator: Any
    n_jobs: int | None

    def __init__(
        self,
        estimator,
        eval_set_name: str | tuple[str, str] | None = None,
        eval_weight_name: str | None = None,
        output_chunk_length: int | None = None,
        **kwargs,
    ):
        """Multi output / target mixin.

        This strategy consists of fitting one estimator per horizon, target component and optional parameter-specific
        model (e.g. quantiles). It is a simple strategy for extending regressors that do not natively support
        multi-target regression.

        Parameters
        ----------
        estimator
            An estimator object or list of estimator objects, each implementing :term:`fit` and :term:`predict`.
            If an estimator object, :term:`predict` outputs an array of shape `(n_rows, n_targets)`.
            If a list (e.g. for parameter-specific estimators such as multi-quantile regression), all estimators act on
            the same `X`, `y` and are expected to produce identical `y` / output shape based on the same input `X`.
            :term:`predict` then outputs an array of shape `(n_rows, n_targets, n_params)`, where `n_params` is the
            length of the `estimator` list.
        eval_set_name
            Optionally (if available), the name of the evaluation set parameter passed to :term:`fit`. If a tuple,
            gives the X and y evaluation set parameter names.
        eval_weight_name
            Optionally (if available), the name of the sample weights parameter passed to :term:`fit`.
        output_chunk_length
            The forecasting model's output chunk length.
        **kwargs
            Optional keyword arguments used to instantiate the SKLearn multioutput estimator.
        """
        if isinstance(estimator, list):
            # parameter-specific models (e.g. quantile regression), each producing one output per target in `y`;
            # results in `y.shape[1] * len(estimator)` fitted estimators
            param_estimators = estimator
            self._is_parameter_specific = True
        else:
            # one model producing one output per target in `y`;
            # results in `y.shape[1]` fitted estimators
            param_estimators = [estimator]
            self._is_parameter_specific = False
        super().__init__(estimator=param_estimators[0], **kwargs)
        # according to sklearn, set only attributes in `__init__` that are known before fitting;
        # all other params at fitting time must have the suffix `"_"`
        self.eval_set_name = eval_set_name
        self.eval_weight_name = eval_weight_name
        # dedicated X and y eval parameters
        self.eval_samples_name, self.eval_labels_name = None, None
        if isinstance(self.eval_set_name, tuple):
            self.eval_samples_name, self.eval_labels_name = self.eval_set_name
        self.output_chunk_length = output_chunk_length
        self.param_estimators = param_estimators

    def fit(self, X, y, sample_weight=None, **fit_params):
        """Fit the model to data, separately for each output variable.

        Parameters
        ----------
        X
            Array-like, sparse matrix of shape (n_samples, n_features).
            The input data.
        y
            Array-like, sparse matrix of shape (n_samples, n_outputs).
            Multi-output targets. An indicator matrix turns on multilabel estimation.
        sample_weight
            Array-like of shape (n_samples, n_outputs), default=None
            Sample weights. If `None`, then samples are equally weighted.
            Only supported if the underlying regressor supports sample
            weights.
        **fit_params : dict of string -> object
            Parameters passed to the ``estimator.fit`` method of each step.
        """
        if not hasattr(self.estimator, "fit"):
            raise_log(
                ValueError("The base estimator should implement a fit method"),
            )
        y = validate_data(self.estimator, X="no_validation", y=y, multi_output=True)

        if is_classifier(self):
            check_classification_targets(y)

        if y.ndim == 1:
            if len(self.param_estimators) > 1:
                # multiple quantiles / parameter predictions for a single target
                y = y.reshape(-1, 1)
            else:
                raise_log(
                    ValueError(
                        "`y` must have at least two dimensions for multi-output but has only one."
                    ),
                )

        n_targets = y.shape[1]
        n_params = len(self.param_estimators)
        n_outputs = n_targets * n_params
        if sample_weight is not None and (
            sample_weight.ndim == 1 or sample_weight.shape[1] != n_targets
        ):
            raise_log(
                ValueError("`sample_weight` must have the same dimensions as `y`."),
            )

        if sample_weight is not None and not self.supports_sample_weight:
            raise_log(
                ValueError("Underlying estimator does not support sample weights."),
            )

        if (
            fit_params.get("verbose") is not None
            and "verbose" not in inspect.signature(self.estimator.fit).parameters
        ):
            fit_params.pop("verbose")

        is_stepwise = isinstance(X, _StepwiseFeatureMatrix)
        fit_params_validated = _check_method_params(
            X.base if is_stepwise else X, fit_params
        )
        eval_set, eval_samples, eval_labels = None, None, None
        if self.eval_set_name is not None and self.eval_labels_name is not None:
            eval_samples = fit_params_validated.pop(self.eval_samples_name, None)
            eval_labels = fit_params_validated.pop(self.eval_labels_name, None)
        else:
            eval_set = fit_params_validated.pop(self.eval_set_name, None)
        eval_weight = fit_params_validated.pop(self.eval_weight_name, None)

        def _estimator_idx(i: int) -> int:
            return i % n_params

        def _target_idx(i: int) -> int:
            return i // n_params

        def _fit_kwargs_for_target(t_idx: int) -> dict[str, Any]:
            kw: dict[str, Any] = {}
            if eval_set is not None:
                kw[self.eval_set_name] = [eval_set[t_idx]]
            if eval_samples is not None and eval_labels is not None:
                kw[self.eval_samples_name] = eval_samples[t_idx]
                kw[self.eval_labels_name] = eval_labels[t_idx]
            if eval_weight is not None:
                kw[self.eval_weight_name] = [eval_weight[t_idx]]
            kw.update(fit_params_validated)
            return kw

        if not is_stepwise:
            self.estimators_ = Parallel(n_jobs=self.n_jobs)(
                delayed(_fit_estimator)(
                    self.param_estimators[_estimator_idx(i)],
                    X,
                    y[:, _target_idx(i)],
                    sample_weight=sample_weight[:, _target_idx(i)]
                    if sample_weight is not None
                    else None,
                    **_fit_kwargs_for_target(_target_idx(i)),
                )
                for i in range(n_outputs)
            )
        else:
            n_horizons = X.n_horizons
            if n_targets % n_horizons != 0:
                raise_log(
                    ValueError(
                        f"Number of targets ({n_targets}) must be divisible by the number of "
                        f"step-wise horizons ({n_horizons})."
                    )
                )
            n_components = n_targets // n_horizons
            self._n_components = n_components

            horizon_tasks = [
                (
                    h,
                    y[:, h * n_components : (h + 1) * n_components],
                    sample_weight[:, h * n_components : (h + 1) * n_components]
                    if sample_weight is not None
                    else None,
                    [
                        _fit_kwargs_for_target(t_idx)
                        for t_idx in range(h * n_components, (h + 1) * n_components)
                    ],
                )
                for h in range(n_horizons)
            ]
            if effective_n_jobs(self.n_jobs) == 1:
                per_horizon = [
                    _fit_horizon_estimators(
                        X, h, self.param_estimators, y_h, sw_h, fit_kws_h
                    )
                    for h, y_h, sw_h, fit_kws_h in horizon_tasks
                ]
            else:
                # Parallelize per horizon so at most `min(n_jobs, n_horizons)` materialized
                # horizon matrices are alive in memory simultaneously.
                per_horizon = Parallel(n_jobs=self.n_jobs)(
                    delayed(_fit_horizon_estimators)(
                        X, h, self.param_estimators, y_h, sw_h, fit_kws_h
                    )
                    for h, y_h, sw_h, fit_kws_h in horizon_tasks
                )
            self.estimators_ = [est for group in per_horizon for est in group]

        if hasattr(self.estimators_[0], "n_features_in_"):
            self.n_features_in_ = self.estimators_[0].n_features_in_
        if hasattr(self.estimators_[0], "feature_names_in_"):
            self.feature_names_in_ = self.estimators_[0].feature_names_in_

        return self

    def _predict_estimators(self, X, *, method: str, **kwargs) -> list[Any]:
        if not isinstance(X, _StepwiseFeatureMatrix):
            return Parallel(n_jobs=self.n_jobs)(
                delayed(getattr(e, method))(X, **kwargs) for e in self.estimators_
            )

        n_params = len(self.param_estimators)
        n_outputs = len(self.estimators_)
        n_targets = n_outputs // n_params
        n_horizons = X.n_horizons
        n_components = getattr(self, "_n_components", n_targets // n_horizons)
        group_size = n_components * n_params

        if effective_n_jobs(self.n_jobs) == 1:
            per_horizon = [
                _predict_horizon_estimators(
                    X,
                    h,
                    self.estimators_[h * group_size : (h + 1) * group_size],
                    method,
                    kwargs,
                )
                for h in range(n_horizons)
            ]
        else:
            per_horizon = Parallel(n_jobs=self.n_jobs)(
                delayed(_predict_horizon_estimators)(
                    X,
                    h,
                    self.estimators_[h * group_size : (h + 1) * group_size],
                    method,
                    kwargs,
                )
                for h in range(n_horizons)
            )
        return [res for group in per_horizon for res in group]

    def predict(self, X, **kwargs):
        """Predict multi-output variable using model for each target variable.

        Parameters
        ----------
        X
            Array-like, sparse matrix of shape (n_samples, n_features).
            The input data.
        **kwargs
            Parameters passed to the ``estimator.predict`` method of each step.

        Returns
        -------
        y
            Array-like, sparse matrix of shape (n_samples, n_outputs) or
            (n_samples, n_outputs, n_params) if `estimator` was a list (of
            length `n_params`) of estimators at model creation.
            Multi-output targets predicted across multiple predictors.
        """
        check_is_fitted(self)
        if not hasattr(self.estimators_[0], "predict"):
            raise ValueError("The base estimator should implement a predict method")

        y = self._predict_estimators(X, method="predict", **kwargs)

        if not self.is_parameter_specific:
            # return shape (n series * n samples, output_chunk_length * n_targets)
            return np.asarray(y).T

        # return shape (n series * n samples, output_chunk_length * n_targets, n_parameters)
        n_params = len(self.param_estimators)
        n_targets = len(self.estimators_) // n_params
        return np.asarray(y).T.reshape(-1, n_targets, n_params)

    @property
    def supports_sample_weight(self) -> bool:
        """Whether model supports sample weight for training."""
        return has_fit_parameter(self.estimator, "sample_weight")

    @property
    def is_parameter_specific(self):
        """Whether model has parameter-specific estimators."""
        return self._is_parameter_specific


class MultiOutputRegressor(MultiOutputMixin, sk_MultiOutputRegressor):
    """
    :class:`sklearn.utils.multioutput.MultiOutputRegressor` with a modified ``fit()`` method that also slices
    validation data correctly. The validation data has to be passed as parameter ``eval_set`` in ``**fit_params``.
    """


class MultiOutputClassifier(MultiOutputMixin, sk_MultiOutputClassifier):
    """
    :class:`sklearn.utils.multioutput.MultiOutputClassifier` with a modified ``fit()`` method that also slices
    validation data correctly. The validation data has to be passed as parameter ``eval_set`` in ``**fit_params``.
    """

    def fit(self, X, y, sample_weight=None, **fit_params):
        super().fit(X=X, y=y, sample_weight=sample_weight, **fit_params)
        self.classes_ = [estimator.classes_ for estimator in self.estimators_]
        return self

    @available_if(lambda self: self._check_predict_proba())
    def predict_proba(self, X, **kwargs):
        check_is_fitted(self)
        if not isinstance(X, _StepwiseFeatureMatrix):
            return super().predict_proba(X, **kwargs)
        return self._predict_estimators(X, method="predict_proba", **kwargs)


def get_multioutput_estimator_cls(model_type: ModelType) -> type[MultiOutputMixin]:
    if model_type == ModelType.FORECASTING_REGRESSOR:
        return MultiOutputRegressor
    elif model_type == ModelType.FORECASTING_CLASSIFIER:
        return MultiOutputClassifier
    else:
        raise_log(
            ValueError(
                "Model type must be one of `[ModelType.FORECASTING_REGRESSOR, ModelType.FORECASTING_CLASSIFIER]`. "
                f"Received: `{model_type}`."
            )
        )
