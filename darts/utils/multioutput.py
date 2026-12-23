"""
Multi-Output Models for SKLearnModel
------------------------------------
"""

import inspect
from collections.abc import Callable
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
from darts.utils.data.tabularization.data import LaggedFeatures
from darts.utils.utils import ModelType


def _as_lagged_features(X) -> LaggedFeatures:
    """Wraps plain feature arrays (without step-wise columns) as ``LaggedFeatures``."""
    return X if isinstance(X, LaggedFeatures) else LaggedFeatures(X)


def _horizon_groups(n_outputs: int, n_horizons: int) -> list[tuple[int, range]]:
    """Groups the outputs (estimators) by the forecast horizon of their features.

    The outputs are ordered by target (horizon first, then target component), then by parameter, as with the
    :class:`~darts.utils.data.tabularization.output_chunk.DirectOutputStrategy`. If the features do not depend on the
    horizon (``n_horizons=1``), each output forms its own group to fit / predict all estimators in parallel.
    Otherwise, the outputs are grouped per horizon so that the features of each horizon are materialized only once.
    """
    if n_horizons == 1:
        return [(0, range(i, i + 1)) for i in range(n_outputs)]
    if n_outputs % n_horizons != 0:
        raise_log(
            ValueError(
                f"The number of outputs ({n_outputs}) must be divisible by the number of "
                f"feature horizons ({n_horizons})."
            )
        )
    group_size = n_outputs // n_horizons
    return [(h, range(h * group_size, (h + 1) * group_size)) for h in range(n_horizons)]


def _fit_group(
    X: LaggedFeatures,
    horizon: int,
    tasks: list[tuple[Any, np.ndarray, np.ndarray | None, dict[str, Any]]],
) -> list[Any]:
    """Fits the estimators of one horizon group on the features of `horizon`."""
    X_h = X.horizon(horizon)
    return [
        _fit_estimator(estimator, X_h, y, sample_weight=sample_weight, **fit_params)
        for estimator, y, sample_weight, fit_params in tasks
    ]


def _predict_group(
    X: LaggedFeatures,
    horizon: int,
    estimators: list[Any],
    method: str,
    kwargs: dict[str, Any],
) -> list[Any]:
    """Runs `method` of the estimators of one horizon group on the features of `horizon`."""
    X_h = X.horizon(horizon)
    return [getattr(estimator, method)(X_h, **kwargs) for estimator in estimators]


def _run_groups(
    fn: Callable[..., list[Any]], groups: list[tuple], n_jobs: int | None
) -> list[Any]:
    """Runs `fn` on each group (sequentially if there is only one job, to avoid the overhead of `Parallel`), and
    returns the flattened results."""
    if effective_n_jobs(n_jobs) == 1:
        results = [fn(*group) for group in groups]
    else:
        results = Parallel(n_jobs=n_jobs)(delayed(fn)(*group) for group in groups)
    return [result for group_results in results for result in group_results]


class MultiOutputMixin:
    """
    Mixin for :class:`sklearn.utils.multioutput._MultiOutputEstimator` with:

    - a modified ``fit()`` method that also slices validation data correctly. The validation data has to be passed as
      parameter ``eval_set`` in ``**fit_params``.
    - a modified ``predict()`` method which also accepts ``**kwargs`` that are passed along.
    - support for :class:`~darts.utils.data.tabularization.data.LaggedFeatures` as features ``X``, where each
      estimator uses the features of the forecast horizon it predicts (with step-wise future covariates lags).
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
            Array-like, sparse matrix of shape (n_samples, n_features), or ``LaggedFeatures``.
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

        X = _as_lagged_features(X)
        fit_params_validated = _check_method_params(X.base, fit_params)
        eval_set, eval_samples, eval_labels = None, None, None
        if self.eval_set_name is not None and self.eval_labels_name is not None:
            eval_samples = fit_params_validated.pop(self.eval_samples_name, None)
            eval_labels = fit_params_validated.pop(self.eval_labels_name, None)
        else:
            eval_set = fit_params_validated.pop(self.eval_set_name, None)
        eval_weight = fit_params_validated.pop(self.eval_weight_name, None)

        def _fit_task(i: int) -> tuple[Any, np.ndarray, np.ndarray | None, dict]:
            """The estimator, labels, sample weights and fit parameters of output `i`."""
            target_idx = i // n_params
            fit_params_i = {}
            if eval_set is not None:
                fit_params_i[self.eval_set_name] = [eval_set[target_idx]]
            if eval_samples is not None and eval_labels is not None:
                fit_params_i[self.eval_samples_name] = eval_samples[target_idx]
                fit_params_i[self.eval_labels_name] = eval_labels[target_idx]
            if eval_weight is not None:
                fit_params_i[self.eval_weight_name] = [eval_weight[target_idx]]
            return (
                self.param_estimators[i % n_params],
                y[:, target_idx],
                sample_weight[:, target_idx] if sample_weight is not None else None,
                {**fit_params_i, **fit_params_validated},
            )

        self.estimators_ = _run_groups(
            _fit_group,
            [
                (X, horizon, [_fit_task(i) for i in outputs])
                for horizon, outputs in _horizon_groups(n_outputs, X.n_horizons)
            ],
            self.n_jobs,
        )

        if hasattr(self.estimators_[0], "n_features_in_"):
            self.n_features_in_ = self.estimators_[0].n_features_in_
        if hasattr(self.estimators_[0], "feature_names_in_"):
            self.feature_names_in_ = self.estimators_[0].feature_names_in_

        return self

    def _predict_estimators(self, X, method: str, **kwargs) -> list[Any]:
        """Runs `method` of all estimators, each on the features of their horizon."""
        X = _as_lagged_features(X)
        return _run_groups(
            _predict_group,
            [
                (X, horizon, [self.estimators_[i] for i in outputs], method, kwargs)
                for horizon, outputs in _horizon_groups(
                    len(self.estimators_), X.n_horizons
                )
            ],
            self.n_jobs,
        )

    def predict(self, X, **kwargs):
        """Predict multi-output variable using model for each target variable.

        Parameters
        ----------
        X
            Array-like, sparse matrix of shape (n_samples, n_features), or ``LaggedFeatures``.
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

        y = self._predict_estimators(X, "predict", **kwargs)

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
        """Predict the class probabilities using the model for each target variable."""
        check_is_fitted(self)
        return self._predict_estimators(X, "predict_proba", **kwargs)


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
