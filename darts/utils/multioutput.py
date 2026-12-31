"""
Multi-Output Models for SKLearnModel
------------------------------------
"""

import inspect
from collections.abc import Callable
from functools import partial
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
    :class:`~darts.utils.data.tabularization.output_chunk.DirectOutputStrategy`. Without horizon-dependent features
    (``n_horizons=1``), all outputs form a single group.
    """
    if n_outputs % n_horizons != 0:
        raise_log(
            ValueError(
                f"The number of outputs ({n_outputs}) must be divisible by the number of "
                f"feature horizons ({n_horizons})."
            )
        )
    group_size = n_outputs // n_horizons
    return [(h, range(h * group_size, (h + 1) * group_size)) for h in range(n_horizons)]


def _split_contiguous(items: list[Any], n_chunks: int) -> list[list[Any]]:
    """Splits the items into `n_chunks` contiguous chunks whose sizes differ by at most one."""
    size, n_larger = divmod(len(items), n_chunks)
    chunks, start = [], 0
    for i in range(n_chunks):
        end = start + size + (i < n_larger)
        chunks.append(items[start:end])
        start = end
    return chunks


def _run_chunk(
    fn: Callable[[Any, Any], Any], X: LaggedFeatures, chunk: list[tuple[int, Any]]
) -> list[Any]:
    """Runs `fn(X.horizon(h), item)` for each `(h, item)` of the chunk, materializing the features of each
    (consecutive) horizon only once."""
    results, X_h, h_prev = [], None, None
    for h, item in chunk:
        if h != h_prev:
            X_h, h_prev = X.horizon(h), h
        results.append(fn(X_h, item))
    return results


def _run_per_horizon(
    fn: Callable[[Any, Any], Any],
    X: LaggedFeatures,
    items: list[Any],
    n_jobs: int | None,
) -> list[Any]:
    """Runs `fn(X.horizon(h), items[i])` for each output `i` and the horizon `h` of its features, and returns the
    results in the order of the outputs.

    The outputs run in stages, one after another. The outputs of a stage are independent, and are split into
    contiguous chunks (ordered by horizon) that run in parallel, where each chunk materializes the features of a
    horizon only once. Without horizon-dependent features, the features are not copied, and each output forms its
    own chunk. Otherwise, there is one chunk per job, so that at most `n_horizons + n_jobs - 1` horizons are
    materialized.
    """
    # all estimators of the direct multi-output strategy are independent: a single stage. (Estimators that depend
    # on the outputs of earlier horizons would run one stage per horizon.)
    stages = [_horizon_groups(len(items), X.n_horizons)]

    n_jobs_effective = effective_n_jobs(n_jobs)
    results = []
    for stage in stages:
        stage_items = [(h, items[i]) for h, outputs in stage for i in outputs]
        n_chunks = (
            len(stage_items)
            if X.n_horizons == 1
            else min(len(stage_items), n_jobs_effective)
        )
        chunks = _split_contiguous(stage_items, n_chunks)
        if n_jobs_effective == 1:
            # avoid the overhead of `Parallel`
            chunk_results = [_run_chunk(fn, X, chunk) for chunk in chunks]
        else:
            chunk_results = Parallel(n_jobs=n_jobs)(
                delayed(_run_chunk)(fn, X, chunk) for chunk in chunks
            )
        results.extend(result for chunk in chunk_results for result in chunk)
    return results


def _fit_one(
    X: np.ndarray,
    task: tuple[Any, np.ndarray, np.ndarray | None, dict[str, Any]],
) -> Any:
    """Fits the estimator of one output on the features `X`."""
    estimator, y, sample_weight, fit_params = task
    return _fit_estimator(estimator, X, y, sample_weight=sample_weight, **fit_params)


def _predict_one(
    X: np.ndarray, estimator: Any, method: str, kwargs: dict[str, Any]
) -> Any:
    """Runs `method` of the estimator of one output on the features `X`."""
    return getattr(estimator, method)(X, **kwargs)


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

        self.estimators_ = _run_per_horizon(
            _fit_one, X, [_fit_task(i) for i in range(n_outputs)], self.n_jobs
        )

        if hasattr(self.estimators_[0], "n_features_in_"):
            self.n_features_in_ = self.estimators_[0].n_features_in_
        if hasattr(self.estimators_[0], "feature_names_in_"):
            self.feature_names_in_ = self.estimators_[0].feature_names_in_

        return self

    def _predict_estimators(self, X, method: str, **kwargs) -> list[Any]:
        """Runs `method` of all estimators, each on the features of their horizon."""
        X = _as_lagged_features(X)
        return _run_per_horizon(
            partial(_predict_one, method=method, kwargs=kwargs),
            X,
            self.estimators_,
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
