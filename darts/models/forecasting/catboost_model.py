"""
CatBoost Models
---------------

This module offers wrappers around CatBoost's Gradient Boosted Trees algorithms.

* :class:`~darts.models.forecasting.catboost_model.CatBoostModel` - Wrapper around CatBoost's `CatBoostRegressor`
* :class:`~darts.models.forecasting.catboost_model.CatBoostClassifierModel` - Wrapper around CatBoost's
  `CatBoostClassifier`

The wrappers come with all capabilities of Darts' `SKLearn*Model`.

For detailed examples and tutorials, see:

* `SKLearn-Like Regression Model Examples
  <https://unit8co.github.io/darts/examples/20-SKLearnModel-examples.html>`__
* `SKLearn-Like Classification Model Examples
  <https://unit8co.github.io/darts/examples/24-SKLearnClassifierModel-examples.html>`__

To enable CatBoost support in Darts, follow the detailed install instructions for CatBoost in the INSTALL:
https://github.com/unit8co/darts/blob/master/INSTALL.md
"""

from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

from darts import TimeSeries
from darts.logging import raise_log
from darts.models.forecasting.sklearn_model import (
    SKLearnModelWithCategoricalFeatures,
    _ClassifierMixin,
)
from darts.typing import TimeSeriesLike
from darts.utils.data.tabularization.data import LaggedFeatures
from darts.utils.data.tabularization.utils import (
    FUTURE_LAGS_STEPWISE_TYPE,
    FUTURE_LAGS_TYPE,
    LAGS_TYPE,
)
from darts.utils.likelihood_models.base import LikelihoodType
from darts.utils.likelihood_models.sklearn import (
    MultiQuantileRegression,
    QuantileRegression,
    _get_likelihood,
)


def _to_catboost_df(arr: np.ndarray, cat_dtypes: dict[int, type]) -> pd.DataFrame:
    return pd.DataFrame(arr).astype(cat_dtypes)


class _EvalSetPoolMixin:
    """Builds the validation `Pool` objects inside `fit()`.

    `Pool` objects cannot be pickled, but the validation sets are passed to the estimators of the multi-output
    wrapper, which may run in parallel worker processes. The validation sets are therefore passed as picklable
    dictionaries of `Pool` keyword arguments and only converted to `Pool` objects where the model is fitted.
    """

    # `verbose` and `sample_weight` are explicit: the multi-output wrapper only forwards `verbose` if the signature of
    # `fit()` declares it, and only detects sample weight support if `fit()` declares `sample_weight`
    def fit(
        self,
        X,
        y=None,
        *args,
        sample_weight=None,
        eval_set=None,
        verbose=None,
        **kwargs,
    ):
        if isinstance(eval_set, list):
            eval_set = [
                spec if isinstance(spec, Pool) else Pool(**spec) for spec in eval_set
            ]
        return super().fit(
            X,
            y,
            *args,
            sample_weight=sample_weight,
            eval_set=eval_set,
            verbose=verbose,
            **kwargs,
        )


class _CatBoostRegressorWrapper(_EvalSetPoolMixin, CatBoostRegressor):
    pass


class CatBoostModel(SKLearnModelWithCategoricalFeatures):
    def __init__(
        self,
        lags: LAGS_TYPE | None = None,
        lags_past_covariates: LAGS_TYPE | None = None,
        lags_future_covariates: FUTURE_LAGS_TYPE | None = None,
        lags_future_covariates_stepwise: FUTURE_LAGS_STEPWISE_TYPE = False,
        output_chunk_length: int = 1,
        output_chunk_shift: int = 0,
        add_encoders: dict | None = None,
        likelihood: str | None = None,
        quantiles: list | None = None,
        random_state: int | None = None,
        multi_models: bool | None = True,
        use_static_covariates: bool = True,
        categorical_past_covariates: str | list[str] | None = None,
        categorical_future_covariates: str | list[str] | None = None,
        categorical_static_covariates: str | list[str] | None = None,
        **kwargs,
    ):
        """CatBoost Model

        Parameters
        ----------
        lags
            Lagged target `series` values used to predict the next time step/s.
            If an integer, must be > 0. Uses the last `n=lags` past lags; e.g. `(-1, -2, ..., -lags)`, where `0`
            corresponds the first predicted time step of each sample. If `output_chunk_shift > 0`, then
            lag `-1` translates to `-1 - output_chunk_shift` steps before the first prediction step.
            If a list of integers, each value must be < 0. Uses only the specified values as lags.
            If a dictionary, the keys correspond to the `series` component names (of the first series when
            using multiple series) and the values correspond to the component lags (integer or list of integers). The
            key 'default_lags' can be used to provide default lags for un-specified components. Raises and error if some
            components are missing and the 'default_lags' key is not provided.
        lags_past_covariates
            Lagged `past_covariates` values used to predict the next time step/s.
            If an integer, must be > 0. Uses the last `n=lags_past_covariates` past lags; e.g. `(-1, -2, ..., -lags)`,
            where `0` corresponds to the first predicted time step of each sample. If `output_chunk_shift > 0`, then
            lag `-1` translates to `-1 - output_chunk_shift` steps before the first prediction step.
            If a list of integers, each value must be < 0. Uses only the specified values as lags.
            If a dictionary, the keys correspond to the `past_covariates` component names (of the first series when
            using multiple series) and the values correspond to the component lags (integer or list of integers). The
            key 'default_lags' can be used to provide default lags for un-specified components. Raises and error if some
            components are missing and the 'default_lags' key is not provided.
        lags_future_covariates
            Lagged `future_covariates` values used to predict the next time step/s. The lags are always relative to the
            first step in the output chunk, even when `output_chunk_shift > 0`.
            If a tuple of `(past, future)`, both values must be > 0. Uses the last `n=past` past lags and `n=future`
            future lags; e.g. `(-past, -(past - 1), ..., -1, 0, 1, .... future - 1)`, where `0` corresponds the first
            predicted time step of each sample. If `output_chunk_shift > 0`, the position of negative lags differ from
            those of `lags` and `lags_past_covariates`. In this case a future lag `-5` would point at the same
            step as a target lag of `-5 + output_chunk_shift`.
            If a list of integers, uses only the specified values as lags.
            If a dictionary, the keys correspond to the `future_covariates` component names (of the first series when
            using multiple series) and the values correspond to the component lags (tuple or list of integers). The key
            'default_lags' can be used to provide default lags for un-specified components. Raises and error if some
            components are missing and the 'default_lags' key is not provided.
        lags_future_covariates_stepwise
            Whether the `lags_future_covariates` of a component are relative to the output chunk step predicted by
            each estimator ("step-wise" lags) instead of the first step of the output chunk. E.g. with step-wise
            lags ``[0]``, the estimator predicting step ``h`` reads the future covariates at step ``h``. Only
            effective with ``output_chunk_length > 1``. If a boolean, applies to all components. If a dictionary,
            the keys correspond to the `future_covariates` component names and the values are booleans; omitted
            components default to ``False``, unless the key ``'default_lags'`` is given. Requires
            `lags_future_covariates`. With ``multi_models=False``, the single estimator predicts the last step of
            the output chunk, so step-wise lags are shifted by ``output_chunk_length - 1``. The feature names (and
            derived attributes such as feature importances) show the lags read by the estimator of the first
            predicted step: with ``multi_models=True``, lag ``k`` corresponds to ``k + h`` for the estimator of
            step ``h``. The `future_covariates` must extend up to ``output_chunk_length - 1`` steps further into
            the future than with ``False``. Default: ``False``.
        output_chunk_length
            Number of time steps predicted at once (per chunk) by the internal model. It is not the same as forecast
            horizon `n` used in `predict()`, which is the desired number of prediction points generated using a
            one-shot- or autoregressive forecast. Setting `n <= output_chunk_length` prevents auto-regression. This is
            useful when the covariates don't extend far enough into the future, or to prohibit the model from using
            future values of past and / or future covariates for prediction (depending on the model's covariate
            support).
        output_chunk_shift
            Optionally, the number of steps to shift the start of the output chunk into the future (relative to the
            input chunk end). This will create a gap between the input (history of target and past covariates) and
            output. If the model supports `future_covariates`, the `lags_future_covariates` are relative to the first
            step in the shifted output chunk. Predictions will start `output_chunk_shift` steps after the end of the
            target `series`. If `output_chunk_shift` is set, the model cannot generate autoregressive predictions
            (`n > output_chunk_length`).
        add_encoders
            A large number of past and future covariates can be automatically generated with `add_encoders`.
            This can be done by adding multiple pre-defined index encoders and/or custom user-made functions that
            will be used as index encoders. Additionally, a transformer such as Darts' :class:`Scaler` can be added to
            transform the generated covariates. This happens all under one hood and only needs to be specified at
            model creation.
            Read :meth:`SequentialEncoder <darts.dataprocessing.encoders.SequentialEncoder>` to find out more about
            ``add_encoders``. Default: ``None``. An example showing some of ``add_encoders`` features:

            .. highlight:: python
            .. code-block:: python

                def encode_year(idx):
                    return (idx.year - 1950) / 50

                add_encoders={
                    'cyclic': {'future': ['month']},
                    'datetime_attribute': {'future': ['hour', 'day_of_week']},
                    'position': {'past': ['relative'], 'future': ['relative']},
                    'custom': {'past': [encode_year]},
                    'transformer': Scaler(),
                    'tz': 'Europe/Berlin'
                }
            ..

            .. note::
                To enable past and / or future encodings for any `SKLearnModel`, you must also define the
                corresponding covariates lags with `lags_past_covariates` and / or `lags_future_covariates`.
        likelihood
            One of ``"multiquantile"``, ``"quantile"``, ``"poisson"``, or ``"gaussian"``. If set, the model
            becomes probabilistic and supports sampling at prediction time. ``"multiquantile"`` uses CatBoost's
            ``"MultiQuantile"`` loss, and ``"gaussian"`` uses ``"RMSEWithUncertainty"`` to predict mean and
            variance (aleatoric uncertainty). This overrides any ``objective`` parameter. Default is ``None``.
        quantiles
            Fit the model to these quantiles if the ``likelihood`` is set to ``"quantile"`` or ``"multiquantile"``.
            Default is ``None`` and will use :class:`~darts.utils.likelihood_models.sklearn.QuantileRegression`'s
            default quantiles.
        random_state
            Controls the randomness for reproducible forecasting.
        multi_models
            If ``True``, a separate model will be trained for each future lag to predict. If ``False``, a single model
            is trained to predict all the steps in ``output_chunk_length`` (features lags are shifted back by
            ``output_chunk_length - n`` for each step `n`). Default: ``True``.
        use_static_covariates
            Whether the model should use static covariate information in case the input `series` passed to ``fit()``
            contain static covariates. If ``True``, and static covariates are available at fitting time, will enforce
            that all target `series` have the same static covariate dimensionality in ``fit()`` and ``predict()``.
        categorical_past_covariates
            Optionally, component name or list of component names specifying the past covariates that should be treated
            as categorical by the underlying `CatBoostRegressor`. The components that are specified as categorical
            must be integer-encoded. For more information on how CatBoost handles categorical features,
            visit: `Categorical feature support documentation
            <https://catboost.ai/docs/en/features/categorical-features>`__.
        categorical_future_covariates
            Optionally, component name or list of component names specifying the future covariates that should be
            treated as categorical by the underlying `CatBoostRegressor`. The components that
            are specified as categorical must be integer-encoded.
        categorical_static_covariates
            Optionally, string or list of strings specifying the static covariates that should be treated as categorical
            by the underlying `CatBoostRegressor`. The components that
            are specified as categorical must be integer-encoded.
        **kwargs
            Additional keyword arguments passed to `catboost.CatBoostRegressor`.
            Native multi-output support can be achieved by using an appropriate `loss_function` ('MultiRMSE',
            'MultiRMSEWithMissingValues'). Otherwise, Darts uses its `MultiOutputRegressor` wrapper to add multi-output
            support.

        Examples
        --------
        >>> from darts.datasets import WeatherDataset
        >>> from darts.models import CatBoostModel
        >>> series = WeatherDataset().load()
        >>> # predicting atmospheric pressure
        >>> target = series['p (mbar)'][:100]
        >>> # optionally, use past observed rainfall (pretending to be unknown beyond index 100)
        >>> past_cov = series['rain (mm)'][:100]
        >>> # optionally, use future temperatures (pretending this component is a forecast)
        >>> future_cov = series['T (degC)'][:106]
        >>> # predict 6 pressure values using the 12 past values of pressure and rainfall, as well as the 6 temperature
        >>> # values corresponding to the forecasted period
        >>> model = CatBoostModel(
        >>>     lags=12,
        >>>     lags_past_covariates=12,
        >>>     lags_future_covariates=[0,1,2,3,4,5],
        >>>     output_chunk_length=6
        >>> )
        >>> model.fit(target, past_covariates=past_cov, future_covariates=future_cov)
        >>> pred = model.predict(6)
        >>> print(pred.values())
        [[1006.4153701 ]
         [1006.41907237]
         [1006.30872957]
         [1006.28614154]
         [1006.22355514]
         [1006.21607546]]
        """
        kwargs["random_state"] = random_state  # seed for tree learner
        self.kwargs = kwargs

        self._set_likelihood(
            likelihood=likelihood,
            output_chunk_length=output_chunk_length,
            multi_models=multi_models,
            quantiles=quantiles,
        )

        # suppress writing catboost info files when user does not specifically ask to
        if "allow_writing_files" not in kwargs:
            kwargs["allow_writing_files"] = False

        super().__init__(
            lags=lags,
            lags_past_covariates=lags_past_covariates,
            lags_future_covariates=lags_future_covariates,
            lags_future_covariates_stepwise=lags_future_covariates_stepwise,
            output_chunk_length=output_chunk_length,
            output_chunk_shift=output_chunk_shift,
            add_encoders=add_encoders,
            multi_models=multi_models,
            model=self._create_model(**kwargs),
            use_static_covariates=use_static_covariates,
            categorical_past_covariates=categorical_past_covariates,
            categorical_future_covariates=categorical_future_covariates,
            categorical_static_covariates=categorical_static_covariates,
            random_state=random_state,
        )

        # if no loss provided, get the default loss from the model
        self.kwargs["loss_function"] = self.model.get_params().get("loss_function")

    @staticmethod
    def _create_model(**kwargs):
        return _CatBoostRegressorWrapper(**kwargs)

    def _estimator_for_quantile(self, quantile: float):
        """Return a fresh ``CatBoostRegressor`` configured for *quantile*."""
        # we mutate `self.kwargs` as `loss_function` is required by `_supports_native_multioutput()`
        self.kwargs["loss_function"] = f"Quantile:alpha={quantile}"
        return self._create_model(**self.kwargs)

    def _set_likelihood(
        self,
        likelihood: str | None,
        output_chunk_length: int,
        multi_models: bool,
        quantiles: list[float] | None = None,
    ):
        if likelihood == "RMSEWithUncertainty":
            # RMSEWithUncertainty returns mean and variance which is equivalent to gaussian
            likelihood = "gaussian"

        self._likelihood = _get_likelihood(
            likelihood=likelihood,
            n_outputs=output_chunk_length if multi_models else 1,
            quantiles=quantiles,
            available_likelihoods=[
                LikelihoodType.Gaussian,
                LikelihoodType.Poisson,
                LikelihoodType.Quantile,
                LikelihoodType.MultiQuantile,
            ],
        )

        if likelihood is None:
            return

        likelihood_map = {
            "quantile": None,
            "poisson": "Poisson",
            "gaussian": "RMSEWithUncertainty",
        }
        # set `loss_function` as per the likelihood instance
        if isinstance(self._likelihood, MultiQuantileRegression):
            # this condition must come before `QuantileRegression` because
            # `MultiQuantileRegression` is a subclass of `QuantileRegression`
            quantiles_str = ", ".join(f"{q:.3f}" for q in self._likelihood.quantiles)
            self.kwargs["loss_function"] = f"MultiQuantile:alpha={quantiles_str}"
        elif isinstance(self._likelihood, QuantileRegression):
            # use default quantile in case only a single quantile and target * ocl is fit
            q_median = self._likelihood.quantiles[self._likelihood._median_idx]
            self.kwargs["loss_function"] = f"Quantile:alpha={q_median}"
        else:
            self.kwargs["loss_function"] = likelihood_map[likelihood]

    def fit(
        self,
        series: TimeSeriesLike,
        past_covariates: TimeSeriesLike | None = None,
        future_covariates: TimeSeriesLike | None = None,
        val_series: TimeSeriesLike | None = None,
        val_past_covariates: TimeSeriesLike | None = None,
        val_future_covariates: TimeSeriesLike | None = None,
        max_samples_per_ts: int | None = None,
        n_jobs_multioutput_wrapper: int | None = None,
        sample_weight: TimeSeriesLike | str | None = None,
        val_sample_weight: TimeSeriesLike | str | None = None,
        stride: int = 1,
        verbose: int | bool | None = None,
        **kwargs,
    ):
        """
        Fits/trains the model using the provided list of features time series and the target time series.

        Parameters
        ----------
        series
            TimeSeries or Sequence[TimeSeries] object containing the target values.
        past_covariates
            Optionally, a series or sequence of series specifying past-observed covariates
        future_covariates
            Optionally, a series or sequence of series specifying future-known covariates
        val_series
            TimeSeries or Sequence[TimeSeries] object containing the target values for evaluation dataset
        val_past_covariates
            Optionally, a series or sequence of series specifying past-observed covariates for evaluation dataset
        val_future_covariates
            Optionally, a series or sequence of series specifying future-known covariates for evaluation dataset
        max_samples_per_ts
            This is an integer upper bound on the number of tuples that can be produced
            per time series. It can be used in order to have an upper bound on the total size of the dataset and
            ensure proper sampling. If `None`, it will read all of the individual time series in advance (at dataset
            creation) to know their sizes, which might be expensive on big datasets.
            If some series turn out to have a length that would allow more than `max_samples_per_ts`, only the
            most recent `max_samples_per_ts` samples will be considered.
        n_jobs_multioutput_wrapper
            Number of jobs of the MultiOutputRegressor wrapper to run in parallel. Only used if the model doesn't
            support multi-output regression natively.
        sample_weight
            Optionally, some sample weights to apply to the target `series` labels. They are applied per observation,
            per label (each step in `output_chunk_length`), and per component.
            If a series or sequence of series, then those weights are used. If the weight series only have a single
            component / column, then the weights are applied globally to all components in `series`. Otherwise, for
            component-specific weights, the number of components must match those of `series`.
            If a string, then the weights are generated using built-in weighting functions. The available options are
            `"linear"` or `"exponential"` decay - the further in the past, the lower the weight. The weights are
            computed globally based on the length of the longest series in `series`. Then for each series, the weights
            are extracted from the end of the global weights. This gives a common time weighting across all series.
        val_sample_weight
            Same as for `sample_weight` but for the evaluation dataset.
        stride
            The number of time steps between consecutive samples, applied starting from the end of the series. The same
            stride will be applied to both the training and evaluation set (if supplied and supported). This should be
            used with caution as it might introduce bias in the forecasts.
        verbose
            An integer or a boolean that can be set to 1 to display catboost's default verbose output
        **kwargs
            Additional kwargs passed to `catboost.CatBoostRegressor.fit()`
        """
        verbose = verbose if verbose is not None else 0
        super().fit(
            series=series,
            past_covariates=past_covariates,
            future_covariates=future_covariates,
            val_series=val_series,
            val_past_covariates=val_past_covariates,
            val_future_covariates=val_future_covariates,
            max_samples_per_ts=max_samples_per_ts,
            n_jobs_multioutput_wrapper=n_jobs_multioutput_wrapper,
            sample_weight=sample_weight,
            val_sample_weight=val_sample_weight,
            stride=stride,
            verbose=verbose,
            **kwargs,
        )
        return self

    def _add_val_set_to_kwargs(
        self,
        kwargs: dict,
        val_series: Sequence[TimeSeries],
        val_past_covariates: Sequence[TimeSeries] | None,
        val_future_covariates: Sequence[TimeSeries] | None,
        val_sample_weight: Sequence[TimeSeries] | str | None,
        max_samples_per_ts: int,
        stride: int,
    ) -> dict:
        # CatBoostRegressor requires sample weights to be passed with a validation set `Pool`
        kwargs = super()._add_val_set_to_kwargs(
            kwargs=kwargs,
            val_series=val_series,
            val_past_covariates=val_past_covariates,
            val_future_covariates=val_future_covariates,
            val_sample_weight=val_sample_weight,
            max_samples_per_ts=max_samples_per_ts,
            stride=stride,
        )
        val_set_name, val_weight_name = self.val_set_params
        val_sets = kwargs[val_set_name]
        # CatBoost requires eval set Pool with sample weights -> remove from kwargs
        val_weights = kwargs.pop(val_weight_name)
        # `Pool` keyword arguments instead of `Pool` objects: the `Pool` is created when fitting the model
        kwargs[val_set_name] = [
            {
                "data": val_set[0],
                "label": val_set[1],
                "weight": val_weights[i] if val_weights is not None else None,
                "cat_features": self._categorical_indices,
            }
            for i, val_set in enumerate(val_sets)
        ]
        return kwargs

    @property
    def _supports_val_series(self) -> bool:
        return True

    @property
    def val_set_params(self) -> tuple[str | None | tuple[str, str], str | None]:
        return "eval_set", "eval_sample_weight"

    @property
    def _supports_native_multioutput(self) -> bool:
        # CatBoostRegressor supports multi-output natively, but only with selected loss functions
        # ("MultiRMSE", "MultiRMSEWithMissingValues", ...)
        return CatBoostRegressor._is_multiregression_objective(
            self.kwargs.get("loss_function")
        )

    @property
    def _categorical_fit_param(self) -> str | None:
        """
        Returns the name of the categorical features parameter from model's `fit` method .
        """
        return "cat_features"

    def _format_samples(
        self, samples: LaggedFeatures, labels: np.ndarray | None = None
    ) -> tuple[LaggedFeatures, Any]:
        """
        CatBoost currently only supports categorical features as int.
        If categorical features are specified, the samples are converted into a pandas DataFrame and categorical
        columns are cast to integer.
        """
        samples, labels = super()._format_samples(samples, labels=labels)
        if len(self._categorical_indices) != 0:
            # transform into pandas df and cast categorical columns to int
            cat_dtypes = {col: int for col in self._categorical_indices}
            samples = samples.formatted(partial(_to_catboost_df, cat_dtypes=cat_dtypes))
        return samples, labels


class _CatBoostClassifierWrapper(_EvalSetPoolMixin, CatBoostClassifier):
    # Binary classification predictions need reshaping from (n,) to (n, 1)
    # to match the multi-class output shape for multivariate targets.
    # sklearn's multi-output wrapper clones the estimator, so the override
    # must be defined on the class.
    def predict(self, *args, **kwargs):
        prediction = super().predict(*args, **kwargs)
        if len(prediction.shape) == 1:
            prediction = prediction.reshape(prediction.shape[0], 1)
        return prediction


class CatBoostClassifierModel(_ClassifierMixin, CatBoostModel):
    def __init__(
        self,
        lags: int | list | None = None,
        lags_past_covariates: int | list[int] | None = None,
        lags_future_covariates: tuple[int, int] | list[int] | None = None,
        lags_future_covariates_stepwise: FUTURE_LAGS_STEPWISE_TYPE = False,
        output_chunk_length: int = 1,
        output_chunk_shift: int = 0,
        add_encoders: dict | None = None,
        likelihood: str | None = LikelihoodType.ClassProbability.value,
        random_state: int | None = None,
        multi_models: bool | None = True,
        use_static_covariates: bool = True,
        categorical_past_covariates: str | list[str] | None = None,
        categorical_future_covariates: str | list[str] | None = None,
        categorical_static_covariates: str | list[str] | None = None,
        **kwargs,
    ):
        """CatBoost Model for classification forecasting

        Parameters
        ----------
        lags
            Lagged target `series` values used to predict the next time step/s.
            If an integer, must be > 0. Uses the last `n=lags` past lags; e.g. `(-1, -2, ..., -lags)`, where `0`
            corresponds the first predicted time step of each sample. If `output_chunk_shift > 0`, then
            lag `-1` translates to `-1 - output_chunk_shift` steps before the first prediction step.
            If a list of integers, each value must be < 0. Uses only the specified values as lags.
            If a dictionary, the keys correspond to the `series` component names (of the first series when
            using multiple series) and the values correspond to the component lags (integer or list of integers). The
            key 'default_lags' can be used to provide default lags for un-specified components. Raises and error if some
            components are missing and the 'default_lags' key is not provided.
            This model treats the target `series` as categorical features when lags are provided.
        lags_past_covariates
            Lagged `past_covariates` values used to predict the next time step/s.
            If an integer, must be > 0. Uses the last `n=lags_past_covariates` past lags; e.g. `(-1, -2, ..., -lags)`,
            where `0` corresponds to the first predicted time step of each sample. If `output_chunk_shift > 0`, then
            lag `-1` translates to `-1 - output_chunk_shift` steps before the first prediction step.
            If a list of integers, each value must be < 0. Uses only the specified values as lags.
            If a dictionary, the keys correspond to the `past_covariates` component names (of the first series when
            using multiple series) and the values correspond to the component lags (integer or list of integers). The
            key 'default_lags' can be used to provide default lags for un-specified components. Raises and error if some
            components are missing and the 'default_lags' key is not provided.
        lags_future_covariates
            Lagged `future_covariates` values used to predict the next time step/s. The lags are always relative to the
            first step in the output chunk, even when `output_chunk_shift > 0`.
            If a tuple of `(past, future)`, both values must be > 0. Uses the last `n=past` past lags and `n=future`
            future lags; e.g. `(-past, -(past - 1), ..., -1, 0, 1, .... future - 1)`, where `0` corresponds the first
            predicted time step of each sample. If `output_chunk_shift > 0`, the position of negative lags differ from
            those of `lags` and `lags_past_covariates`. In this case a future lag `-5` would point at the same
            step as a target lag of `-5 + output_chunk_shift`.
            If a list of integers, uses only the specified values as lags.
            If a dictionary, the keys correspond to the `future_covariates` component names (of the first series when
            using multiple series) and the values correspond to the component lags (tuple or list of integers). The key
            'default_lags' can be used to provide default lags for un-specified components. Raises and error if some
            components are missing and the 'default_lags' key is not provided.
        lags_future_covariates_stepwise
            Whether the `lags_future_covariates` of a component are relative to the output chunk step predicted by
            each estimator ("step-wise" lags) instead of the first step of the output chunk. E.g. with step-wise
            lags ``[0]``, the estimator predicting step ``h`` reads the future covariates at step ``h``. Only
            effective with ``output_chunk_length > 1``. If a boolean, applies to all components. If a dictionary,
            the keys correspond to the `future_covariates` component names and the values are booleans; omitted
            components default to ``False``, unless the key ``'default_lags'`` is given. Requires
            `lags_future_covariates`. With ``multi_models=False``, the single estimator predicts the last step of
            the output chunk, so step-wise lags are shifted by ``output_chunk_length - 1``. The feature names (and
            derived attributes such as feature importances) show the lags read by the estimator of the first
            predicted step: with ``multi_models=True``, lag ``k`` corresponds to ``k + h`` for the estimator of
            step ``h``. The `future_covariates` must extend up to ``output_chunk_length - 1`` steps further into
            the future than with ``False``. Default: ``False``.
        output_chunk_length
            Number of time steps predicted at once (per chunk) by the internal model. It is not the same as forecast
            horizon `n` used in `predict()`, which is the desired number of prediction points generated using a
            one-shot- or autoregressive forecast. Setting `n <= output_chunk_length` prevents auto-regression. This is
            useful when the covariates don't extend far enough into the future, or to prohibit the model from using
            future values of past and / or future covariates for prediction (depending on the model's covariate
            support).
        output_chunk_shift
            Optionally, the number of steps to shift the start of the output chunk into the future (relative to the
            input chunk end). This will create a gap between the input (history of target and past covariates) and
            output. If the model supports `future_covariates`, the `lags_future_covariates` are relative to the first
            step in the shifted output chunk. Predictions will start `output_chunk_shift` steps after the end of the
            target `series`. If `output_chunk_shift` is set, the model cannot generate autoregressive predictions
            (`n > output_chunk_length`).
        add_encoders
            A large number of past and future covariates can be automatically generated with `add_encoders`.
            This can be done by adding multiple pre-defined index encoders and/or custom user-made functions that
            will be used as index encoders. Additionally, a transformer such as Darts' :class:`Scaler` can be added to
            transform the generated covariates. This happens all under one hood and only needs to be specified at
            model creation.
            Read :meth:`SequentialEncoder <darts.dataprocessing.encoders.SequentialEncoder>` to find out more about
            ``add_encoders``. Default: ``None``. An example showing some of ``add_encoders`` features:

            .. highlight:: python
            .. code-block:: python

                def encode_year(idx):
                    return (idx.year - 1950) / 50

                add_encoders={
                    'cyclic': {'future': ['month']},
                    'datetime_attribute': {'future': ['hour', 'day_of_week']},
                    'position': {'past': ['relative'], 'future': ['relative']},
                    'custom': {'past': [encode_year]},
                    'transformer': Scaler(),
                    'tz': 'Europe/Berlin'
                }
            ..

            .. note::
                To enable past and / or future encodings for any `SKLearnModel`, you must also define the
                corresponding covariates lags with `lags_past_covariates` and / or `lags_future_covariates`.
        likelihood
            'classprobability' or ``None``. If set to 'classprobability', setting `predict_likelihood_parameters`
            in `predict()` will forecast class probabilities.
            Default: 'classprobability'
        random_state
            Controls the randomness for reproducible forecasting.
        multi_models
            If ``True``, a separate model will be trained for each future lag to predict. If ``False``, a single model
            is trained to predict all the steps in ``output_chunk_length`` (features lags are shifted back by
            ``output_chunk_length - n`` for each step `n`). Default: ``True``.
        use_static_covariates
            Whether the model should use static covariate information in case the input `series` passed to ``fit()``
            contain static covariates. If ``True``, and static covariates are available at fitting time, will enforce
            that all target `series` have the same static covariate dimensionality in ``fit()`` and ``predict()``.
        categorical_past_covariates
            Optionally, component name or list of component names specifying the past covariates that should be treated
            as categorical by the underlying `CatBoostRegressor`. The components that are specified as categorical
            must be integer-encoded. For more information on how CatBoost handles categorical features,
            visit: `Categorical feature support documentatio
            <https://catboost.ai/docs/en/features/categorical-features>`__.
        categorical_future_covariates
            Optionally, component name or list of component names specifying the future covariates that should be
            treated as categorical by the underlying `CatBoostRegressor`. The components that
            are specified as categorical must be integer-encoded.
        categorical_static_covariates
            Optionally, string or list of strings specifying the static covariates that should be treated as categorical
            by the underlying `CatBoostRegressor`. The components that
            are specified as categorical must be integer-encoded.
        **kwargs
            Additional keyword arguments passed to `catboost.CatBoostClassifier`.

        Examples
        --------
        >>> import numpy as np
        >>> from darts.datasets import WeatherDataset
        >>> from darts.models import CatBoostClassifierModel
        >>> series = WeatherDataset().load().resample("1D", method="mean")
        >>> # predicting if it will rain or not
        >>> target =  series['rain (mm)'][:105].map(lambda x: np.where(x > 0, 1, 0))
        >>> # optionally, use past observed rainfall (pretending to be unknown beyond index 105)
        >>> past_cov = series['T (degC)'][:105]
        >>> # optionally, use future pressure (pretending this component is a forecast)
        >>> future_cov = series['p (mbar)'][:111]
        >>> # predict 6 "will rain" values using the 12 past values of pressure and temperature,
        >>> # as well as the 6 pressure values corresponding to the forecasted period
        >>> model = CatBoostClassifierModel(
        >>>     lags=12,
        >>>     lags_past_covariates=12,
        >>>     lags_future_covariates=[0,1,2,3,4,5],
        >>>     output_chunk_length=6
        >>> )
        >>> model.fit(target, past_covariates=past_cov, future_covariates=future_cov)
        >>> pred = model.predict(6)
        >>> print(pred.values())
        [[0.]
         [0.]
         [0.]
         [1.]
         [1.]
         [1.]]
        """
        # likelihood always set to ClassProbability as it's the only supported classification likelihood
        # this allow users to predict class probabilities,
        # by setting `predict_likelihood_parameters`to `True` in `predict()`
        super().__init__(
            lags=lags,
            lags_past_covariates=lags_past_covariates,
            lags_future_covariates=lags_future_covariates,
            lags_future_covariates_stepwise=lags_future_covariates_stepwise,
            output_chunk_length=output_chunk_length,
            output_chunk_shift=output_chunk_shift,
            add_encoders=add_encoders,
            likelihood=likelihood,
            random_state=random_state,
            multi_models=multi_models,
            use_static_covariates=use_static_covariates,
            categorical_past_covariates=categorical_past_covariates,
            categorical_future_covariates=categorical_future_covariates,
            categorical_static_covariates=categorical_static_covariates,
            **kwargs,
        )

    @staticmethod
    def _create_model(**kwargs):
        """Instantiate the underlying CatBoostClassifier model"""
        return _CatBoostClassifierWrapper(**kwargs)

    def _set_likelihood(
        self,
        likelihood: str | None,
        output_chunk_length: int,
        multi_models: bool,
        quantiles: list[float] | None = None,
    ):
        """
        Check and set the likelihood.
        Only ClassProbability is supported for CatBoostClassifierModel.
        """
        self._likelihood = _get_likelihood(
            likelihood=likelihood,
            n_outputs=output_chunk_length if multi_models else 1,
            available_likelihoods=[LikelihoodType.ClassProbability],
        )

    def _format_samples(self, samples, labels=None):
        """
        For some reason CatBoostClassifier does regression when given continuous labels
        For consistency, an error is artificially raised on continuous labels
        """
        if labels is not None:
            if np.any(labels % 1 != 0):
                raise_log(
                    ValueError(
                        "Target series must only contain integer-like values. "
                        "Found decimal values instead."
                    ),
                )
        return super()._format_samples(samples=samples, labels=labels)

    @property
    def _supports_native_multioutput(self) -> bool:
        return False
