"""
Optimized Historical Forecasts Utils
------------------------------------
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypeGuard, TypeVar

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from darts.dataprocessing.pipeline import Pipeline
from darts.dataprocessing.transformers import (
    BaseDataTransformer,
    FittableDataTransformer,
)
from darts.logging import get_logger, raise_log
from darts.timeseries import TimeSeries, slice_intersect
from darts.typing import Frequency, TimeIndex, TimeSeriesLike, TimeStamp
from darts.utils.data.tabularization.utils import TARGET
from darts.utils.ts_utils import (
    SeriesType,
    get_series_seq_type,
    get_single_series,
    series2seq,
)
from darts.utils.utils import generate_index, n_steps_between

if TYPE_CHECKING:
    from darts.models import SKLearnModel
    from darts.models.forecasting.forecasting_model import ForecastingModel

logger = get_logger(__name__)

T = TypeVar("T")

ExtendedTimeIndex: TypeAlias = (
    TimeIndex | tuple[int, int] | tuple[pd.Timestamp, pd.Timestamp]
)


def _historical_forecasts_general_checks(
    model: ForecastingModel, series, kwargs, is_conformal: bool = False
):
    """
    Performs checks common to ForecastingModel and SKLearnModel backtest() methods

    Parameters
    ----------
    model
        The forecasting model.
    series
        Either series when called from ForecastingModel, or target_series if called from SKLearnModel
    kwargs
        Params specified by the caller of backtest(), they take precedence over the arguments' default values
    """
    # parse kwargs
    n = SimpleNamespace(**kwargs)
    series = series2seq(series)

    # check forecast horizon
    if n.forecast_horizon <= 0:
        raise_log(
            ValueError("`forecast_horizon` must be a positive integer."),
        )

    # check stride
    if n.stride <= 0:
        raise_log(
            ValueError("`stride` must be a positive integer."),
        )

    # check stride for ConformalModel
    if is_conformal and (
        n.stride < model.cal_stride or n.stride % model.cal_stride > 0
    ):
        raise_log(
            ValueError(
                f"`stride` must be a round-multiple of `cal_stride={model.cal_stride}` "
                f"and `>=cal_stride`. Received `stride={n.stride}`"
            ),
        )

    _general_checks_start(model=model, series=series, n=n, is_conformal=is_conformal)
    _general_checks_probabilistic(model=model, n=n)
    _general_checks_data_transformers(series=series, n=n)
    _general_checks_training(model=model, series=series, n=n)

    # check fit and predict kwargs
    _ = _historical_forecasts_sanitize_kwargs(
        model=model,
        fit_kwargs=n.fit_kwargs,
        predict_kwargs=n.predict_kwargs,
        retrain=n.retrain is not False and n.retrain != 0,
        val_length=n.val_length,
        show_warnings=n.show_warnings,
    )


def _general_checks_start(
    model: ForecastingModel,
    series: Sequence[TimeSeries],
    n: SimpleNamespace,
    is_conformal: bool,
):
    start = n.start
    start_format = n.start_format
    stride = n.stride

    if start is None:
        return

        # check start parameter in general (non series dependent)
    if isinstance(start, str):
        if start != "end":
            raise_log(
                ValueError(f"`start` string value must be 'end', received '{start}'.")
            )
        # start="end" skips all position/timestamp/overlap_end checks;
        # validation happens in _get_historical_forecasts_setup per series
        return

    if not isinstance(start, float | int | np.int64 | pd.Timestamp):
        raise_log(
            TypeError(
                "`start` must be either `float`, `int`, `pd.Timestamp`, `'end'` or `None`."
            )
        )

    if start_format not in ["position", "value"]:
        raise_log(
            ValueError(
                f"`start_format` must be one of ['position', 'value']. Received '{start_format}'."
            )
        )
    if start_format == "position" and not isinstance(start, int | np.int64):
        raise_log(
            ValueError(
                f"Since `start_format='position'`, `start` must be an integer, received {type(start)}."
            ),
        )
    if isinstance(start, float):
        if is_conformal:
            raise_log(
                ValueError(
                    "`start` of type float is not supported for `ConformalModel`."
                ),
            )
        if not 0.0 <= start <= 1.0:
            raise_log(ValueError("if `start` is a float, must be between 0.0 and 1.0."))

    series_freq = None
    for idx, series_ in enumerate(series):
        start_is_value = False
        # check specifically for int and Timestamp as error by `get_timestamp_at_point` is too generic
        if isinstance(start, pd.Timestamp):
            if not series_._has_datetime_index:
                raise_log(
                    ValueError(
                        "if `start` is a `pd.Timestamp`, all series must be indexed with a `pd.DatetimeIndex`"
                    ),
                )
            if start > series_.end_time():
                raise_log(
                    ValueError(
                        f"`start` time `{start}` is after the last timestamp `{series_.end_time()}` of the "
                        f"series at index: {idx}."
                    ),
                )
            start_is_value = True
        elif isinstance(start, int | np.int64):
            if start_format == "position" or series_.has_datetime_index:
                if start >= len(series_):
                    raise_log(
                        ValueError(
                            f"`start` position `{start}` is out of bounds for series of length {len(series_)} "
                            f"at index: {idx}."
                        ),
                    )
            else:
                if start > series_.end_time():  # format "value" and range index
                    raise_log(
                        ValueError(
                            f"`start` time `{start}` is larger than the last index `{series_.end_time()}` "
                            f"for series at index: {idx}."
                        ),
                    )
                start_is_value = True

        # `ConformalModel` with `start_format='value'` requires all series to have the same frequency
        if is_conformal and start_is_value:
            if series_freq is None:
                series_freq = series_.freq

            if series_freq != series_.freq:
                raise_log(
                    ValueError(
                        f"Found mismatching `series` time index frequencies `{series_freq}` and `{series_.freq}`. "
                        f"`start_format='value'` with `ConformalModel` is only supported if all series in "
                        f"`series` have the same frequency."
                    ),
                )

        # find valid start position relative to the series start time, otherwise raise an error
        start_idx, _ = _get_start_index(series_, idx, start, start_format, stride)

        # check that `overlap_end` and `start` are a valid combination
        overlap_end = n.overlap_end
        if (
            not overlap_end
            and start_idx + n.forecast_horizon + model.output_chunk_shift > len(series_)
        ):
            # verbose error messages
            if start_format == "position" or (
                not isinstance(start, pd.Timestamp) and series_._has_datetime_index
            ):
                start_value_msg = f"`start` position `{start}` corresponding to time"
            else:
                start_value_msg = "`start` time"
            start_ = series_._time_index[start_idx]
            raise_log(
                ValueError(
                    f"{start_value_msg} `{start_}` is too late in the series {idx} to make any "
                    f"predictions with `overlap_end` set to `False`."
                ),
            )


def _general_checks_probabilistic(model: ForecastingModel, n: SimpleNamespace):
    # duplication of ForecastingModel.predict() check for the optimized historical forecasts implementations
    if not model.supports_probabilistic_prediction and n.num_samples > 1:
        raise_log(
            ValueError("`num_samples > 1` is only supported for probabilistic models."),
        )

    # check direct likelihood parameter prediction before fitting a model
    if not n.predict_likelihood_parameters:
        return

    if not model.supports_likelihood_parameter_prediction:
        raise_log(
            ValueError(
                f"Model `{model.__class__.__name__}` does not support `predict_likelihood_parameters=True`. "
                f"Either the model does not support likelihoods, or no `likelihood` was used at model "
                f"creation."
            )
        )
    if n.num_samples != 1:
        raise_log(
            ValueError(
                f"`predict_likelihood_parameters=True` is only supported for `num_samples=1`, "
                f"received {n.num_samples}."
            ),
        )

    if (
        model.output_chunk_length is not None
        and n.forecast_horizon > model.output_chunk_length
    ):
        raise_log(
            ValueError(
                "`predict_likelihood_parameters=True` is only supported for `forecast_horizon` smaller than or "
                "equal to model's `output_chunk_length`."
            ),
        )


def _general_checks_data_transformers(series: Sequence[TimeSeries], n: SimpleNamespace):
    data_transformers = n.data_transformers
    if data_transformers is None:
        return

    # check the type
    if not isinstance(data_transformers, dict):
        raise_log(
            ValueError("`data_transformers` must be either `None` or a dictionary.")
        )
    # check the keys
    supported_keys = {"series", "past_covariates", "future_covariates"}
    incorrect_keys = set(data_transformers.keys()) - supported_keys
    if len(incorrect_keys) > 0:
        raise_log(
            ValueError(
                f"The keys supported by `data_transformers` are {supported_keys}, received the following "
                f"incorrect keys: {incorrect_keys}."
            ),
        )

    # convert to Pipelines
    data_pipelines = _convert_data_transformers(
        data_transformers=data_transformers, copy=False
    )
    # extract pipelines containing at least one fittable element
    fittable_pipelines = [
        transf_ for transf_ in data_pipelines.values() if transf_.fittable
    ]
    # extract pipelines where all the fittable transformer are fitted globally
    global_fit_pipelines = [
        transf_ for transf_ in fittable_pipelines if transf_._global_fit
    ]

    if n.retrain:
        # if more than one series is passed and the pipelines are retrained, they cannot be global
        if (
            n.show_warnings
            and len(series) > 1
            and len(global_fit_pipelines) > 0
            and not n.apply_globally
        ):
            logger.warning(
                "When `retrain=True` and multiple series are provided, the fittable `data_transformers` "
                "are trained on each series independently (`global_fit=True` will be ignored)."
            )
        return

    # must already be fitted without retraining
    not_fitted_pipelines = [
        name_
        for name_, transf_ in data_pipelines.items()
        if transf_.fittable and not transf_._fit_called
    ]
    if len(not_fitted_pipelines) > 0:
        raise_log(
            ValueError(
                "All the fittable entries in `data_transformers` must already be fitted when "
                f"`retrain=False`, the following entries were not fitted: {', '.join(not_fitted_pipelines)}."
            ),
        )
    # extract the number of fitted params in each pipeline (already fitted)
    fitted_params_pipelines = [
        max(
            len(t._fitted_params)
            for t in pipeline
            if isinstance(t, FittableDataTransformer)
        )
        for pipeline in data_pipelines.values()
    ]

    if len(series) > 1:
        # if multiple series are passed and the pipelines are not all globally fitted, the number of series must
        # match the number of fitted params in the pipelines
        if len(global_fit_pipelines) != len(fittable_pipelines) and len(series) != max(
            fitted_params_pipelines
        ):
            raise_log(
                ValueError(
                    f"When multiple series are provided, their number should match the number of "
                    f"`TimeSeries` used to fit the data transformers `n={max(fitted_params_pipelines)}` "
                    f"(only relevant for fittable transformers that use `global_fit=False`)."
                ),
            )
    else:
        # at least one pipeline was fitted on several series with `global_fit=False` but only
        # one series was passed
        if n.show_warnings and max(fitted_params_pipelines) > 1:
            logger.warning(
                "Provided only a single series, but at least one of the `data_transformers` "
                "that use `global_fit=False` was fitted on multiple `TimeSeries`."
            )


def _general_checks_training(
    model: ForecastingModel, series: Sequence[TimeSeries], n: SimpleNamespace
):
    retrain = n.retrain
    val_length = n.val_length

    # check retrain value
    if not (
        isinstance(retrain, bool)
        or (isinstance(retrain, int) and retrain >= 0)
        or (isinstance(retrain, Callable))
    ):
        raise_log(
            ValueError(
                "`retrain` must be either `bool`, positive `int` or a "
                "`Callable` returning a `bool`."
            ),
        )
    elif isinstance(retrain, Callable):
        retrain_func = retrain

        # check that the signature matches the documentation
        expected_arguments = [
            "counter",
            "pred_time",
            "train_series",
            "past_covariates",
            "future_covariates",
        ]
        passed_arguments = list(inspect.signature(retrain_func).parameters.keys())
        if expected_arguments != passed_arguments:
            raise_log(
                ValueError(
                    f"the Callable `retrain` must have a signature/arguments matching "
                    f"the following positional arguments: `{expected_arguments}`."
                ),
            )

        # passing dummy values to check the type of the output
        result = retrain_func(
            counter=0,
            pred_time=get_single_series(series).end_time(),
            train_series=get_single_series(series),
            past_covariates=get_single_series(n.past_covariates),
            future_covariates=get_single_series(n.future_covariates),
        )
        if not isinstance(result, bool):
            raise_log(
                ValueError(
                    f"Return value of `retrain` must be bool, received {type(result)}"
                ),
            )

    # model must have been fitted if not retraining
    if not model._fit_called and retrain is False:
        raise_log(
            ValueError(
                "The model has not been fitted yet, and `retrain` is ``False``. "
                "Either call `fit()` before `historical_forecasts()`, or set `retrain` "
                "to something different than ``False``."
            ),
        )
    # only certain trained models support non-retrainable historical forecasts
    if (isinstance(retrain, Callable) or int(retrain) != 1) and (
        not model._supports_non_retrainable_historical_forecasts
    ):
        raise_log(
            ValueError(
                f"{model.__class__.__base__.__name__} does not support historical forecasting "
                f"with `retrain` set to `False`. For now, this is only supported with "
                f"GlobalForecastingModels such as TorchForecastingModels. For more information, "
                f"read the documentation for `retrain` in `historical_forecasts()`"
            ),
        )

    # check training length
    if n.train_length is not None and n.train_length <= 0:
        raise_log(
            ValueError("`train_length` must be `None` or a positive integer."),
        )
    elif n.train_length is not None:
        if retrain is False:
            raise_log(
                ValueError("Cannot use `train_length` with `retrain=False`."),
            )
        elif n.train_length < model.min_train_series_length:
            raise_log(
                ValueError(
                    "`train_length` is too small for the training requirements of this model. "
                    f"Must be `>={model.min_train_series_length}`."
                ),
            )

    # check val length
    if val_length < 0:
        raise_log(
            ValueError("`val_length` must be a non-negative integer."),
        )
    elif val_length >= 1:
        if retrain is False:
            raise_log(
                ValueError("Cannot use `val_length` with `retrain=False`."),
            )
        elif val_length < model._target_window_lengths[1]:
            # val length must cover at least one full prediction output (e.g. output window)
            # the first input window is taken from the end of training series to use all available data
            raise_log(
                ValueError(
                    f"`val_length` is too small for the validation requirements of this model. "
                    f"Must be `>={model._target_window_lengths[1]}`."
                )
            )

    if (
        n.sample_weight is not None
        and not isinstance(n.sample_weight, str)
        and model.supports_sample_weight
    ):
        sample_weight = series2seq(n.sample_weight)
        for idx, (series_, sample_weight_) in enumerate(zip(series, sample_weight)):
            is_valid = (
                sample_weight_.freq == series_.freq
                and sample_weight_.start_time() <= series_.start_time()
                and len(sample_weight_) >= len(series_)
            )
            if not is_valid:
                raise_log(
                    ValueError(
                        f"`sample_weight` at series index {idx} must contain at least all times "
                        f"of the corresponding target `series`."
                    ),
                )


def _historical_forecasts_sanitize_kwargs(
    model: ForecastingModel,
    fit_kwargs: dict[str, Any] | None,
    predict_kwargs: dict[str, Any] | None,
    retrain: bool,
    val_length: int,
    show_warnings: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert kwargs to dictionary, check that their content is compatible with called methods."""
    hfc_args = set(inspect.signature(model.historical_forecasts).parameters)
    # replace `forecast_horizon` with `n` and allow some duplicate parameters
    hfc_args = hfc_args - {"forecast_horizon", "verbose"}
    hfc_args = hfc_args.union({"n"})

    if fit_kwargs is None:
        fit_kwargs = dict()
    elif retrain:
        fit_kwargs = _historical_forecasts_check_kwargs(
            hfc_args=hfc_args,
            name_kwargs="fit_kwargs",
            dict_kwargs=fit_kwargs,
        )
        if val_length > 0 and fit_kwargs.get("val_series") is not None:
            raise_log(
                ValueError(
                    "`val_length` must be `0` when `val_series` is provided in `fit_kwargs`."
                ),
            )
    elif show_warnings:
        logger.warning(
            "`fit_kwargs` was provided with `retrain=False`, the argument will be ignored."
        )

    if predict_kwargs is None:
        predict_kwargs = dict()
    else:
        predict_kwargs = _historical_forecasts_check_kwargs(
            hfc_args=hfc_args,
            name_kwargs="predict_kwargs",
            dict_kwargs=predict_kwargs,
        )
    return fit_kwargs, predict_kwargs


def _historical_forecasts_check_kwargs(
    hfc_args: set[str],
    name_kwargs: str,
    dict_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """
    Return the kwargs dict without the arguments unsupported by the model method.

    Raise a warning if some argument are not supported and an exception if some arguments interfere with
    historical_forecasts logic.
    """
    invalid_args = set(dict_kwargs).intersection(hfc_args)
    if len(invalid_args) > 0:
        raise_log(
            ValueError(
                f"The following parameters cannot be passed in `{name_kwargs}`: {invalid_args}. "
                f"Make sure to pass them explicitly to the function/method."
            ),
        )
    return dict_kwargs


def _get_start_index(
    series: TimeSeries,
    series_idx: int,
    start: TimeStamp | float | Literal["end"],
    start_format: Literal["value", "position"],
    stride: int,
    historical_forecasts_time_index: ExtendedTimeIndex | None = None,
):
    """Finds a valid historical forecast start point within either `series` or `historical_forecasts_time_index`
    (depending on whether `historical_forecasts_time_index` is passed, denoted as `ref`).

    - If `start` is larger or equal to the first index of `ref`, uses `start` directly.
    - If `start` is before the first index of `ref`, tries to find a start point within `ref` that lies a
      round-multiple `stride` time steps ahead of `start`.

    Raises an error if the new start index from above is larger than the last index in `ref`.

    Parameters
    ----------
    series
        A time series. If `historical_forecasts_time_index` is `None`, will use this series' time index as a reference
        index.
    series_idx
        The sequence index of the `series`.
    start
        The start point for historical forecasts.
    start_format
        The start format for historical forecasts.
    stride
        The stride for historical forecasts.
    historical_forecasts_time_index
        Optionally, the historical forecast index (or the boundaries only) to use as the reference index.
    """
    series_start, series_end = series.start_time(), series.end_time()
    has_dti = series._has_datetime_index
    # find start position relative to the series start time
    if isinstance(start, float):
        # fraction of series
        rel_start = series.get_index_at_point(start)
    elif start_format == "value" and not (isinstance(start, int) and has_dti):
        # start is a time stamp for DatetimeIndex, and integer for RangeIndex
        rel_start = n_steps_between(start, series_start, freq=series.freq)
    else:
        # start is a positional index
        start: int
        rel_start = start if start >= 0 else len(series) - abs(start)

    # find actual start time
    start_idx = _adjust_start(rel_start, stride)
    _check_start(
        series=series,
        start_idx=start_idx,
        start=start,
        start_format=start_format,
        series_start=series_start,
        ref_start=series_start,
        ref_end=series_end,
        stride=stride,
        series_idx=series_idx,
        is_historical_forecast=False,
    )
    if historical_forecasts_time_index is not None:
        hfc_start, hfc_end = (
            historical_forecasts_time_index[0],
            historical_forecasts_time_index[-1],
        )
        # at this point, we know that `start_idx` is within `series`. Now, find the position of that time step
        # relative to the first forecastable point
        rel_start_hfc = n_steps_between(
            series._time_index[start_idx], hfc_start, freq=series.freq
        )
        # get the positional index of `hfc_start` in `series`
        hfc_start_idx = start_idx - rel_start_hfc
        # potentially, adjust the position to be inside the forecastable points
        hfc_start_idx += _adjust_start(rel_start_hfc, stride)
        _check_start(
            series=series,
            start_idx=hfc_start_idx,
            start=start,
            start_format=start_format,
            series_start=series_start,
            ref_start=hfc_start,
            ref_end=hfc_end,
            stride=stride,
            series_idx=series_idx,
            is_historical_forecast=True,
        )
        start_idx = hfc_start_idx
    return start_idx, rel_start


def _adjust_start(rel_start, stride):
    """If relative start position `rel_start` is negative, then adjust it to the first non-negative index that lies a
    round-multiple of `stride` ahead of `rel_start`
    """
    if rel_start >= 0:
        start_idx = rel_start
    else:
        # if `start` lies before the start time of `series` -> check if there is a valid start point in
        # `series` that is a round-multiple of `stride` ahead of `start`
        start_idx = (
            rel_start
            + (abs(rel_start) // stride + int(abs(rel_start) % stride > 0)) * stride
        )
    return start_idx


def _check_start(
    series: TimeSeries,
    start_idx: int,
    start: TimeStamp | float,
    start_format: Literal["value", "position"],
    series_start: TimeStamp,
    ref_start: TimeStamp,
    ref_end: TimeStamp,
    stride: int,
    series_idx: int,
    is_historical_forecast: bool,
):
    """Raises an error if the start index (position) is not within the series."""
    if start_idx < len(series):
        return

    if start_format == "position" or (
        not isinstance(start, pd.Timestamp) and series._has_datetime_index
    ):
        start_format_msg = f"position `{start}` corresponding to time "
        if isinstance(start, float):
            # fraction of series
            start = series.get_index_at_point(start)
        elif start >= 0:
            # start >= 0 is relative to the start
            start = series.start_time() + start * series.freq
        else:
            # start < 0 is relative to the end
            start = series.end_time() + (start + 1) * series.freq
    else:
        start_format_msg = "time "
    ref_msg = "" if not is_historical_forecast else "historical forecastable "
    start_new = series_start + start_idx * series.freq
    raise_log(
        ValueError(
            f"`start` {start_format_msg}`{start}` is smaller than the first {ref_msg}time index "
            f"`{ref_start}` for series at index: {series_idx}, and could not find a valid start "
            f"point within the {ref_msg}time index that lies a round-multiple of `stride={stride}` "
            f"ahead of `start` (first inferred start is `{start_new}`, but last {ref_msg}time index "
            f"is `{ref_end}`."
        ),
    )


def _get_historical_forecasts_setup(
    model: ForecastingModel,
    series: TimeSeries,
    past_covariates: TimeSeries | None,
    future_covariates: TimeSeries | None,
    series_idx: int,
    forecast_horizon: int,
    start: TimeStamp | float | Literal["end"] | None,
    start_format: Literal["value", "position"],
    stride: int,
    overlap_end: bool,
    retrain: bool | int | Callable[..., bool],
    train_length: int | None,
    val_length: int,
    show_warnings: bool,
) -> tuple[
    tuple[int, int] | tuple[pd.Timestamp, pd.Timestamp] | None,
    TimeSeries,
    int | None,
    int,
]:
    # get the first and last historical forecast start points for either (re)training or (zero shot) prediction
    # mode; models that don't require training (e.g. global naive models, foundation models without fine-tuning)
    # use prediction-mode extreme lags even when retrain is set
    is_training = bool(retrain) and model._requires_training
    overlap_end = True if start == "end" else overlap_end
    historical_forecasts_time_index = _get_maximum_historical_forecastable_time_index(
        model=model,
        series=series,
        forecast_horizon=forecast_horizon,
        overlap_end=overlap_end,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        is_training=is_training,
    )

    if historical_forecasts_time_index is None:
        raise_log(
            ValueError(
                f"Cannot build any dataset {'to train the model' if is_training else 'for prediction'} "
                f"with the provided `series` and `*_covariates` at series index: {series_idx}. "
                f"The minimum {'training' if is_training else 'prediction'} input time index requirements "
                f"were not met. Please check the time index of `series` and `*_covariates`."
            ),
        )

    if is_training:
        # trainable time indexes (considering lags and available covariates)
        # We need the first value timestamp to be used in order to properly shift the series
        # Look at both past and future, since the target lags must be taken in consideration
        min_timestamp_series = (
            historical_forecasts_time_index[0]
            - model.min_train_series_length * series.freq
        )
    else:
        # predictable time indexes (assuming model is already trained)
        # we are only predicting: start of the series does not have to change
        min_timestamp_series = series.start_time()

    # based on `is_training`, historical_forecasts_time_index is based either on train or predict
    (
        historical_forecasts_time_index,
        train_length,
        val_length,
    ) = _adjust_historical_forecasts_time_index_training(
        model=model,
        historical_forecasts_time_index=historical_forecasts_time_index,
        series=series,
        series_idx=series_idx,
        is_training=is_training,
        train_length=train_length,
        val_length=val_length,
        show_warnings=show_warnings,
    )

    # based on `start`, historical_forecasts_time_index is shortened
    historical_forecasts_time_index = _adjust_historical_forecasts_time_index(
        series=series,
        series_idx=series_idx,
        historical_forecasts_time_index=historical_forecasts_time_index,
        start=start,
        start_format=start_format,
        stride=stride,
        show_warnings=show_warnings,
    )

    # adjust the start of the series depending on whether we train (at some point), or predict only
    # must be performed after the operation on historical_forecasts_time_index
    if min_timestamp_series > series.start_time():
        series = series.drop_before(min_timestamp_series, keep_point=True)

    return historical_forecasts_time_index, series, train_length, val_length


def _get_maximum_historical_forecastable_time_index(
    model: ForecastingModel,
    series: TimeSeries,
    forecast_horizon: int,
    overlap_end: bool,
    past_covariates: TimeSeries | None = None,
    future_covariates: TimeSeries | None = None,
    is_training: bool | None = False,
) -> ExtendedTimeIndex | None:
    """Computes the maximum historical forecastable time index for training or prediction mode.

    Only accounts for `is_training`, `forecast_horizon`, `overlap_end`.

    Returns the largest time_index representing the subset of each timestamps for which historical forecasts can be
    made, given the model's properties, the training series
    and the covariates.
        - If ``None`` is returned, there is no point where a forecast can be made.

        - If ``is_training=False``, it returns the time_index subset of predictable timestamps.

        - If ``is_training=True``, it returns the time_index subset of trainable timestamps. A trainable
        timestamp is a timestamp that has a training sample of length at least ``self.training_sample_length``
            preceding it.

    Additionally, it accounts for auto-regression (forecast_horizon > model.output_chunk_length , and overlap_end.
        - In case of auto-regression, we have to step back the last possible predictable/trainable time step if the
          covariates are too short
        - In case overlap_end=False, the latest possible predictable/trainable time step is shifted back if a
          prediction starting from that point would go beyond the end of `series`.


    Parameters
    ----------
    series
        A target series.
    forecast_horizon
        The forecast horizon for the predictions.
    overlap_end
        Whether the returned forecasts can go beyond the series' end or not.
    past_covariates
        Optionally, a past covariates.
    future_covariates
        Optionally, a future covariates.
    is_training
        Whether the returned time_index should be taking into account the training.
    Returns
    -------
    pd.DatetimeIndex | pd.RangeIndex | tuple[int, int] | tuple[pd.Timestamp, pd.Timestamp] | None
        The longest time_index that can be used for historical forecasting, either as a range or a tuple.

    Examples
    --------
    >>> model = LinearRegressionModel(lags=3, output_chunk_length=2)
    >>> model.fit(train_series)
    >>> series = TimeSeries.from_times_and_values(pd.date_range('2000-01-01', '2000-01-10'), np.arange(10))
    >>> model._get_maximum_historical_forecastable_time_index(series=series, is_training=False, forecast_horizon=1)
    DatetimeIndex(
            ['2000-01-04', '2000-01-05', '2000-01-06', '2000-01-07', '2000-01-08', '2000-01-09', '2000-01-10'],
            dtype='datetime64[ns]', freq='D'
    )
    >>> model._get_maximum_historical_forecastable_time_index(series=series, is_training=True)
    DatetimeIndex(['2000-01-06', '2000-01-08', '2000-01-09', '2000-01-10'], dtype='datetime64[ns]', freq='D')
    >>> model = NBEATSModel(input_chunk_length=3, output_chunk_length=3)
    >>> model.fit(train_series, train_past_covariates)
    >>> series = TimeSeries.from_times_and_values(pd.date_range('2000-10-01', '2000-10-09'), np.arange(8))
    >>> past_covariates = TimeSeries.from_times_and_values(
    >>>     pd.date_range('2000-10-03', '2000-10-20'),
    >>>     np.arange(18)
    >>> )
    >>> model._get_maximum_historical_forecastable_time_index(
    >>>     series=series,
    >>>     past_covariates=past_covariates,
    >>>     is_training=False,
    >>>     forecast_horizon=1,
    >>> )
    DatetimeIndex(['2000-10-06', '2000-10-07', '2000-10-08', '2000-10-09'], dtype='datetime64[ns]', freq='D')
    >>>  # Only one point is trainable; it corresponds to the first point after we reach a common subset of
    >>> # timestamps of training_sample_length length.
    >>> model._get_maximum_historical_forecastable_time_index(
    >>>     series=series,
    >>>     past_covariates=past_covariates,
    >>>     is_training=True,
    >>> )
    DatetimeIndex(['2000-10-09'], dtype='datetime64[ns]', freq='D')
    """

    (
        min_target_lag,
        max_target_lag,
        min_past_cov_lag,
        max_past_cov_lag,
        min_future_cov_lag,
        max_future_cov_lag,
        output_chunk_shift,
    ) = model.extreme_lags

    # max_target_lag < 0 are local models which can predict for n (horizon) -> infinity (no auto-regression)
    is_autoregression = (
        max_target_lag >= 0
        and forecast_horizon > max_target_lag - output_chunk_shift + 1
    )

    if min_target_lag is None:
        min_target_lag = 0

    if _is_sklearn_like(model):
        # depending on SKLearnModel output strategy, prediction steps < output_chunk_length
        # might look further into the past
        extra_lookback = model.tabularizer.strategy.feature_lag_offset
    else:
        extra_lookback = 0

    # longest possible time index for target
    if is_training:
        start = (
            series.start_time() + (max_target_lag - min_target_lag + 1) * series.freq
        )
    else:
        start = series.start_time() + (extra_lookback - min_target_lag) * series.freq
    end = series.end_time() + 1 * series.freq

    intersect_ = (start, end)

    # longest possible time index for past covariates
    if (min_past_cov_lag is not None) and (past_covariates is not None):
        if is_training:
            start_pc = (
                past_covariates.start_time()
                + (max_target_lag - min_past_cov_lag + 1) * past_covariates.freq
            )
        else:
            start_pc = (
                past_covariates.start_time()
                + (extra_lookback - min_past_cov_lag) * past_covariates.freq
            )

        shift_pc_end = max_past_cov_lag
        if is_autoregression:
            # we step back in case of auto-regression
            shift_pc_end += forecast_horizon - (max_target_lag - output_chunk_shift + 1)
        end_pc = past_covariates.end_time() - shift_pc_end * past_covariates.freq

        intersect_ = (
            max([intersect_[0], start_pc]),
            min([intersect_[1], end_pc]),
        )

    # longest possible time index for future covariates
    if (min_future_cov_lag is not None) and (future_covariates is not None):
        if is_training:
            start_fc = (
                future_covariates.start_time()
                + (max_target_lag - min_future_cov_lag + 1) * future_covariates.freq
            )
        else:
            start_fc = (
                future_covariates.start_time()
                + (extra_lookback - min_future_cov_lag) * future_covariates.freq
            )

        shift_fc_end = max_future_cov_lag
        if is_autoregression:
            # we step back in case of auto-regression
            shift_fc_end += forecast_horizon - (max_target_lag - output_chunk_shift + 1)
        elif max_target_lag < 0:
            # local models have no fixed output window but still need future
            # covariates for the full forecast horizon
            shift_fc_end += forecast_horizon - 1
        end_fc = future_covariates.end_time() - shift_fc_end * future_covariates.freq

        intersect_ = (
            max([intersect_[0], start_fc]),
            min([intersect_[1], end_fc]),
        )

    # overlap_end = False -> predictions must not go beyond end of target series
    if (
        not overlap_end
        and intersect_[1] + (forecast_horizon + output_chunk_shift - 1) * series.freq
        > series.end_time()
    ):
        intersect_ = (
            intersect_[0],
            end - (forecast_horizon + output_chunk_shift) * series.freq,
        )

    # more than one training sample is required; start later
    if is_training and model.min_train_samples > 1:
        intersect_ = (
            intersect_[0] + (model.min_train_samples - 1) * series.freq,
            intersect_[1],
        )

    # end comes before the start
    if intersect_[1] < intersect_[0]:
        return None

    return intersect_


def _adjust_historical_forecasts_time_index(
    series: TimeSeries,
    series_idx: int,
    historical_forecasts_time_index: ExtendedTimeIndex,
    start: TimeStamp | float | Literal["end"] | None,
    start_format: Literal["position", "value"],
    stride: int,
    show_warnings: bool,
) -> ExtendedTimeIndex:
    """
    Shrink the beginning and end of the historical forecasts time index based on the value of `start`.
    """
    if start is None:
        return historical_forecasts_time_index

    if start == "end":
        desired_pred_time = series.end_time() + series.freq
        if (
            desired_pred_time < historical_forecasts_time_index[0]
            or desired_pred_time > historical_forecasts_time_index[1]
        ):
            raise_log(
                ValueError(
                    f"Cannot generate a forecast with `start='end'` for series at index: {series_idx}. "
                    f"The prediction start point one step after the series end "
                    f"(`{desired_pred_time}`) is outside the forecastable time range "
                    f"`({historical_forecasts_time_index[0]}, {historical_forecasts_time_index[1]})`. "
                    f"Please check that the `series` and `*_covariates` are long enough."
                ),
            )
        return desired_pred_time, desired_pred_time

    # retrieve actual start
    # find valid start position relative to the hfc start time, otherwise raise an error
    start_idx, start_idx_orig = _get_start_index(
        series=series,
        series_idx=series_idx,
        start=start,
        start_format=start_format,
        stride=stride,
        historical_forecasts_time_index=historical_forecasts_time_index,
    )
    start_time = series._time_index[start_idx]

    if start_time > historical_forecasts_time_index[1]:
        start_value_msg = _get_start_value_msg(
            series=series,
            start=start,
            start_format=start_format,
            start_idx_orig=start_idx_orig,
        )
        raise_log(
            ValueError(
                f"`start` {start_value_msg} is after the last historical forecastable time index "
                f"`{historical_forecasts_time_index[1]}` for series at index: {series_idx}. "
                f"Please check the time index of `series` and `*_covariates`."
            ),
        )

    if start_idx != start_idx_orig and show_warnings:
        start_value_msg = _get_start_value_msg(
            series=series,
            start=start,
            start_format=start_format,
            start_idx_orig=start_idx_orig,
        )
        logger.warning(
            f"`start` {start_value_msg} is before the first predictable/trainable historical "
            f"forecasting point for series at index: {series_idx}. Using the first historical forecasting "
            f"point `{start_time}` that lies a round-multiple of `stride={stride}` "
            f"ahead of `start`. To hide these warnings, set `show_warnings=False`."
        )
    historical_forecasts_time_index = (
        max(historical_forecasts_time_index[0], start_time),
        historical_forecasts_time_index[1],
    )
    return historical_forecasts_time_index


def _get_start_value_msg(
    series: TimeSeries,
    start: TimeStamp | float | Literal["end"] | None,
    start_format: Literal["position", "value"],
    start_idx_orig: int,
) -> str:
    """Get a resolved start value message for warnings and exceptions."""
    if start_idx_orig >= 0:
        start_time_orig = series._time_index[start_idx_orig]
    else:
        start_time_orig = series.start_time() + start_idx_orig * series.freq

    if start_format == "position" or (
        not isinstance(start, pd.Timestamp) and series._has_datetime_index
    ):
        start_value_msg = (
            f"position `{start}` corresponding to time `{start_time_orig}`"
        )
    else:
        start_value_msg = f"time `{start_time_orig}`"
    return start_value_msg


def _adjust_historical_forecasts_time_index_training(
    model: ForecastingModel,
    historical_forecasts_time_index: ExtendedTimeIndex,
    series: TimeSeries,
    series_idx: int,
    is_training: bool,
    train_length: int | None,
    val_length: int,
    show_warnings: bool,
) -> tuple[ExtendedTimeIndex, int | None, int]:
    """
    Shrink the beginning of the historical forecasts time index based on the value of `is_training`, `train_length`
    and `val_length`.
    """
    # if not training and model is already fitted, ignore train_length and val_length
    effective_train_length = None
    effective_val_length = 0

    if not (is_training or (not model._fit_called)):
        return (
            historical_forecasts_time_index,
            effective_train_length,
            effective_val_length,
        )

    # adjust start time based on train_length
    warn_train_length = False
    start_time = historical_forecasts_time_index[0]
    if train_length is not None:
        # hfc start might already be shifted from target-only start due to shorter covariates;
        # we want `train_length` to start from the first target step that is used for training
        start_shifted = n_steps_between(
            end=historical_forecasts_time_index[0],
            start=series.start_time() + model.min_train_series_length * series.freq,
            freq=series.freq,
        )
        train_length_adjusted = train_length + start_shifted
        if train_length_adjusted < len(series):
            train_length_start = series._time_index[train_length_adjusted]
        else:
            train_length_start = (
                series.start_time() + train_length_adjusted * series.freq
            )

        if train_length_start > historical_forecasts_time_index[-1]:
            # train_length extends beyond available data
            warn_train_length = True
        else:
            # train_length is valid
            effective_train_length = train_length
            if train_length_start > historical_forecasts_time_index[0]:
                start_time = train_length_start

    historical_forecasts_time_index = (start_time, historical_forecasts_time_index[1])

    # adjust start time based on val_length
    warn_val_length = False
    start_time = historical_forecasts_time_index[0]
    if val_length:
        # adjust for val_length
        val_length_start = historical_forecasts_time_index[0] + val_length * series.freq
        if val_length_start > historical_forecasts_time_index[-1]:
            # val_length extends beyond available data
            warn_val_length = True
        else:
            # val_length is valid
            effective_val_length = val_length
            start_time = val_length_start

            if not model.supports_transferable_series_prediction:
                # if the model cannot be trained on partial history, ignore val_length but still
                if show_warnings:
                    logger.warning(
                        "`val_length` is ignored (no validation set will be created) since "
                        "the model must be trained on the entire series history ending just "
                        "before the prediction start time. To hide these warnings, set "
                        "`show_warnings=False`."
                    )
                effective_val_length = 0

    historical_forecasts_time_index = (start_time, historical_forecasts_time_index[1])

    if warn_train_length and show_warnings:
        logger.warning(
            f"`train_length` is too large for the historical forecasts of the series at index: {series_idx}. "
            f"Ignoring `train_length` and using default behavior where all available time steps up "
            f"until the end of the expanding training set. To hide these warnings, set `show_warnings=False`."
        )
    if warn_val_length and show_warnings:
        logger.warning(
            f"`val_length` is too large for the historical forecasts of the series at index: {series_idx}. "
            f"Ignoring `val_length` and will not pass an evaluation set to fit the model. To hide these "
            f"warnings, set `show_warnings=False`."
        )

    return historical_forecasts_time_index, effective_train_length, effective_val_length


def _get_historical_forecast_boundaries(
    model: ForecastingModel,
    series: TimeSeries,
    series_idx: int,
    past_covariates: TimeSeries | None,
    future_covariates: TimeSeries | None,
    start: TimeStamp | float | Literal["end"] | None,
    start_format: Literal["position", "value"],
    forecast_horizon: int,
    overlap_end: bool,
    stride: int,
    freq: Frequency,
    show_warnings: bool = True,
) -> tuple[Any, ...]:
    """
    Based on the boundaries of the forecastable time index, generates the boundaries of each covariates using the lags.

    For TimeSeries with a RangeIndex, the boundaries are converted to positional indexes to slice the array
    appropriately when start > 0.

    When applicable, move the start boundaries to the value provided by the user.
    """
    # obtain forecastable indexes boundaries, as values from the time index
    historical_forecasts_time_index, _, _, _ = _get_historical_forecasts_setup(
        model=model,
        series=series,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        series_idx=series_idx,
        forecast_horizon=forecast_horizon,
        start=start,
        start_format=start_format,
        stride=stride,
        overlap_end=overlap_end,
        retrain=False,
        train_length=None,
        val_length=0,
        show_warnings=show_warnings,
    )

    # re-adjust the slicing indexes to account for the lags
    (
        min_target_lag,
        max_target_lag,
        min_past_cov_lag,
        max_past_cov_lag,
        min_future_cov_lag,
        max_future_cov_lag,
        output_chunk_shift,
    ) = model.extreme_lags

    if _is_sklearn_like(model):
        # depending on SKLearnModel output strategy, prediction steps < output_chunk_length
        # might look further into the past
        shift_start = model.tabularizer.strategy.feature_lag_offset
    else:
        shift_start = 0

    # check for auto-regression, to extract additional covariates;
    # max_target_lag < 0 are local models which can predict for n (horizon) -> infinity (no auto-regression)
    if (
        max_target_lag >= 0
        and forecast_horizon > max_target_lag - output_chunk_shift + 1
    ):
        auto_reg_steps = max(
            forecast_horizon - (max_target_lag - output_chunk_shift + 1), 0
        )
    else:
        auto_reg_steps = 0

    # target lags are < 0
    hist_fct_tgt_start, hist_fct_tgt_end = historical_forecasts_time_index
    if min_target_lag is not None:
        hist_fct_tgt_start += (min_target_lag - shift_start) * freq

    # gap between forecast start time and end of historic target input
    max_target_history_lag = -1
    if _is_sklearn_like(model):
        target_lags = model.tabularizer.extreme_lags(TARGET)
        if target_lags is not None:
            max_target_history_lag = target_lags[-1]
    hist_fct_tgt_end += max_target_history_lag * freq

    # past covariate lags are < 0
    hist_fct_pc_start, hist_fct_pc_end = historical_forecasts_time_index
    if min_past_cov_lag is not None:
        hist_fct_pc_start += (min_past_cov_lag - shift_start) * freq
    if max_past_cov_lag is not None:
        hist_fct_pc_end += (max_past_cov_lag + auto_reg_steps) * freq

    # future lags can be anything
    hist_fct_fc_start, hist_fct_fc_end = historical_forecasts_time_index
    if min_future_cov_lag is not None:
        hist_fct_fc_start += (min_future_cov_lag - shift_start) * freq
    if max_future_cov_lag is not None:
        hist_fct_fc_end += (max_future_cov_lag + auto_reg_steps) * freq

    # convert actual integer index values (points) to positional index, make end bound inclusive
    if series.has_range_index:
        hist_fct_tgt_start = series.get_index_at_point(hist_fct_tgt_start)
        hist_fct_tgt_end = series.get_index_at_point(hist_fct_tgt_end) + 1
        if past_covariates is not None:
            hist_fct_pc_start = past_covariates.get_index_at_point(hist_fct_pc_start)
            hist_fct_pc_end = past_covariates.get_index_at_point(hist_fct_pc_end) + 1
        else:
            hist_fct_pc_start, hist_fct_pc_end = None, None
        if future_covariates is not None:
            hist_fct_fc_start = future_covariates.get_index_at_point(hist_fct_fc_start)
            hist_fct_fc_end = future_covariates.get_index_at_point(hist_fct_fc_end) + 1
        else:
            hist_fct_fc_start, hist_fct_fc_end = None, None

    return (
        historical_forecasts_time_index[0],
        historical_forecasts_time_index[1],
        hist_fct_tgt_start,
        hist_fct_tgt_end,
        hist_fct_pc_start,
        hist_fct_pc_end,
        hist_fct_fc_start,
        hist_fct_fc_end,
    )


def _check_optimizable_historical_forecasts_global_models(
    retrain: bool | int | Callable[..., bool],
) -> bool:
    """
    Historical forecast can be optimized only if `retrain=False`.
    """
    return (retrain is False) or (retrain == 0)


def _process_historical_forecast_input(
    model: ForecastingModel,
    series: Sequence[TimeSeries],
    past_covariates: Sequence[TimeSeries] | None = None,
    future_covariates: Sequence[TimeSeries] | None = None,
    forecast_horizon: int = 1,
) -> Sequence[TimeSeries] | Sequence[TimeSeries] | None | Sequence[TimeSeries] | None:
    if not model._fit_called:
        raise_log(
            ValueError("Model has not been fit yet."),
        )

    # manage covariates, usually handled by SKLearnModel.predict()
    if past_covariates is None and model.past_covariate_series is not None:
        past_covariates = [model.past_covariate_series] * len(series)
    if future_covariates is None and model.future_covariate_series is not None:
        future_covariates = [model.future_covariate_series] * len(series)

    if model.uses_static_covariates:
        model._verify_static_covariates(series[0].static_covariates)

    if model.encoders.encoding_available:
        past_covariates, future_covariates = model.generate_fit_predict_encodings(
            n=forecast_horizon,
            series=series,
            past_covariates=past_covariates,
            future_covariates=future_covariates,
        )
    return series, past_covariates, future_covariates


def _process_predict_start_points_bounds(
    series: Sequence[TimeSeries], bounds: ArrayLike, stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """Processes the historical forecastable time index bounds (earliest, and latest possible prediction
    start points).

    Parameters
    ----------
    bounds
        An array of shape (n series, 2), with the left and right prediction start point bounds per series.
    stride
        The number of time steps between two consecutive predictions.

    Returns
    -------
    (np.ndarray, np.ndarray)
        The adjusted bounds: the right bounds are adjusted to be a multiple of 'stride' ahead of the left bounds.
        The number of resulting predicted series per input series respecting stride and bounds.
    """
    bounds = bounds if isinstance(bounds, np.ndarray) else np.array(bounds)
    if not bounds.shape == (len(series), 2):
        raise_log(
            ValueError(
                "`bounds` must be an array like with shape `(n target series, 2)`, "
                "with the start and end bounds of each series"
            ),
        )
    # we might have some steps that are too long considering stride
    steps_too_long = (bounds[:, 1] - bounds[:, 0]) % stride
    bounds[:, 1] -= steps_too_long
    cum_lengths = np.cumsum(np.diff(bounds) // stride + 1)
    return bounds, cum_lengths


def _convert_data_transformers(
    data_transformers: dict[str, BaseDataTransformer | Pipeline] | None,
    copy: bool,
) -> dict[str, Pipeline]:
    if data_transformers is None:
        return dict()
    else:
        res = {}
        for key_, val_ in data_transformers.items():
            if not isinstance(val_, Pipeline):
                val_ = Pipeline(transformers=[val_])
            res[key_] = deepcopy(val_) if copy else val_
        return res


def _apply_data_transformers(
    series: Sequence[TimeSeries],
    pred_series: Sequence[TimeSeries] | None,
    past_covariates: Sequence[TimeSeries] | None,
    future_covariates: Sequence[TimeSeries] | None,
    data_transformers: dict[str, Pipeline],
    max_future_cov_lag: int | None,
    fit_transformers: bool,
) -> tuple[
    Sequence[TimeSeries],
    Sequence[TimeSeries] | None,
    Sequence[TimeSeries] | None,
    Sequence[TimeSeries] | None,
]:
    """Transform each series using the corresponding Pipeline.

    If the Pipeline is fittable and `fit_transformers=True`, the series are sliced to correspond to the information
    available at model training time.

    If the sequences contain more than one series, the series are expected to have the same time index (e.g. when
    running global historical forecasts with `apply_globally=True`). With this, we can avoid any look-ahead bias.
    """
    transformed_ts = []

    series_0 = get_single_series(series)
    freq = series_0.freq
    series_end = series_0.end_time()
    for ts_type, apply_fit, ts in zip(
        ["series", "series", "past_covariates", "future_covariates"],
        [True, False, True, True],
        [
            series,
            pred_series,
            past_covariates,
            future_covariates,
        ],  # mind the order, `pred_series` after `series`
    ):
        if ts is None or data_transformers.get(ts_type) is None:
            transformed_ts.append(ts)
        else:
            if fit_transformers and data_transformers[ts_type].fittable:
                # must slice the ts to distinguish accessible information from future information
                if ts_type == "past_covariates":
                    # information is known until the end of the target series
                    tmp_ts = [ts_.drop_after(series_end, keep_point=True) for ts_ in ts]
                elif ts_type == "future_covariates":
                    # information is known until `max_future_cov_lag` steps after the end of the target series;
                    # `max_future_cov_lag` is `None` if the model does not use future covariates
                    n_future_steps = (
                        0
                        if max_future_cov_lag is None
                        else max(0, max_future_cov_lag + 1)
                    )
                    tmp_ts = [
                        ts_.drop_after(
                            series_end + n_future_steps * freq,
                            keep_point=True,
                        )
                        for ts_ in ts
                    ]
                else:  # "series" and "pred_series"
                    # nothing to do, the target series is already sliced appropriately
                    tmp_ts = ts

                if apply_fit:
                    data_transformers[ts_type].fit(tmp_ts)
            # transforming the series
            transformed_ts.append(data_transformers[ts_type].transform(ts))
    return tuple(transformed_ts)


def _apply_inverse_data_transformers(
    series: TimeSeriesLike,
    forecasts: TimeSeriesLike | Sequence[Sequence[TimeSeries]],
    data_transformers: dict[str, Pipeline],
    series_idx: int | None = None,
    pass_insample: bool = True,
) -> TimeSeriesLike | Sequence[Sequence[TimeSeries]]:
    """
    If a preprocessing pipeline is registered under ``"series"`` and can be reversed, convert ``forecasts`` from
    preprocessed form back to the original one; if not, leave ``forecasts`` as they are.

    ``pass_insample`` (default ``True``): also hand the (already transformed) training target ``series`` to that
    reverse step, so a **short** forecast can be turned back correctly when the method needs recent history (as with
    :class:`~darts.dataprocessing.transformers.diff.Diff`). Set it to ``False`` when ``forecasts`` is a **full-length**
    series that already contains everything needed to invert (for example in-sample fitted values). Only the
    ``"series"`` pipeline is inverted; other keys in ``data_transformers`` are unchanged. Arguments line up with
    :meth:`~darts.dataprocessing.pipeline.Pipeline.inverse_transform`.
    """
    if "series" in data_transformers and data_transformers["series"].invertible:
        called_with_single_series = get_series_seq_type(series) == SeriesType.SINGLE
        if called_with_single_series:
            forecasts = [forecasts]
        forecasts = data_transformers["series"].inverse_transform(
            data=forecasts,
            series_idx=series_idx,
            insample=series if pass_insample else None,
        )
        return forecasts[0] if called_with_single_series else forecasts
    else:
        return forecasts


def _slice_intersect_series(
    series: Sequence[TimeSeries],
    past_covariates: Sequence[TimeSeries] | None,
    future_covariates: Sequence[TimeSeries] | None,
    sample_weight: str | Sequence[TimeSeries] | None,
) -> tuple[
    Sequence[TimeSeries],
    Sequence[TimeSeries] | None,
    Sequence[TimeSeries] | None,
    str | Sequence[TimeSeries] | None,
]:
    """Computes the slice intersection of all series sequences.

    Raises an error if the intersection is empty for any of the sequences.
    """
    series = slice_intersect(series)
    past_covariates = (
        slice_intersect(past_covariates) if past_covariates is not None else None
    )
    future_covariates = (
        slice_intersect(future_covariates) if future_covariates is not None else None
    )
    if not isinstance(sample_weight, str):
        sample_weight = (
            slice_intersect(sample_weight) if sample_weight is not None else None
        )

    for s_, name in zip(
        [series, past_covariates, future_covariates, sample_weight],
        ["series", "past_covariates", "future_covariates", "sample_weight"],
    ):
        if s_ is not None and not isinstance(s_, str) and len(s_[0]) == 0:
            raise_log(
                ValueError(
                    f"The slice intersection of the `{name}` is empty. "
                    f"Cannot apply historical forecasts globally."
                ),
            )
    return series, past_covariates, future_covariates, sample_weight


def _pack_series_in_list(
    series: T, past_covariates: T, future_covariates: T, sample_weight: T
) -> tuple[
    T | list[T],
    T | list[T],
    T | list[T],
    T | list[T],
]:
    """Packs each provided input into a list (or str in case of sample weight)."""
    series = [series]
    past_covariates = [past_covariates] if past_covariates else None
    future_covariates = [future_covariates] if future_covariates else None
    if isinstance(sample_weight, str):
        sample_weight = sample_weight
    else:
        sample_weight = [sample_weight] if sample_weight else None
    return series, past_covariates, future_covariates, sample_weight


def _process_historical_forecast_for_backtest(
    series: TimeSeriesLike,
    historical_forecasts: TimeSeries
    | Sequence[TimeSeries]
    | Sequence[Sequence[TimeSeries]],
    last_points_only: bool,
) -> tuple[Sequence[TimeSeries], Sequence[Sequence[TimeSeries]]]:
    """Checks that the `historical_forecasts` have the correct format based on the input `series` and
    `last_points_only`. If all checks have passed, it converts `series` and `historical_forecasts` format into a
    multiple series case with `last_points_only=False`.
    """
    # remember input series type
    series_seq_type = get_series_seq_type(series)
    series = series2seq(series)

    # check that `historical_forecasts` have correct type
    expected_seq_type = None
    forecast_seq_type = get_series_seq_type(historical_forecasts)
    if last_points_only and not series_seq_type == forecast_seq_type:
        # lpo=True -> fc sequence type must be the same
        expected_seq_type = series_seq_type
    elif not last_points_only and forecast_seq_type != series_seq_type + 1:
        # lpo=False -> fc sequence type must be one order higher
        expected_seq_type = series_seq_type + 1

    if expected_seq_type is not None:
        raise_log(
            ValueError(
                f"Expected `historical_forecasts` of type {expected_seq_type} "
                f"with `last_points_only={last_points_only}` and `series` of type "
                f"{series_seq_type}. However, received `historical_forecasts` of type "
                f"{forecast_seq_type}. Make sure to pass the same `last_points_only` "
                f"value that was used to generate the historical forecasts."
            ),
        )

    # we must wrap each fc in a list if `last_points_only=True`
    nested = last_points_only and forecast_seq_type == SeriesType.SEQ
    historical_forecasts = series2seq(
        historical_forecasts, seq_type_out=SeriesType.SEQ_SEQ, nested=nested
    )

    # check that the number of series-specific forecasts corresponds to the
    # number of series in `series`
    if len(series) != len(historical_forecasts):
        error_msg = (
            f"Mismatch between the number of series-specific `historical_forecasts` "
            f"(n={len(historical_forecasts)}) and the number of  `TimeSeries` in `series` "
            f"(n={len(series)}). For `last_points_only={last_points_only}`, expected "
        )
        expected_seq_type = series_seq_type if last_points_only else series_seq_type + 1
        if expected_seq_type == SeriesType.SINGLE:
            error_msg += f"a single `historical_forecasts` of type {expected_seq_type}."
        else:
            error_msg += f"`historical_forecasts` of type {expected_seq_type} with length n={len(series)}."
        raise_log(
            ValueError(error_msg),
        )
    return series, historical_forecasts


def _extend_series_for_overlap_end(
    series: Sequence[TimeSeries],
    historical_forecasts: Sequence[Sequence[TimeSeries]],
):
    """Extends each target `series` to the end of the last historical forecast for that series.
    Fills the values all missing dates with `np.nan`.

    Assumes the input meets the multiple `series` case with `last_points_only=False` (e.g. the output of
    `darts.utils.historical_forecasts.utils_process_historical_forecast_for_backtest()`).

    Notes
    -----
    Most forecasts do not end after their target series. We therefore compare end times first and only call the
    more expensive `n_steps_between()` / `append_values()` when an extension is needed. If nothing needs extending,
    the original `series` sequence is returned as-is.
    """
    series_extended = None
    for i, (series_, hfcs_) in enumerate(zip(series, historical_forecasts)):
        fc_end = hfcs_[-1].end_time()
        series_end = series_.end_time()
        # cheap rejection of the common case before n_steps_between()
        if fc_end <= series_end:
            if series_extended is not None:
                series_extended.append(series_)
            continue

        missing_steps = n_steps_between(fc_end, series_end, freq=series_.freq)
        if series_extended is None:
            # defer list allocation until at least one series must be extended
            series_extended = list(series[:i])
        series_extended.append(
            series_.append_values(np.full((missing_steps,) + series_.shape[1:], np.nan))
        )
    return series if series_extended is None else series_extended


def _is_sklearn_like(model: object) -> TypeGuard[SKLearnModel]:
    from darts.models.forecasting.sklearn_model import SKLearnModel

    return isinstance(model, SKLearnModel)


def _is_local_model(model: object) -> bool:
    from darts.models.forecasting.forecasting_model import LocalForecastingModel

    return isinstance(model, LocalForecastingModel)


def _supports_nan_masking(model: object) -> bool:
    """Whether historical forecasts mask NaN forecast points for `model`.

    Local models (and ensembles of local models) implement their own NaN handling (e.g. filling
    missing values or propagating NaN), so their behavior is left unchanged.
    """
    if _is_local_model(model):
        return False
    return getattr(model, "is_global_ensemble", True) is not False


def _has_nan(series: TimeSeries | Sequence[TimeSeries] | None) -> bool:
    """Whether `series` (or any series in a sequence of series) contains NaN values."""
    if series is None:
        return False
    if isinstance(series, TimeSeries):
        series = [series]
    return any(
        bool(np.isnan(series_.all_values(copy=False)).any()) for series_ in series
    )


def _time_index_to_positions(series: TimeSeries, times: Sequence) -> np.ndarray:
    """Map `times` to positions in `series`' time index (positions can be out of bounds)."""
    origin = series.start_time()
    freq = series.freq
    if isinstance(origin, int | np.integer):
        origin, freq = int(origin), int(freq)
        return np.array(
            [n_steps_between(end=int(t), start=origin, freq=freq) for t in times],
            dtype=np.int64,
        )
    return np.array(
        [n_steps_between(end=t, start=origin, freq=freq) for t in times],
        dtype=np.int64,
    )


class _NanWindowChecker:
    """Helper to check for NaN values in time windows of a `TimeSeries`."""

    def __init__(self, series: TimeSeries):
        self.series = series
        values = series.all_values(copy=False)
        nan_per_step = np.isnan(values).any(axis=tuple(range(1, values.ndim)))
        self.cumsum = np.concatenate(([0], np.cumsum(nan_per_step, dtype=np.int64)))

    def window_has_nan(
        self,
        times: Sequence,
        lag_start: int | None,
        lag_end: int | None,
    ) -> np.ndarray:
        """For each time in `times`, whether the window `[time + lag_start * freq, time + lag_end * freq]`
        contains any NaN. Windows are clipped to the time range of the series."""
        n_times = len(times)
        if lag_start is None or lag_end is None or lag_start > lag_end or n_times == 0:
            return np.zeros(n_times, dtype=bool)
        n_steps = len(self.series)
        positions = _time_index_to_positions(self.series, times)
        starts = positions + lag_start
        ends = positions + lag_end
        lo = np.clip(starts, 0, n_steps)
        hi = np.clip(ends + 1, 0, n_steps)
        counts = self.cumsum[hi] - self.cumsum[lo]
        valid = (starts <= ends) & (ends >= 0) & (starts < n_steps)
        return valid & (counts > 0)

    def range_has_nan(self, start_time, end_time) -> bool:
        """Whether the series contains any NaN between `start_time` and `end_time` (inclusive)."""
        positions = _time_index_to_positions(self.series, [start_time, end_time])
        lo = max(int(positions[0]), 0)
        hi = min(int(positions[1]), len(self.series) - 1)
        if lo > hi:
            return False
        return bool(self.cumsum[hi + 1] - self.cumsum[lo] > 0)


def _get_nan_checker(
    cache: dict,
    key: tuple,
    series: TimeSeries | None,
) -> _NanWindowChecker | None:
    """Return a (cached) `_NanWindowChecker` for `series`."""
    if series is None:
        return None
    cached = cache.get(key)
    if cached is not None and cached[0] is series:
        return cached[1]
    checker = _NanWindowChecker(series)
    cache[key] = (series, checker)
    return checker


def _get_nan_input_lag_windows(
    model: ForecastingModel,
    forecast_horizon: int,
) -> tuple[
    tuple[int, int] | None,
    tuple[int, int] | None,
    tuple[int, int] | None,
]:
    """Return the `(min, max)` prediction input lags (relative to the prediction start) for target, past
    covariates, and future covariates. A window is `None` if the model does not use that input."""
    (
        min_t,
        max_t,
        min_pc,
        max_pc,
        min_fc,
        max_fc,
        shift,
    ) = model.extreme_lags

    lag_offset = 0
    max_t_history = -1
    if _is_sklearn_like(model):
        # sklearn lags are relative to the output chunk start for the single-model strategy
        lag_offset = model.tabularizer.strategy.feature_lag_offset
        target_lags = model.tabularizer.extreme_lags(TARGET)
        if target_lags is not None:
            max_t_history = target_lags[-1]

    # extra auto-regressive steps when the horizon exceeds the output chunk
    auto_reg_steps = 0
    if max_t is not None and max_t >= 0:
        output_length = max_t - shift + 1
        if forecast_horizon > output_length:
            auto_reg_steps = forecast_horizon - output_length

    target_window = (min_t - lag_offset, max_t_history) if min_t is not None else None
    past_cov_window = (
        (min_pc - lag_offset, max_pc + auto_reg_steps)
        if min_pc is not None and max_pc is not None
        else None
    )
    future_cov_window = None
    if min_fc is not None and max_fc is not None:
        future_cov_window = (min_fc - lag_offset, max_fc + auto_reg_steps)
    return target_window, past_cov_window, future_cov_window


def _tail_window_has_nan(
    series: TimeSeries,
    lag_start: int | None,
    lag_end: int | None,
) -> bool:
    """Whether the trailing window of `series` relative to the prediction start (one step after the series
    end) contains any NaN."""
    if lag_start is None or lag_end is None or lag_start > lag_end:
        return False
    n_steps = len(series)
    # the prediction start (anchor) is one step after the end of `series`: anchor + lag = n_steps + lag
    lo = max(n_steps + lag_start, 0)
    hi = min(n_steps + lag_end, n_steps - 1)
    if lo > hi:
        return False
    values = series.all_values(copy=False)
    return bool(np.isnan(values[lo : hi + 1]).any())


def _prediction_inputs_have_nan(
    model: ForecastingModel,
    pred_series: TimeSeries,
    forecast_horizon: int,
    past_covariates: TimeSeries | None = None,
    future_covariates: TimeSeries | None = None,
    past_cov_checker: _NanWindowChecker | None = None,
    future_cov_checker: _NanWindowChecker | None = None,
) -> bool:
    """Whether the inputs required to forecast the next steps after `pred_series` contain NaN values."""
    target_window, past_window, future_window = _get_nan_input_lag_windows(
        model, forecast_horizon
    )
    if target_window is not None and _tail_window_has_nan(pred_series, *target_window):
        return True
    anchor_time = pred_series.end_time() + pred_series.freq
    if past_window is not None and past_covariates is not None:
        checker = past_cov_checker or _NanWindowChecker(past_covariates)
        if checker.window_has_nan([anchor_time], *past_window)[0]:
            return True
    if future_window is not None and future_covariates is not None:
        checker = future_cov_checker or _NanWindowChecker(future_covariates)
        if checker.window_has_nan([anchor_time], *future_window)[0]:
            return True
    return False


def _training_inputs_have_nan(
    model: ForecastingModel,
    train_series: TimeSeries,
    val_series: TimeSeries | None = None,
    past_covariates: TimeSeries | None = None,
    future_covariates: TimeSeries | None = None,
    past_cov_checker: _NanWindowChecker | None = None,
    future_cov_checker: _NanWindowChecker | None = None,
) -> bool:
    """Whether the inputs required to train/fit the model on `train_series` (and optional validation
    series) contain NaN values."""
    _, _, min_pc, _, min_fc, max_fc, _ = model.extreme_lags
    if _has_nan(train_series):
        return True
    if val_series is not None and len(val_series) and _has_nan(val_series):
        return True
    if (min_pc is None or past_covariates is None) and (
        min_fc is None or future_covariates is None
    ):
        return False
    train_start = train_series.start_time()
    train_end = train_series.end_time()
    if val_series is not None and len(val_series) and val_series.end_time() > train_end:
        train_end = val_series.end_time()
    if (
        min_pc is not None
        and past_covariates is not None
        and past_cov_checker is not None
    ):
        if past_cov_checker.range_has_nan(train_start, train_end):
            return True
    if (
        min_fc is not None
        and future_covariates is not None
        and future_cov_checker is not None
    ):
        if future_cov_checker.range_has_nan(
            train_start, train_end + max(max_fc or 0, 0) * train_series.freq
        ):
            return True
    return False


def _build_nan_forecast(
    model: ForecastingModel,
    input_series: TimeSeries,
    forecast_horizon: int,
    num_samples: int,
    predict_likelihood_parameters: bool,
) -> TimeSeries:
    """Build a forecast filled with NaN matching the layout of a regular model forecast."""
    if predict_likelihood_parameters:
        components = model.likelihood.component_names(series=input_series)
        static_covariates = None
        hierarchy = None
    else:
        components = input_series.columns
        static_covariates = input_series.static_covariates
        hierarchy = input_series.hierarchy
    values_shape = (forecast_horizon, len(components))
    if num_samples > 1:
        values_shape += (num_samples,)
    pred_start = (
        input_series.end_time() + (1 + model.output_chunk_shift) * input_series.freq
    )
    time_index = generate_index(
        start=pred_start,
        freq=input_series.freq,
        length=forecast_horizon,
        name=input_series._time_index.name,
    )
    return TimeSeries(
        times=time_index,
        values=np.full(values_shape, np.nan),
        components=components,
        static_covariates=static_covariates,
        hierarchy=hierarchy,
        metadata=input_series.metadata,
        copy=False,
    )
