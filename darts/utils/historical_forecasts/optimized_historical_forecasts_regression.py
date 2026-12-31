"""
Optimized Historical Forecasts for SKLearnModel
-----------------------------------------------
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from darts import TimeSeries
from darts.typing import TimeSeriesLike, TimeStamp
from darts.utils import _build_tqdm_iterator
from darts.utils.data.tabularization.utils import TARGET
from darts.utils.historical_forecasts.utils import _get_historical_forecast_boundaries
from darts.utils.timeseries_generation import _repeat_static_covariates
from darts.utils.utils import generate_index

if TYPE_CHECKING:
    from darts.models.forecasting.sklearn_model import SKLearnModel


def _optimized_historical_forecasts_regression(
    model: SKLearnModel,
    series: Sequence[TimeSeries],
    past_covariates: Sequence[TimeSeries] | None = None,
    future_covariates: Sequence[TimeSeries] | None = None,
    num_samples: int = 1,
    start: TimeStamp | float | Literal["end"] | None = None,
    start_format: Literal["position", "value"] = "value",
    forecast_horizon: int = 1,
    stride: int = 1,
    overlap_end: bool = False,
    show_warnings: bool = True,
    verbose: bool = False,
    predict_likelihood_parameters: bool = False,
    random_state: int | None = None,
    predict_kwargs: dict[str, Any] | None = None,
    last_points_only: bool = False,
) -> TimeSeriesLike | Sequence[Sequence[TimeSeries]]:
    """
    Optimized historical forecasts for SKLearnModel.

    Rely on _check_optimizable_historical_forecasts() to check that the assumptions are verified.

    The data_transformers are applied in historical_forecasts (input and predictions)
    """
    # invoke base model predict for sanity checks
    predict_kwargs = predict_kwargs or {}
    base_cls = [
        cls for cls in model.__class__.__mro__ if cls.__name__ == "SKLearnModel"
    ][0]
    super_predict_params = inspect.signature(super(base_cls, model).predict).parameters
    super(base_cls, model).predict(
        n=forecast_horizon,
        series=series,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        num_samples=num_samples,
        predict_likelihood_parameters=predict_likelihood_parameters,
        show_warnings=show_warnings,
        **{k: v for k, v in predict_kwargs.items() if k in super_predict_params},
    )

    multi_models = model.multi_models
    output_chunk_length = model.output_chunk_length
    output_chunk_shift = model.output_chunk_shift
    tabularizer = model.tabularizer

    # get target lags and X positions for auto-regression
    target_lags_obj = tabularizer.lags_for(TARGET)
    if target_lags_obj is not None:
        min_lag, max_lag = target_lags_obj.extreme_lags
        target_lags = list(target_lags_obj.fitted_component_lags.values())

        # map which target component lag belongs to which position in X
        counter = 0
        target_lag_positions = [[] for _ in range(len(target_lags))]
        for lag in range(min_lag, max_lag + 1):
            for comp_idx, comp_lags in enumerate(target_lags):
                if lag in comp_lags:
                    target_lag_positions[comp_idx].append(counter)
                    counter += 1
        target_lag_gap = -max_lag - 1
    else:
        target_lags = []
        target_lag_positions = []
        target_lag_gap = 0

    # determine the forecast scenario
    n_extra_steps = max(forecast_horizon - output_chunk_length - output_chunk_shift, 0)
    is_auto_regression = n_extra_steps > 0

    # auto-regression may need target rows after `hist_fct_tgt_end`; if the target max(lag) is before -1,
    # some of those rows must stay observed instead of NaN so lagged features still see real values.
    n_trailing_observed = min(n_extra_steps, target_lag_gap)
    n_trailing_nan = n_extra_steps - n_trailing_observed

    # how many steps the model predicts in a single forecast
    n_output_steps = tabularizer.strategy.pred_dim
    # how many steps the predicted step is ahead of the target end time (ignoring output_chunk_shift)
    output_step_adjust = tabularizer.strategy.feature_lag_offset

    if multi_models:
        # stride can be applied directly before `predict()`
        stride_tabularization = stride
    else:
        # stride can only be applied directly with auto-regression since `forecast_horizon` is
        # generated through multiple forecast iterations.
        # without auto-regression, we apply a trick for efficiency: all rows will be kept since the
        # final forecast is composed of forecasts from previous rows (single model must step back to
        # produce all forecasts for `1 < horizon < output_chunk_length`)
        stride_tabularization = stride if is_auto_regression else 1

    predict_kwargs = predict_kwargs or {}
    forecasts_list = []
    iterator = _build_tqdm_iterator(
        series, verbose, total=len(series), desc="historical forecasts"
    )
    for idx, series_ in enumerate(iterator):
        past_covariates_ = past_covariates[idx] if past_covariates is not None else None
        future_covariates_ = (
            future_covariates[idx] if future_covariates is not None else None
        )
        freq = series_.freq
        forecast_components = (
            model.likelihood.component_names(series=series_)
            if predict_likelihood_parameters
            else series_.columns
        )

        # obtain forecastable indexes boundaries, adjust target & covariates boundaries accordingly
        (
            hist_fct_start,
            hist_fct_end,
            hist_fct_tgt_start,
            hist_fct_tgt_end,
            hist_fct_pc_start,
            hist_fct_pc_end,
            hist_fct_fc_start,
            hist_fct_fc_end,
        ) = _get_historical_forecast_boundaries(
            model=model,
            series=series_,
            series_idx=idx,
            past_covariates=past_covariates_,
            future_covariates=future_covariates_,
            start=start,
            start_format=start_format,
            forecast_horizon=forecast_horizon,
            overlap_end=overlap_end,
            stride=stride,
            freq=freq,
            show_warnings=show_warnings,
        )

        if target_lags or model.uses_static_covariates:
            if n_trailing_observed:
                hist_fct_tgt_end += n_trailing_observed * freq
            series_adjusted = series_[hist_fct_tgt_start:hist_fct_tgt_end]
            if n_trailing_nan:
                series_adjusted = series_adjusted.append_values(
                    np.full((n_trailing_nan, series_.n_components), np.nan)
                )
        else:
            series_adjusted = series_

        # extract lagged features;
        # X shape: (n_forecasts, n_lagged_features, n_samples = 1)
        data = tabularizer.create_lagged_data(
            series=series_adjusted,
            past_covariates=(
                None
                if past_covariates_ is None
                else past_covariates_[hist_fct_pc_start:hist_fct_pc_end]
            ),
            future_covariates=(
                None
                if future_covariates_ is None
                else future_covariates_[hist_fct_fc_start:hist_fct_fc_end]
            ),
            max_samples_per_ts=None,
            check_inputs=True,
            is_training=False,
            use_moving_windows=True,
            concatenate=False,
            show_warnings=False,
        )

        # -> (n_forecasts, n_lags)
        X = data.features[0].take_sample(0)

        # get forecast iterations and their forecast end times
        if not is_auto_regression:
            # all steps can be predicted in a single forecast iteration
            forecast_iterator = [output_chunk_length + output_chunk_shift]
        else:
            # multiple autoregressive forecast iterations with a roll size of `n_output_steps`
            forecast_iterator = range(
                n_output_steps + output_chunk_shift,
                forecast_horizon + n_output_steps,
                n_output_steps,
            )

        # generate forecasts
        predictions = None
        for pred_idx, t_pred in enumerate(forecast_iterator):
            if pred_idx == 0 or t_pred <= forecast_horizon:
                # the main forecast iterations ending at a round multiple of output_chunk_length;
                # take only forecast_horizon points in case forecast_horizon < output_chunk_length
                roll_shift = 0
                take_forecast_indices = slice(None, forecast_horizon)
            else:
                # the last autoregressive forecast iteration when forecast_horizon is not a round
                # multiple of output_chunk_length; requires shifting back into the past
                roll_shift = (
                    n_output_steps
                    - (forecast_horizon - output_chunk_shift) % output_chunk_length
                )
                take_forecast_indices = slice(roll_shift, None)

            # get current iteration's lagged features
            # -> (n_forecasts, n_lags)
            start_idx = pred_idx * n_output_steps - roll_shift
            end_idx = min(-(forecast_horizon - t_pred), 0) or None
            current_X = X.rows(slice(start_idx, end_idx, stride_tabularization))

            # generate `num_samples` examples for probabilistic predictions
            # -> (n_forecasts * n_samples, n_lags)
            current_X = current_X.repeat(num_samples)

            if pred_idx > 0:
                # auto-regression requires updating current X with previous predictions;
                # determine what lags the previous forecasts correspond for the current iteration
                forecast_length = predictions.shape[1]
                # lag = (
                #     step
                #     - forecast_length  # shift back into past
                #     + output_step_adjust  # adjust for multi_models
                #     + roll_shift  # adjust for non-round-multiple auto-regression
                # )
                forecasted_lags = {
                    step - forecast_length + output_step_adjust + roll_shift: step
                    for step in range(forecast_length)
                }

                # find matches between forecasted components and component-specific lags of the
                # future iteration
                for comp_idx, comp_lags in enumerate(target_lags):
                    update_x_indices = []
                    take_y_indices = []
                    for lag_idx, lag in enumerate(comp_lags):
                        y_pos = forecasted_lags.get(lag, None)
                        if y_pos is not None:
                            update_x_indices.append(
                                target_lag_positions[comp_idx][lag_idx]
                            )
                            take_y_indices.append(y_pos)

                    # update X with matched predictions (move around axes for correct reshaping
                    # of samples)
                    current_X.set_columns(
                        update_x_indices,
                        np.moveaxis(
                            predictions[:, take_y_indices, comp_idx], 1, -1
                        ).reshape(len(current_X), -1),
                    )

            # forecast shape: (n_forecasts * num_samples, n_output_steps, n_components),
            forecast = model._predict(
                x=current_X,
                num_samples=num_samples,
                predict_likelihood_parameters=predict_likelihood_parameters,
                **predict_kwargs,
            )

            # reshape to separate forecasts and samples
            # -> (n_forecasts, n_output_steps, n_components, n_samples)
            forecast = np.moveaxis(
                forecast.reshape(
                    len(current_X) // num_samples,
                    num_samples,
                    n_output_steps,
                    -1,
                ),
                1,
                -1,
            )

            if not multi_models and not is_auto_regression:
                # forecast horizon can include multiple forecasts (of consecutive rows) -> apply
                # sliding window -> (n_forecasts, 1, 1, forecast_horizon, n_components, n_samples)
                forecast = sliding_window_view(
                    forecast[:, 0],
                    (forecast_horizon, len(forecast_components), num_samples),
                )

                # remove the last windows, apply stride and extract horizon
                # -> (n_forecasts, forecast_horizon, n_components, n_samples)
                last_window = min(forecast_horizon - output_chunk_length, 0) or None
                forecast = forecast[:last_window:stride, 0, 0, :forecast_horizon, :, :]

            # -> (n_forecasts, forecast_horizon, n_components, n_samples)
            forecast = forecast[:, take_forecast_indices]
            if predictions is None:
                predictions = forecast
            else:
                predictions = np.concatenate([predictions, forecast], axis=1)

        forecast_static_covariates = series_.static_covariates
        forecast_hierarchy = series_.hierarchy
        if predict_likelihood_parameters:
            forecast_static_covariates = _repeat_static_covariates(
                forecast_static_covariates,
                n_repeats=model.likelihood.num_parameters_per_component,
            )
            forecast_hierarchy = None

        if last_points_only:
            # a single TimeSeries with only the last points of each forecast
            # -> TimeSeries with shape: (n_forecasts, n_components, n_samples)
            new_times = generate_index(
                start=hist_fct_start
                + (forecast_horizon + output_chunk_shift - 1) * freq,
                length=predictions.shape[0],
                freq=freq * stride,
                name=series_._time_index.name,
            )
            forecasts = TimeSeries(
                times=new_times,
                values=predictions[:, -1],
                components=forecast_components,
                static_covariates=forecast_static_covariates,
                hierarchy=forecast_hierarchy,
                metadata=series_.metadata,
                copy=False,
            )
        else:
            # a list of TimeSeries with the complete forecasts
            # -> list[TimeSeries] each with shape: (forecast_horizon, n_components, n_samples)
            forecasts = []
            new_times = generate_index(
                start=hist_fct_start + output_chunk_shift * series_.freq,
                length=forecast_horizon + (predictions.shape[0] - 1) * stride,
                freq=freq,
                name=series_._time_index.name,
            )
            for idx_ftc, step_fct in enumerate(
                range(0, forecast.shape[0] * stride, stride)
            ):
                ts = TimeSeries(
                    times=new_times[step_fct : step_fct + forecast_horizon],
                    values=predictions[idx_ftc],
                    components=forecast_components,
                    static_covariates=forecast_static_covariates,
                    hierarchy=forecast_hierarchy,
                    metadata=series_.metadata,
                    copy=False,
                )
                forecasts.append(ts)

        forecasts_list.append(forecasts)
    return forecasts_list
