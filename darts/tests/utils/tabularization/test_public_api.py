import numpy as np
import pandas as pd
import pytest

from darts.utils.data.tabularization import (
    ForecastConfig,
    LaggedData,
    create_lagged_data,
    create_lagged_prediction_data,
    create_lagged_training_data,
)
from darts.utils.timeseries_generation import linear_timeseries


def make_series(length: int = 30):
    target = linear_timeseries(length=length)
    past = linear_timeseries(start_value=1, length=length, column_name="past")
    future = linear_timeseries(start_value=2, length=length, column_name="future")
    return target, past, future


def test_create_lagged_data_returns_lagged_data():
    target, _, _ = make_series()
    config = ForecastConfig(lags=3, output_chunk_length=4, use_static_covariates=False)

    data = create_lagged_data(config, series=target)

    assert isinstance(data, LaggedData)
    assert isinstance(data.X, np.ndarray)
    assert isinstance(data.y, np.ndarray)
    assert len(data.times) == 1
    assert data.sample_weights is None
    np.testing.assert_array_equal(data.X[0, :, 0], target.values()[:3, 0])


def test_create_lagged_training_data_wrapper():
    target, past, future = make_series()
    config = ForecastConfig(
        lags=2,
        lags_past_covariates=2,
        lags_future_covariates=(1, 1),
        output_chunk_length=3,
        use_static_covariates=False,
    )

    data = create_lagged_training_data(
        config,
        series=target,
        past_covariates=past,
        future_covariates=future,
    )

    assert isinstance(data, LaggedData)
    assert data.X.shape[0] == len(data.y) == len(data.times[0])


def test_create_lagged_prediction_data_wrapper():
    target, _, _ = make_series()
    config = ForecastConfig(lags=2, use_static_covariates=False)

    data = create_lagged_prediction_data(config, series=target)

    assert isinstance(data, LaggedData)
    assert data.y is None
    assert len(data.times) == 1


def test_create_lagged_component_names_wrapper():
    target, past, future = make_series()
    config = ForecastConfig(
        lags=2,
        lags_past_covariates=2,
        lags_future_covariates=(1, 1),
        output_chunk_length=3,
        use_static_covariates=False,
    )
    config.fit(
        series=target,
        past_covariates=past,
        future_covariates=future,
    )
    feature_names, label_names = config.feature_names, config.label_names

    assert len(feature_names) == 2 + 2 + 2
    assert label_names == [f"{target.components[0]}_target_hrz{i}" for i in range(3)]


def test_component_specific_and_sequence_outputs():
    target = linear_timeseries(length=20).stack(
        linear_timeseries(length=20, start_value=10)
    )
    config = ForecastConfig(
        lags={
            target.components[0]: [-2, -1],
            target.components[1]: [-3],
        },
        output_chunk_length=2,
        use_static_covariates=False,
    )

    data = create_lagged_data(
        config,
        series=target,
        concatenate=False,
    )

    assert isinstance(data.X, list)
    assert len(data.X) == 1
    assert data.X[0].shape[1] == 3

    with pytest.raises(ValueError, match="have not been resolved yet"):
        config.resolved_per_component("target")


@pytest.mark.parametrize(
    "lags",
    [
        {"a": [-2], "b": [-1], "c": [-1]},
        {"c": [-1], "b": [-1], "a": [-2]},
        {"default_lags": [-1], "a": [-2]},
        {"a": [-2], "default_lags": [-1]},
    ],
)
def test_component_lags_are_matched_by_name(lags):
    target = (
        linear_timeseries(length=10, column_name="a")
        .stack(linear_timeseries(length=10, start_value=10, column_name="b"))
        .stack(linear_timeseries(length=10, start_value=20, column_name="c"))
    )

    data = create_lagged_prediction_data(
        ForecastConfig(lags=lags, use_static_covariates=False),
        series=target,
    )

    values = target.values()
    expected = np.stack([values[:-1, 0], values[1:, 1], values[1:, 2]], axis=1)
    np.testing.assert_array_equal(data.X[:, :, 0], expected)


@pytest.mark.parametrize("output_chunk_shift", [0, 1, 2])
def test_future_lags_are_relative_to_the_first_predicted_step(output_chunk_shift):
    target = linear_timeseries(start_value=0, end_value=29, length=30)
    future = linear_timeseries(start_value=100, end_value=129, length=30)
    config = ForecastConfig(
        lags=[-1],
        lags_future_covariates=[2],
        output_chunk_length=1,
        output_chunk_shift=output_chunk_shift,
        use_static_covariates=False,
    )

    train = create_lagged_training_data(config, series=target, future_covariates=future)
    X, y = train.X[:, :, 0], train.y[:, 0, 0]
    np.testing.assert_array_equal(X[:, 0], y - 1 - output_chunk_shift)
    np.testing.assert_array_equal(X[:, 1], 100 + y + 2)

    pred = create_lagged_prediction_data(
        config, series=target, future_covariates=future
    )
    Xp = pred.X[:, :, 0]
    np.testing.assert_array_equal(Xp[:, 1], 100 + Xp[:, 0] + 1 + output_chunk_shift + 2)


@pytest.mark.parametrize(
    "helper",
    [
        create_lagged_data,
        create_lagged_training_data,
        create_lagged_prediction_data,
    ],
)
def test_public_helpers_do_not_modify_the_config(helper):
    target = linear_timeseries(length=20, column_name="a").stack(
        linear_timeseries(length=20, start_value=10, column_name="b")
    )
    config = ForecastConfig(lags={"a": [-2, -1], "b": [-3]}, output_chunk_length=2)

    if helper is create_lagged_prediction_data:
        helper(config, series=target)
    else:
        helper(config, series=target)

    assert not config.is_fitted

    config.fit(series=target)
    expected = list(config.resolved_per_component("target").items())
    reordered = target[["b", "a"]]
    if helper is create_lagged_prediction_data:
        helper(config, series=reordered)
    else:
        helper(config, series=reordered)
    assert list(config.resolved_per_component("target").items()) == expected

    bad = target["a"]
    with pytest.raises(ValueError, match="not present in the series"):
        if helper is create_lagged_prediction_data:
            helper(config, series=bad)
        else:
            helper(config, series=bad)
    assert list(config.resolved_per_component("target").items()) == expected


def test_static_covariates_in_features():
    target, _, _ = make_series()
    target = target.with_static_covariates(
        pd.DataFrame({"sc": [5.0]}, index=target.columns)
    )
    config = ForecastConfig(lags=2, output_chunk_length=2, use_static_covariates=True)

    data = create_lagged_data(config, series=target)

    assert isinstance(data, LaggedData)
    assert config.fit(series=target).static_covariates_shape == (1, 1)
    fitted = ForecastConfig(lags=2, output_chunk_length=2, use_static_covariates=True)
    fitted.fit(series=target)
    assert fitted.static_covariates_shape == (1, 1)
    assert np.all(data.X[:, -1, 0] == 5.0)
