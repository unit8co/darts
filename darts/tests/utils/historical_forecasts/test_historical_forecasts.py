import logging
import math
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MaxAbsScaler

import darts
import darts.metrics as metrics
from darts import TimeSeries, concatenate, slice_intersect
from darts.dataprocessing.pipeline import Pipeline
from darts.dataprocessing.transformers import (
    FittableDataTransformer,
    InvertibleDataTransformer,
    Scaler,
)
from darts.datasets import AirPassengersDataset
from darts.models import (
    ARIMA,
    AutoARIMA,
    CatBoostModel,
    ConformalNaiveModel,
    LightGBMModel,
    LinearRegressionModel,
    MultivariateModel,
    NaiveDrift,
    NaiveSeasonal,
    Prophet,
    XGBModel,
)
from darts.models.forecasting.forecasting_model import (
    GlobalForecastingModel,
    LocalForecastingModel,
)
from darts.tests.conftest import (
    CB_AVAILABLE,
    LGBM_AVAILABLE,
    PROPHET_AVAILABLE,
    SF_AVAILABLE,
    TORCH_AVAILABLE,
    XGB_AVAILABLE,
    tfm_kwargs,
)
from darts.tests.parametrize_helpers import param_product
from darts.utils import n_steps_between
from darts.utils import timeseries_generation as tg
from darts.utils.likelihood_models.base import (
    likelihood_component_names,
    quantile_names,
)
from darts.utils.ts_utils import SeriesType, get_series_seq_type, series2seq

if TORCH_AVAILABLE:
    import torch

    from darts.models import (
        BlockRNNModel,
        GlobalNaiveAggregate,
        GlobalNaiveDrift,
        GlobalNaiveSeasonal,
        NBEATSModel,
        NLinearModel,
        RNNModel,
        TCNModel,
        TFTModel,
        TiDEModel,
        TransformerModel,
        TSMixerModel,
    )
    from darts.utils.likelihood_models.torch import (
        GaussianLikelihood,
        QuantileRegression,
    )

models = [LinearRegressionModel, NaiveDrift]
models_reg_no_cov_cls_kwargs = [
    (LinearRegressionModel, {"lags": 8}, {}, (8, 1)),
    # output_chunk_length only
    (LinearRegressionModel, {"lags": 5, "output_chunk_length": 2}, {}, (5, 2)),
    # output_chunk_shift only
    (LinearRegressionModel, {"lags": 5, "output_chunk_shift": 1}, {}, (5, 2)),
    # output_chunk_shift + output_chunk_length only
    (
        LinearRegressionModel,
        {"lags": 5, "output_chunk_shift": 1, "output_chunk_length": 2},
        {},
        (5, 3),
    ),
    (LinearRegressionModel, {"lags": [-5]}, {}, (5, 1)),
    (LinearRegressionModel, {"lags": [-5], "output_chunk_shift": 1}, {}, (5, 2)),
]
if CB_AVAILABLE:
    models_reg_no_cov_cls_kwargs.append((
        CatBoostModel,
        {"lags": 6},
        {"iterations": 1},
        (6, 1),
    ))
if LGBM_AVAILABLE:
    models_reg_no_cov_cls_kwargs.append((
        LightGBMModel,
        {"lags": 4},
        {"n_estimators": 1},
        (4, 1),
    ))

models_reg_cov_cls_kwargs = [
    # target + past covariates
    (LinearRegressionModel, {"lags": 4, "lags_past_covariates": 6}, {}, (6, 1)),
    # target + past covariates + outputchunk > 3, 6 > 3
    (
        LinearRegressionModel,
        {"lags": 3, "lags_past_covariates": 6, "output_chunk_length": 5},
        {},
        (6, 5),
    ),
    # target + future covariates, 2 because to predict x, require x and x+1
    (LinearRegressionModel, {"lags": 4, "lags_future_covariates": [0, 1]}, {}, (4, 2)),
    # target + fut cov + output_chunk_length > 3,
    (
        LinearRegressionModel,
        {"lags": 2, "lags_future_covariates": [1, 2], "output_chunk_length": 5},
        {},
        (2, 5),
    ),
    # fut cov + output_chunk_length > 3, 5 > 2
    (
        LinearRegressionModel,
        {"lags_future_covariates": [0, 1], "output_chunk_length": 5},
        {},
        (0, 5),
    ),
    # past cov only
    (LinearRegressionModel, {"lags_past_covariates": 6}, {}, (6, 1)),
    # fut cov only
    (LinearRegressionModel, {"lags_future_covariates": [0, 1]}, {}, (0, 2)),
    # fut + past cov only
    (
        LinearRegressionModel,
        {"lags_past_covariates": 6, "lags_future_covariates": [0, 1]},
        {},
        (6, 2),
    ),
    # all
    (
        LinearRegressionModel,
        {"lags": 3, "lags_past_covariates": 6, "lags_future_covariates": [0, 1]},
        {},
        (6, 2),
    ),
]

if TORCH_AVAILABLE:
    IN_LEN = 24
    OUT_LEN = 12

    NB_EPOCH = 1

    models += [NLinearModel]

    models_torch_cls_kwargs = [
        (
            BlockRNNModel,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                "model": "RNN",
                "hidden_dim": 10,
                "n_rnn_layers": 1,
                "batch_size": 32,
                "n_epochs": NB_EPOCH,
                **tfm_kwargs,
            },
            # Min of lags needed and max of lags needed
            (IN_LEN, OUT_LEN),
            "PastCovariates",
        ),
        (
            RNNModel,
            {
                "input_chunk_length": IN_LEN,
                "training_length": IN_LEN + OUT_LEN - 1,
                "model": "RNN",
                "hidden_dim": 10,
                "batch_size": 32,
                "n_epochs": NB_EPOCH,
                **tfm_kwargs,
            },
            # autoregressive model
            (IN_LEN, 1),
            "DualCovariates",
        ),
        (
            RNNModel,
            {
                "input_chunk_length": IN_LEN,
                "training_length": IN_LEN + OUT_LEN - 1,
                "n_epochs": NB_EPOCH,
                "likelihood": GaussianLikelihood(),
                **tfm_kwargs,
            },
            (IN_LEN, 1),
            "DualCovariates",
        ),
        (
            TCNModel,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                "n_epochs": NB_EPOCH,
                "batch_size": 32,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "PastCovariates",
        ),
        (
            TransformerModel,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                "d_model": 16,
                "nhead": 2,
                "num_encoder_layers": 2,
                "num_decoder_layers": 2,
                "dim_feedforward": 16,
                "batch_size": 32,
                "n_epochs": NB_EPOCH,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "PastCovariates",
        ),
        (
            NBEATSModel,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                "num_stacks": 4,
                "num_blocks": 1,
                "num_layers": 2,
                "layer_widths": 12,
                "n_epochs": NB_EPOCH,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "PastCovariates",
        ),
        (
            TFTModel,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                "hidden_size": 16,
                "lstm_layers": 1,
                "num_attention_heads": 4,
                "add_relative_index": True,
                "n_epochs": NB_EPOCH,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "MixedCovariates",
        ),
        (
            NLinearModel,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                "n_epochs": NB_EPOCH,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "MixedCovariates",
        ),
        (
            NLinearModel,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                "output_chunk_shift": 1,
                "n_epochs": NB_EPOCH,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "MixedCovariates",
        ),
        (
            TiDEModel,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                "n_epochs": NB_EPOCH,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "MixedCovariates",
        ),
        (
            TSMixerModel,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                "n_epochs": NB_EPOCH,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "MixedCovariates",
        ),
        (
            GlobalNaiveAggregate,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "MixedCovariates",
        ),
        (
            GlobalNaiveDrift,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "MixedCovariates",
        ),
        (
            GlobalNaiveSeasonal,
            {
                "input_chunk_length": IN_LEN,
                "output_chunk_length": OUT_LEN,
                **tfm_kwargs,
            },
            (IN_LEN, OUT_LEN),
            "MixedCovariates",
        ),
    ]
else:
    models_torch_cls_kwargs = []

xgb_test_params = {
    "n_estimators": 1,
    "max_depth": 1,
    "max_leaves": 1,
}


class TestHistoricalforecast:
    np.random.seed(42)
    if TORCH_AVAILABLE:
        torch.manual_seed(42)

    # real timeseries for functionality tests
    ts_val_length = 72
    ts_passengers = AirPassengersDataset().load()
    scaler = Scaler()
    ts_passengers = scaler.fit_transform(ts_passengers)
    ts_pass_train, ts_pass_val = (
        ts_passengers[:-ts_val_length],
        ts_passengers[-ts_val_length:],
    )

    # an additional noisy series
    ts_pass_train_1 = ts_pass_train + 0.01 * tg.gaussian_timeseries(
        length=len(ts_pass_train),
        freq=ts_pass_train.freq_str,
        start=ts_pass_train.start_time(),
    )

    ts_past_cov_train = tg.gaussian_timeseries(
        length=len(ts_pass_train),
        freq=ts_pass_train.freq_str,
        start=ts_pass_train.start_time(),
    )

    ts_fut_cov_train = tg.gaussian_timeseries(
        length=len(ts_pass_train),
        freq=ts_pass_train.freq_str,
        start=ts_pass_train.start_time(),
    )

    ts_past_cov_valid_same_start = tg.gaussian_timeseries(
        length=len(ts_pass_val),
        freq=ts_pass_val.freq_str,
        start=ts_pass_val.start_time(),
    )

    ts_past_cov_valid_10_bef_start = tg.gaussian_timeseries(
        length=len(ts_pass_val) + 10,
        freq=ts_pass_val.freq_str,
        start=ts_pass_val.start_time() - 10 * ts_pass_val.freq,
    )
    ts_past_cov_valid_5_aft_start = tg.gaussian_timeseries(
        length=len(ts_pass_val) - 5,
        freq=ts_pass_val.freq_str,
        start=ts_pass_val.start_time() + 5 * ts_pass_val.freq,
    )

    ts_fut_cov_valid_same_start = tg.gaussian_timeseries(
        length=len(ts_pass_val),
        freq=ts_pass_val.freq_str,
        start=ts_pass_val.start_time(),
    )

    ts_fut_cov_valid_16_bef_start = tg.gaussian_timeseries(
        length=len(ts_pass_val) + 16,
        freq=ts_pass_val.freq_str,
        start=ts_pass_val.start_time() - 16 * ts_pass_val.freq,
    )
    ts_fut_cov_valid_7_aft_start = tg.gaussian_timeseries(
        length=len(ts_pass_val) - 7,
        freq=ts_pass_val.freq_str,
        start=ts_pass_val.start_time() + 7 * ts_pass_val.freq,
    )

    # RangeIndex timeseries
    ts_passengers_range = TimeSeries.from_values(ts_passengers.values())
    ts_pass_train_range, ts_pass_val_range = (
        ts_passengers_range[:-ts_val_length],
        ts_passengers_range[-ts_val_length:],
    )

    ts_past_cov_train_range = tg.gaussian_timeseries(
        length=len(ts_pass_train_range),
        freq=ts_pass_train_range.freq,
        start=ts_pass_train_range.start_time(),
    )

    # same starting point
    ts_past_cov_valid_range_same_start = tg.gaussian_timeseries(
        length=len(ts_pass_val_range),
        freq=ts_pass_val_range.freq,
        start=ts_pass_val_range.start_time(),
    )

    # optimized historical forecasts
    start_ts = pd.Timestamp("2000-01-01")
    ts_univariate = tg.linear_timeseries(
        start_value=1, end_value=100, length=20, start=start_ts
    )
    ts_multivariate = ts_univariate.stack(tg.sine_timeseries(length=20, start=start_ts))

    # slightly longer to not affect the last predictable timestamp
    ts_covs = tg.gaussian_timeseries(length=30, start=start_ts)

    #
    sine_univariate1 = tg.sine_timeseries(length=50) * 2 + 1.5
    sine_univariate2 = tg.sine_timeseries(length=50, value_phase=1.5705) * 5 + 1.5
    sine_univariate3 = tg.sine_timeseries(length=50, value_phase=0.1963125) * -9 + 1.5

    @staticmethod
    def create_model(ocl, use_ll=True, model_type="regression", n_epochs=1, **kwargs):
        if model_type == "regression":
            return LinearRegressionModel(
                lags=3,
                likelihood="quantile" if use_ll else None,
                quantiles=[0.05, 0.4, 0.5, 0.6, 0.95] if use_ll else None,
                output_chunk_length=ocl,
                **kwargs,
            )
        else:  # model_type == "torch"
            if not TORCH_AVAILABLE:
                return None
            return NLinearModel(
                input_chunk_length=3,
                normalize=False,
                likelihood=(
                    QuantileRegression([0.05, 0.4, 0.5, 0.6, 0.95]) if use_ll else None
                ),
                loss_fn=torch.nn.MSELoss() if not use_ll else None,
                output_chunk_length=ocl,
                n_epochs=n_epochs,
                random_state=42,
                **tfm_kwargs,
                **kwargs,
            )

    @pytest.mark.parametrize(
        "config",
        param_product([True, False], [0, 1, 3], [0, 1, 2]),
    )
    def test_historical_forecasts_output(self, config):
        """Tests historical forecasts output type and values for all combinations of:

        - uni or multivariate `series`
        - different number of `series`, `0` represents a single `TimeSeries`,
          `1` a list of one `TimeSeries`, and so on.
        - different number of expected forecasts.
        """
        is_univariate, series_list_length, n_fc_expected = config

        model = NaiveDrift()
        horizon = 7
        ts_length = horizon + model.min_train_series_length + (n_fc_expected - 1)

        y = tg.constant_timeseries(value=1.0, length=ts_length)
        if not is_univariate:
            y = y.stack(y + 1.0)
        # remember `y` for expected output
        y_ref = y

        if series_list_length:
            y = [y] * series_list_length

        if not n_fc_expected:
            # cannot generate a single forecast
            with pytest.raises(ValueError) as err:
                _ = model.historical_forecasts(
                    series=y, forecast_horizon=horizon, last_points_only=True
                )
            assert str(err.value).startswith("Cannot build any dataset to train")
            return

        # last_points_only = True: gives a list with a single forecasts per series,
        # where each forecast contains only the last points of all possible historical
        # forecasts
        hfcs = model.historical_forecasts(
            series=y, forecast_horizon=horizon, last_points_only=True
        )
        if not series_list_length:
            # make output the same as if a list of `series` was used
            hfcs = [hfcs]

        n_series = len(y) if series_list_length else 1
        assert isinstance(hfcs, list) and len(hfcs) == n_series
        for hfc in hfcs:
            assert isinstance(hfc, TimeSeries) and len(hfc) == n_fc_expected
            np.testing.assert_array_almost_equal(
                hfc.values(), y_ref.values()[-n_fc_expected:]
            )

        # last_points_only = False: gives a list of lists, where each inner list
        # contains the forecasts (with the entire forecast horizon) of one series
        hfcs = model.historical_forecasts(
            series=y, forecast_horizon=horizon, last_points_only=False
        )
        if not series_list_length:
            # make output the same as if a list of `series` was used
            hfcs = [hfcs]

        assert isinstance(hfcs, list) and len(hfcs) == n_series
        for hfc_series in hfcs:  # list of forecasts per series
            assert isinstance(hfc_series, list) and len(hfc_series) == n_fc_expected
            for hfc in hfc_series:  # each individual forecast
                assert isinstance(hfc, TimeSeries) and len(hfc) == horizon
                np.testing.assert_array_almost_equal(
                    hfc.values(), y_ref.values()[-horizon:]
                )

    @pytest.mark.parametrize("as_pipeline", [True, False])
    def test_historical_forecasts_does_not_mutate_pipeline(self, as_pipeline):
        transformer = Scaler()
        if as_pipeline:
            transformer = Pipeline([transformer])

        model = LinearRegressionModel(lags=5)

        def _fit_called(tf):
            return tf[0]._fit_called if as_pipeline else tf._fit_called

        assert not _fit_called(transformer)

        model.historical_forecasts(
            series=self.sine_univariate1,
            data_transformers={"series": transformer},
            retrain=True,
            forecast_horizon=1,
            last_points_only=True,
            verbose=False,
        )
        assert not _fit_called(transformer)

    def test_hfc_too_short_input_for_training_with_multiple_samples(self):
        model = LinearRegressionModel(lags=3)
        chunk_lengths = model._target_window_lengths
        min_samples = model.min_train_samples
        assert min_samples == 2
        y = tg.constant_timeseries(
            value=1.0, length=sum(chunk_lengths) + min_samples - 1
        )

        # can generate exactly one forecast with minimum required input length
        out = model.historical_forecasts(series=y, retrain=True, overlap_end=True)
        assert len(out) == 1

        # cannot generate a single forecast if only one sample is available
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=y[:-1], retrain=True, overlap_end=True
            )
        assert str(err.value).startswith("Cannot build any dataset to train")

    def test_hfc_too_short_input_for_prediction(self):
        model = LinearRegressionModel(lags=3)
        y = tg.constant_timeseries(value=1.0, length=model.min_train_series_length)
        model.fit(y)

        # can generate exactly one forecast with minimum input length
        min_input_length = model._target_window_lengths[0]
        out = model.historical_forecasts(
            series=y[:min_input_length], retrain=False, overlap_end=True
        )
        assert len(out) == 1

        # cannot generate a single forecast
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=y[: min_input_length - 1], retrain=False, overlap_end=True
            )
        assert str(err.value).startswith("Cannot build any dataset for prediction")

    @pytest.mark.parametrize(
        "arima_args",
        [
            {},
            {
                "p": np.array([1, 2, 3, 4]),
                "q": (2, 3),
                "seasonal_order": ([1, 5], 1, (1, 2, 3), 6),
                "trend": [0, 0, 2, 1],
            },
        ],
    )
    def test_historical_forecasts_transferrable_future_cov_local_models(
        self, arima_args: dict
    ):
        model = ARIMA(**arima_args)
        assert model.min_train_series_length == 30
        series = tg.sine_timeseries(length=31)
        res = model.historical_forecasts(
            series, future_covariates=series, retrain=True, forecast_horizon=1
        )
        # ARIMA has a minimum train length of 30, with horizon=1, we expect one forecast at last point
        # (series has length 31)
        assert len(res) == 1
        assert series.end_time() == res.time_index[0]

        model.fit(series, future_covariates=series)
        res = model.historical_forecasts(
            series, future_covariates=series, retrain=False, forecast_horizon=1
        )
        # currently even though transferable local models would allow , the models currently still take the
        # min_train_length as input for historical forecast predictions (due to extreme_lags not differentiating
        # between fit and predict)
        # (series has length 31)
        assert len(res) == 1
        assert series.end_time() == res.time_index[0]

        # passing non-supported covariates
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                series,
                past_covariates=series,
                retrain=False,
            )
        assert str(msg.value).startswith(
            "Model prediction does not support `past_covariates`"
        )

    @pytest.mark.skipif(not PROPHET_AVAILABLE, reason="requires prophet")
    def test_historical_forecasts_future_cov_local_models(self):
        model = Prophet()
        series = tg.sine_timeseries(length=model.min_train_series_length + 1)
        res = model.historical_forecasts(
            series, future_covariates=series, retrain=True, forecast_horizon=1
        )
        # series is one longer than min train series length, we expect one forecast at last point with horizon = 1
        # (series has length 11)
        assert len(res) == 1
        assert series.end_time() == res.time_index[0]

        model.fit(series, future_covariates=series)
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                series, future_covariates=series, retrain=False, forecast_horizon=1
            )
        assert str(msg.value).startswith(
            "FutureCovariatesLocalForecastingModel does not support historical forecasting "
            "with `retrain` set to `False`"
        )

        # passing non-supported covariates
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                series,
                past_covariates=series,
                retrain=True,
            )
        assert str(msg.value).startswith(
            "Model cannot be fit/trained with `past_covariates`."
        )

    @pytest.mark.parametrize(
        "config",
        [(NaiveSeasonal, {}), (MultivariateModel, {"model": "NaiveSeasonal"})],
    )
    def test_historical_forecasts_local_models(self, config):
        model_cls, model_kwargs = config
        model = model_cls(**model_kwargs)
        assert model.min_train_series_length == 3
        series = tg.sine_timeseries(length=4)
        res = model.historical_forecasts(
            series,
            retrain=True,
            forecast_horizon=1,
            verbose=False,
            fit_kwargs={"verbose": False},
            predict_kwargs={"verbose": False},
        )
        # NaiveSeasonal has a minimum train length of 3, with horizon=1, we expect one forecast at last point
        # (series has length 4)
        assert len(res) == 1
        assert series.end_time() == res.time_index[0]

        model.fit(series)
        with pytest.raises(
            ValueError,
            match="ForecastingModel does not support historical forecasting with `retrain` set to `False`",
        ):
            model.historical_forecasts(series, retrain=False, forecast_horizon=1)

    def test_historical_forecasts_position_start(self):
        series = tg.sine_timeseries(length=10)

        model = LinearRegressionModel(lags=2)
        model.fit(series[:8])

        # negative index
        forecasts_neg = model.historical_forecasts(
            series=series, start=-2, start_format="position", retrain=False
        )
        assert len(forecasts_neg) == 2
        assert (series.time_index[-2:] == forecasts_neg.time_index).all()

        # positive index
        forecasts_pos = model.historical_forecasts(
            series=series, start=8, start_format="position", retrain=False
        )
        assert forecasts_pos == forecasts_neg

    def test_historical_forecasts_negative_rangeindex(self):
        series = TimeSeries.from_times_and_values(
            times=pd.RangeIndex(start=-5, stop=5, step=1), values=np.arange(10)
        )

        model = LinearRegressionModel(lags=2)
        model.fit(series[:8])

        # start as point
        forecasts = model.historical_forecasts(
            series=series, start=-2, start_format="value", retrain=False
        )
        assert len(forecasts) == 7
        assert (series.time_index[-7:] == forecasts.time_index).all()

        # start as index
        forecasts = model.historical_forecasts(
            series=series, start=-2, start_format="position", retrain=False
        )
        assert len(forecasts) == 2
        assert (series.time_index[-2:] == forecasts.time_index).all()

    @pytest.mark.parametrize("config", models_reg_no_cov_cls_kwargs)
    def test_historical_forecasts(self, config):
        """Tests historical forecasts with retraining for expected forecast lengths and times"""
        forecast_horizon = 8
        # if no fit and retrain=false, should fit at first iteration
        model_cls, kwargs, model_kwarg, bounds = config
        ocs = kwargs.get("output_chunk_shift", 0)
        model = model_cls(**kwargs, **model_kwarg)
        # set train length to be the minimum required training length
        # +1 as sklearn models require min 2 train samples
        train_length = bounds[0] + bounds[1] + 1
        assert train_length == model.min_train_series_length

        # set val length to be the minimum required validation length (one output window since hfc will take
        # input window from training set)
        val_length = bounds[1]
        assert val_length == model._target_window_lengths[1]

        if model.output_chunk_shift > 0:
            with pytest.raises(ValueError) as err:
                forecasts = model.historical_forecasts(
                    series=self.ts_pass_val,
                    forecast_horizon=forecast_horizon,
                    stride=1,
                    train_length=train_length,
                    retrain=True,
                    overlap_end=False,
                )
            assert str(err.value).startswith(
                "Cannot perform auto-regression `(n > output_chunk_length)`"
            )
            # continue the test without auto-regression if we are using shifts
            forecast_horizon = model.output_chunk_length

        # time index without train length
        forecasts_no_train_length = model.historical_forecasts(
            series=self.ts_pass_val,
            forecast_horizon=forecast_horizon,
            stride=1,
            train_length=None,
            val_length=0,
            retrain=True,
            overlap_end=False,
            verbose=False,
        )

        # time index with minimum train length
        forecasts = model.historical_forecasts(
            series=self.ts_pass_val,
            forecast_horizon=forecast_horizon,
            stride=1,
            train_length=train_length,
            val_length=0,
            retrain=True,
            overlap_end=False,
        )

        assert len(forecasts_no_train_length) == len(forecasts)
        theoretical_forecast_length = (
            self.ts_val_length
            - train_length  # because we train
            - forecast_horizon  # because we have overlap_end = False
            - ocs  # because we have output_chunk_shift
            + 1  # because we include the first element
        )
        assert len(forecasts) == theoretical_forecast_length, (
            f"Model {model_cls.__name__} does not return the right number of historical forecasts in the case "
            f"of retrain=True and overlap_end=False, and a time index of type DateTimeIndex. "
            f"Expected {theoretical_forecast_length}, got {len(forecasts)}"
        )
        assert forecasts.time_index.equals(
            self.ts_pass_val.time_index[-theoretical_forecast_length:]
        )

        # time index with only val length
        forecasts = model.historical_forecasts(
            series=self.ts_pass_val,
            forecast_horizon=forecast_horizon,
            stride=1,
            train_length=None,
            val_length=val_length,
            retrain=True,
            overlap_end=False,
        )

        theoretical_forecast_length_vl = theoretical_forecast_length - val_length
        assert len(forecasts) == theoretical_forecast_length_vl
        assert forecasts.time_index.equals(
            self.ts_pass_val.time_index[-theoretical_forecast_length_vl:]
        )

        # time index with minimum train and val length
        forecasts = model.historical_forecasts(
            series=self.ts_pass_val,
            forecast_horizon=forecast_horizon,
            stride=1,
            train_length=train_length,
            val_length=val_length,
            retrain=True,
            overlap_end=False,
        )

        assert len(forecasts) == theoretical_forecast_length_vl
        assert forecasts.time_index.equals(
            self.ts_pass_val.time_index[-theoretical_forecast_length_vl:]
        )

        # range index
        forecasts = model.historical_forecasts(
            series=self.ts_pass_val_range,
            forecast_horizon=forecast_horizon,
            train_length=train_length,
            stride=1,
            retrain=True,
            overlap_end=False,
        )

        assert len(forecasts) == theoretical_forecast_length, (
            f"Model {model_cls.__name__} does not return the right number of historical forecasts in the case "
            f"of retrain=True, overlap_end=False, and a time index of type RangeIndex."
            f"Expected {theoretical_forecast_length}, got {len(forecasts)}"
        )
        assert forecasts.time_index.equals(
            self.ts_pass_val_range.time_index[-theoretical_forecast_length:]
        )
        start_idx = self.ts_pass_val_range.get_index_at_point(forecasts.start_time())

        # stride 2
        forecasts = model.historical_forecasts(
            series=self.ts_pass_val_range,
            forecast_horizon=forecast_horizon,
            train_length=train_length,
            stride=2,
            retrain=True,
            overlap_end=False,
        )

        theoretical_forecast_length_s2 = int(
            np.floor(
                (
                    theoretical_forecast_length - 1
                )  # the first is always included, so we calculate a modulo on the rest
                / 2  # because of stride
                + 1  # and we add back the first
            )  # if odd number of elements, we keep the floor
        )

        assert len(forecasts) == theoretical_forecast_length_s2, (
            f"Model {model_cls.__name__} does not return the right number of historical forecasts in the case "
            f"of retrain=True and overlap_end=False and stride=2. "
            f"Expected {theoretical_forecast_length_s2}, got {len(forecasts)}"
        )
        assert forecasts.time_index.equals(
            self.ts_pass_val_range.time_index[start_idx::2]
        )

        # stride 3
        forecasts = model.historical_forecasts(
            series=self.ts_pass_val_range,
            forecast_horizon=forecast_horizon,
            train_length=train_length,
            stride=3,
            retrain=True,
            overlap_end=False,
        )

        theoretical_forecast_length_s3 = np.floor(
            (
                theoretical_forecast_length - 1
            )  # the first is always included, so we calculate a modulo on the rest
            / 3  # because of stride
            + 1  # and we add back the first
        )  # if odd number of elements, we keep the floor

        # Here to adapt if forecast_horizon or train_length change
        assert len(forecasts) == theoretical_forecast_length_s3, (
            f"Model {model_cls.__name__} does not return the right number of historical forecasts in the case "
            f"of retrain=True and overlap_end=False and stride=3. "
            f"Expected {theoretical_forecast_length_s3}, got {len(forecasts)}"
        )
        assert forecasts.time_index.equals(
            self.ts_pass_val_range.time_index[start_idx::3]
        )

        # last points only False
        forecasts = model.historical_forecasts(
            series=self.ts_pass_val_range,
            forecast_horizon=forecast_horizon,
            train_length=train_length,
            stride=1,
            retrain=True,
            overlap_end=False,
            last_points_only=False,
        )

        assert len(forecasts) == theoretical_forecast_length, (
            f"Model {model_cls} does not return the right number of historical forecasts in the case of "
            f"retrain=True and overlap_end=False, and last_points_only=False. "
            f"expected {theoretical_forecast_length}, got {len(forecasts)}"
        )

        assert len(forecasts[0]) == forecast_horizon, (
            f"Model {model_cls} does not return forecast_horizon points per historical forecast in the case of "
            f"retrain=True and overlap_end=False, and last_points_only=False"
        )
        last_points_times = np.array([fc.end_time() for fc in forecasts])
        np.testing.assert_equal(
            last_points_times,
            self.ts_pass_val_range.time_index[-theoretical_forecast_length:].values,
        )

        # last points only False and val_length
        forecasts = model.historical_forecasts(
            series=self.ts_pass_val_range,
            forecast_horizon=forecast_horizon,
            train_length=train_length,
            val_length=val_length,
            stride=1,
            retrain=True,
            overlap_end=False,
            last_points_only=False,
        )

        assert len(forecasts) == theoretical_forecast_length_vl
        assert len(forecasts[0]) == forecast_horizon
        last_points_times = np.array([fc.end_time() for fc in forecasts])
        np.testing.assert_equal(
            last_points_times,
            self.ts_pass_val_range.time_index[-theoretical_forecast_length_vl:].values,
        )

        if not model.supports_past_covariates:
            with pytest.raises(ValueError) as msg:
                model.historical_forecasts(
                    series=self.ts_pass_val_range,
                    past_covariates=self.ts_passengers,
                    retrain=True,
                )
            assert str(msg.value).startswith(
                "Model cannot be fit/trained with `past_covariates`."
            )

        if not model.supports_future_covariates:
            with pytest.raises(ValueError) as msg:
                model.historical_forecasts(
                    series=self.ts_pass_val_range,
                    future_covariates=self.ts_passengers,
                    last_points_only=False,
                )
            assert str(msg.value).startswith(
                "Model cannot be fit/trained with `future_covariates`."
            )

    def test_sanity_check_start(self):
        timeidx_ = tg.linear_timeseries(length=10)
        rangeidx_step1 = tg.linear_timeseries(start=0, length=10, freq=1)
        rangeidx_step2 = tg.linear_timeseries(start=0, length=10, freq=2)

        # invalid start float
        model = LinearRegressionModel(lags=1)
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(rangeidx_step1, start=1.1)
        assert str(msg.value).startswith(
            "if `start` is a float, must be between 0.0 and 1.0."
        )
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(rangeidx_step1, start=-0.1)
        assert str(msg.value).startswith(
            "if `start` is a float, must be between 0.0 and 1.0."
        )

        # invalid start type
        with pytest.raises(TypeError) as msg:
            model.historical_forecasts(rangeidx_step1, start=[0.1])
        assert str(msg.value).startswith(
            "`start` must be either `float`, `int`, `pd.Timestamp`, `'end'` or `None`."
        )

        # label_index (timestamp) with range index series
        model = LinearRegressionModel(lags=1)
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                rangeidx_step1, start=timeidx_.end_time() + timeidx_.freq
            )
        assert str(msg.value).startswith(
            "if `start` is a `pd.Timestamp`, all series must be indexed with a `pd.DatetimeIndex`"
        )

        # label_index (int), too large
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(timeidx_, start=11)
        assert str(msg.value).startswith("`start` position `11` is out of bounds")
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                rangeidx_step1, start=rangeidx_step1.end_time() + rangeidx_step1.freq
            )
        assert str(msg.value).startswith(
            "`start` time `10` is larger than the last index"
        )
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                rangeidx_step2, start=rangeidx_step2.end_time() + rangeidx_step2.freq
            )
        assert str(msg.value).startswith(
            "`start` time `20` is larger than the last index"
        )

        # label_index (timestamp) too high
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                timeidx_, start=timeidx_.end_time() + timeidx_.freq
            )
        assert str(msg.value).startswith(
            "`start` time `2000-01-11 00:00:00` is after the last timestamp `2000-01-10 00:00:00`"
        )

        # label_index (timestamp), before series start and stride does not allow to find valid start point in series
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                timeidx_,
                start=timeidx_.start_time() - timeidx_.freq,
                stride=len(timeidx_) + 1,
            )
        assert str(msg.value) == (
            "`start` time `1999-12-31 00:00:00` is smaller than the first time index `2000-01-01 00:00:00` "
            "for series at index: 0, and could not find a valid start point within the time index that lies a "
            "round-multiple of `stride=11` ahead of `start` (first inferred start is `2000-01-11 00:00:00`, "
            "but last time index is `2000-01-10 00:00:00`."
        )

        # label_index (timestamp), before trainable/predictable index and stride does not allow to find valid start
        # point in series
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                timeidx_, start=timeidx_.start_time(), stride=len(timeidx_)
            )
        assert str(msg.value) == (
            "`start` time `2000-01-01 00:00:00` is smaller than the first historical forecastable time index "
            "`2000-01-04 00:00:00` for series at index: 0, and could not find a valid start point within the "
            "historical forecastable time index that lies a round-multiple of `stride=10` ahead of `start` "
            "(first inferred start is `2000-01-11 00:00:00`, but last historical forecastable time index is "
            "`2000-01-10 00:00:00`."
        )

        # label_index (int), too low and stride does not allow to find valid start point in series
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                rangeidx_step1,
                start=rangeidx_step1.start_time() - rangeidx_step1.freq,
                stride=len(rangeidx_step1) + 1,
            )
        assert str(msg.value) == (
            "`start` time `-1` is smaller than the first time index `0` for series at index: 0, and could not "
            "find a valid start point within the time index that lies a round-multiple of `stride=11` ahead of "
            "`start` (first inferred start is `10`, but last time index is `9`."
        )

        # label_index (int), before trainable/predictable index and stride does not allow to find valid start
        # point in series
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                rangeidx_step1,
                start=rangeidx_step1.start_time(),
                stride=len(rangeidx_step1),
            )
        assert str(msg.value) == (
            "`start` time `0` is smaller than the first historical forecastable time index `3` for series at "
            "index: 0, and could not find a valid start point within the historical forecastable time index "
            "that lies a round-multiple of `stride=10` ahead of `start` (first inferred start is `10`, but last "
            "historical forecastable time index is `9`."
        )

        # positional_index with time index, predicting only the last position
        preds = model.historical_forecasts(timeidx_, start=9, start_format="position")
        assert len(preds) == 1
        assert preds.start_time() == timeidx_.time_index[9]

        # positional_index, predicting from the first position with retrain=True
        preds1 = model.historical_forecasts(
            timeidx_, start=-10, start_format="position"
        )
        # positional_index, before start of series gives same results
        preds2 = model.historical_forecasts(
            timeidx_, start=-11, start_format="position"
        )
        assert (
            len(preds1) == len(preds2) == len(timeidx_) - model.min_train_series_length
        )
        assert (
            preds1.start_time()
            == preds2.start_time()
            == timeidx_.time_index[model.min_train_series_length]
        )

        # positional_index, beyond boundaries
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(timeidx_, start=10, start_format="position")
        assert str(msg.value).startswith(
            "`start` position `10` is out of bounds for series of length 10"
        )

        # positional_index with range index, predicting only the last position
        preds = model.historical_forecasts(
            rangeidx_step2, start=9, start_format="position"
        )
        assert len(preds) == 1
        assert preds.start_time() == rangeidx_step2.time_index[9]

        # positional_index, predicting from the first position with retrain=True
        preds1 = model.historical_forecasts(
            rangeidx_step2, start=-10, start_format="position"
        )
        # positional_index, before start of series gives same results
        preds2 = model.historical_forecasts(
            rangeidx_step2, start=-11, start_format="position"
        )
        assert (
            len(preds1)
            == len(preds2)
            == len(rangeidx_step2) - model.min_train_series_length
        )
        assert (
            preds1.start_time()
            == preds2.start_time()
            == rangeidx_step2.time_index[model.min_train_series_length]
        )

        # positional_index, beyond boundaries
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                rangeidx_step2, start=10, start_format="position"
            )
        assert str(msg.value).startswith(
            "`start` position `10` is out of bounds for series of length 10"
        )

    @pytest.mark.parametrize(
        "config",
        param_product([True, False], [True, False], [1, 2]),
    )
    def test_historical_forecasts_start_end(self, config):
        """Test start='end' generates a single forecast per series starting one step after series end."""
        retrain, last_points_only, forecast_horizon = config
        model = LinearRegressionModel(lags=2)
        ts_dt = tg.linear_timeseries(
            length=20, start=pd.Timestamp("2000-01-01"), freq="D"
        )
        ts_ri = tg.linear_timeseries(length=20, start=0, freq=1)

        model.fit(ts_dt)

        for ts in [ts_dt, ts_ri]:
            preds = model.historical_forecasts(
                ts,
                start="end",
                retrain=retrain,
                last_points_only=last_points_only,
                forecast_horizon=forecast_horizon,
            )

            if retrain:
                model.fit(ts)

            preds_direct = model.predict(n=forecast_horizon, series=ts)
            if last_points_only:
                preds_direct = preds_direct[-1:]
            else:
                preds = preds[0]

            assert preds == preds_direct

    @pytest.mark.parametrize(
        "config",
        param_product(
            [
                (NaiveSeasonal, {"K": 2}),
                (LinearRegressionModel, {"lags": 2}),
            ]
            + (
                [
                    (
                        GlobalNaiveSeasonal,
                        {
                            "input_chunk_length": 2,
                            "output_chunk_length": 1,
                            **tfm_kwargs,
                        },
                    )
                ]
                if TORCH_AVAILABLE
                else []
            ),
            [True, False],
            [True, False],
        ),
    )
    def test_historical_forecasts_start_end_multiple_series_global(self, config):
        """Test start='end' with multiple series."""
        (model_cls, model_kwargs), retrain, apply_globally = config
        model = model_cls(**model_kwargs)
        ts1 = tg.sine_timeseries(length=12, start=pd.Timestamp("2000-01-01"), freq="MS")
        ts2 = tg.sine_timeseries(length=25, start=pd.Timestamp("1999-01-01"), freq="MS")

        is_global = isinstance(model, GlobalForecastingModel)
        retrain = retrain if is_global else True

        if apply_globally:
            train_ts = slice_intersect([ts1, ts2])
        else:
            train_ts = [ts1, ts2]

        if not retrain:
            model.fit(train_ts)

        preds = model.historical_forecasts(
            [ts1, ts2],
            start="end",
            retrain=retrain,
            last_points_only=True,
            enable_optimization=True,
            apply_globally=apply_globally,
        )

        preds_direct = []
        for ts in train_ts:
            if retrain:
                if not apply_globally or not is_global:
                    model = model.untrained_model().fit(ts)
                else:
                    model = model.untrained_model().fit(train_ts)

            pred_kwargs = {"series": ts} if is_global else {}
            preds_direct.append(model.predict(n=1, **pred_kwargs))
        assert preds == preds_direct

    def test_historical_forecasts_start_end_invalid_string(self):
        """Test that invalid string values for start raise ValueError."""
        model = LinearRegressionModel(lags=2)
        ts = tg.linear_timeseries(length=20)
        with pytest.raises(ValueError, match=r"`start` string value must be 'end'"):
            model.historical_forecasts(ts, start="invalid")

    def test_historical_forecasts_start_end_overlap_end_ignored(self):
        """Test that overlap_end parameter is ignored when start='end'."""
        model = LinearRegressionModel(lags=2)
        ts = tg.linear_timeseries(length=20, start=pd.Timestamp("2000-01-01"), freq="D")

        preds_oe_true = model.historical_forecasts(
            ts, start="end", overlap_end=True, retrain=True
        )
        preds_oe_false = model.historical_forecasts(
            ts, start="end", overlap_end=False, retrain=True
        )
        assert preds_oe_true == preds_oe_false

    def test_historical_forecasts_start_end_outside_forecastable_range(self):
        """start='end' raises when the next time step is outside the forecastable range."""
        ts = tg.linear_timeseries(length=20, start=pd.Timestamp("2000-01-01"), freq="D")
        # future covariates end with the series, so predicting one step after the end
        # is not possible without longer covariates
        fut_cov = tg.linear_timeseries(
            length=20, start=pd.Timestamp("2000-01-01"), freq="D"
        )
        model = LinearRegressionModel(lags=2, lags_future_covariates=[0])
        model.fit(ts, future_covariates=fut_cov)

        with pytest.raises(
            ValueError, match=r"Cannot generate a forecast with `start='end'`"
        ):
            model.historical_forecasts(
                ts, future_covariates=fut_cov, start="end", retrain=False
            )

    @pytest.mark.parametrize(
        "config",
        param_product(
            [
                (
                    "2000-01-01 00:00:00",  # start
                    1,  # stride
                    "2000-01-01 03:00:00",  # expected start
                    "h",  # freq
                ),
                ("2000-01-01 00:00:00", 2, "2000-01-01 04:00:00", "h"),
                ("1999-01-01 00:00:00", 6, "2000-01-01 06:00:00", "h"),
                ("2000-01-01 00:00:00", 2, "2000-01-01 08:00:00", "2h"),
                # special case where start is not in the frequency -> start will be converted
                # to "2000-01-01 00:00:00", and then it's adjusted to be within the historical fc index
                ("1999-12-31 23:00:00", 2, "2000-01-01 08:00:00", "2h"),
                # integer index
                (0, 1, 3, 1),
                (0, 2, 4, 1),
                (-24, 6, 6, 1),
                (0, 2, 8, 2),
                # special case where start is not in the frequency -> start will be converted
                # to 0, and then it's adjusted to be within the historical fc index
                (-1, 2, 8, 2),
            ],
            ["value", "position"],
            [True, False],
            [True, False] if TORCH_AVAILABLE else [False],
        ),
    )
    def test_historical_forecasts_start_too_early(self, caplog, config):
        """If start is not within the trainable/forecastable index, it should start a round-multiple of `stride` ahead
        of `start`. Checks for:
        - correct warnings
        - datetime / integer index
        - different frequencies
        - different strides
        - start "value" and "position"
        - retrain / no-retrain (optimized and non-optimized)
        - torch and regression model
        """
        # the configuration is defined for `retrain = True` and `start_format = "value"`
        (
            (start, stride, start_expected, freq),
            start_format,
            retrain,
            use_torch_model,
        ) = config
        if isinstance(freq, str):
            start, start_expected = pd.Timestamp(start), pd.Timestamp(start_expected)
            start_series = pd.Timestamp("2000-01-01 00:00:00")
        else:
            start_series = 0

        series = tg.linear_timeseries(
            start=start_series,
            length=7,
            freq=freq,
        )
        # when hist fc `start` is not in the valid frequency range, it is converted to a time that is valid.
        # e.g. `start="1999-12-31 23:00:00:` with `freq="2h"` is converted to `"2000-01-01 00:00:00"`
        start_position = n_steps_between(end=start_series, start=start, freq=freq)
        start_time_expected = series.start_time() - start_position * series.freq

        if start_format == "position":
            start = -start_position
            if start < 0:
                # negative position is relative to the end of the series
                start -= len(series)
            start_format_msg = f"position `{start}` corresponding to time "
        else:
            start_format_msg = "time "

        if use_torch_model:
            kwargs = deepcopy(tfm_kwargs)
            kwargs["pl_trainer_kwargs"]["fast_dev_run"] = True
            # use ocl=2 to have same `min_train_length` as the regression model
            model = BlockRNNModel(
                input_chunk_length=1, output_chunk_length=2, n_epochs=1, **kwargs
            )
        else:
            model = LinearRegressionModel(lags=1)

        model.fit(series)
        # if the stride is shorter than the train series length, retrain=False can start earlier
        if not retrain and stride <= model.min_train_series_length:
            start_expected -= (
                model.min_train_series_length + model.extreme_lags[0]
            ) * series.freq

        # label index
        warning_expected = (
            f"`start` {start_format_msg}`{start_time_expected}` is before the first predictable/trainable historical "
            f"forecasting point for series at index: 0. Using the first historical forecasting point "
            f"`{start_expected}` that lies a round-multiple of `stride={stride}` ahead of `start`. To hide these "
            f"warnings, set `show_warnings=False`."
        )

        # check that warning is raised when too early
        enable_optimizations = [False] if retrain else [False, True]
        for enable_optimization in enable_optimizations:
            with caplog.at_level(logging.WARNING):
                pred = model.historical_forecasts(
                    series,
                    start=start,
                    stride=stride,
                    retrain=retrain,
                    start_format=start_format,
                    enable_optimization=enable_optimization,
                )
                assert warning_expected in caplog.text
                assert pred.start_time() == start_expected
        caplog.clear()
        # but no warning when start is at the right time
        warning_short = (
            f"Using the first historical forecasting point `{start_expected}` that lies a round-multiple "
            f"of `stride={stride}` ahead of `start`. To hide these warnings, set `show_warnings=False`."
        )
        with caplog.at_level(logging.WARNING):
            pred = model.historical_forecasts(
                series,
                start=start_expected,
                stride=stride,
                retrain=False,
                start_format="value",
                enable_optimization=True,
            )
            assert warning_short not in caplog.text
            assert pred.start_time() == start_expected

    def test_historical_forecasts_start_too_late_with_too_short_covariates(self):
        """`backtest()`/`historical_forecasts()` should raise a clear error when the provided
        `future_covariates` end before the `series` (previously a cryptic ``ValueError``)."""
        series = tg.linear_timeseries(length=20, dtype="float32")
        covs = series
        model = LinearRegressionModel(
            lags=6, lags_future_covariates=(0, 1), output_chunk_length=1
        )
        model.fit(series, future_covariates=covs)

        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                series=series,
                future_covariates=covs[:10],
                start=0.7,
                retrain=False,
            )
        assert str(msg.value).startswith(
            "`start` position `0.7` corresponding to time `2000-01-14 00:00:00` is after "
            "the last historical forecastable time index `2000-01-10 00:00:00`"
        )

    @pytest.mark.parametrize("config", models_reg_no_cov_cls_kwargs)
    def test_regression_auto_start_multiple_no_cov(self, config):
        # minimum required train length (+1 since sklearn models require 2 samples)
        forecast_horizon = 10
        model_cls, kwargs, model_kwargs, bounds = config
        ocs = kwargs.get("output_chunk_shift", 0)
        train_length = bounds[0] + bounds[1] + 1
        model = model_cls(
            **kwargs,
            **model_kwargs,
        )
        model.fit(self.ts_pass_train)

        if model.output_chunk_shift > 0:
            with pytest.raises(ValueError) as err:
                forecasts = model.historical_forecasts(
                    series=[self.ts_pass_val, self.ts_pass_val],
                    forecast_horizon=forecast_horizon,
                    train_length=train_length,
                    stride=1,
                    retrain=True,
                    overlap_end=False,
                )
            assert str(err.value).startswith(
                "Cannot perform auto-regression `(n > output_chunk_length)`"
            )
            # continue the test without autogregression if we are using shifts
            forecast_horizon = model.output_chunk_length

        forecasts = model.historical_forecasts(
            series=[self.ts_pass_val, self.ts_pass_val],
            forecast_horizon=forecast_horizon,
            train_length=train_length,
            stride=1,
            retrain=True,
            overlap_end=False,
        )

        assert len(forecasts) == 2, (
            f"Model {model_cls} did not return a list of historical forecasts"
        )

        theoretical_forecast_length = (
            self.ts_val_length
            - train_length
            - forecast_horizon  # because we have overlap_end = False
            - ocs  # because of output_chunk_shift
            + 1  # because we include the first element
        )

        assert len(forecasts[0]) == len(forecasts[1]) == theoretical_forecast_length, (
            f"Model {model_cls.__name__} does not return the right number of historical forecasts in the case "
            f"of retrain=True and overlap_end=False, and a time index of type DateTimeIndex. "
            f"Expected {theoretical_forecast_length}, got {len(forecasts[0])} and {len(forecasts[1])}"
        )
        assert forecasts[0].time_index.equals(forecasts[1].time_index) and forecasts[
            0
        ].time_index.equals(self.ts_pass_val.time_index[-theoretical_forecast_length:])

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "config",
        param_product(
            [ts_univariate, ts_multivariate],
            models_reg_no_cov_cls_kwargs + models_reg_cov_cls_kwargs,
            [True, False],
            [True, False],
            [1, 5],
        ),
    )
    def test_optimized_historical_forecasts_regression(self, config):
        ts, model_config, multi_models, overlap_end, forecast_horizon = config
        # slightly longer to not affect the last predictable timestamp
        ts_covs = self.ts_covs

        ts_copy = ts.copy()
        ts_covs_copy = ts_covs.copy()

        start = 14

        model_cls = LinearRegressionModel
        _, model_kwargs, _, _ = model_config
        # cover several covariates combinations and several regression models
        # ocl == forecast horizon
        model_kwargs_same = model_kwargs.copy()
        model_kwargs_same["output_chunk_length"] = forecast_horizon
        model_kwargs_same["multi_models"] = multi_models
        model_same = model_cls(**model_kwargs_same)
        model_same.fit(
            series=ts[:start],
            past_covariates=ts_covs if model_same.supports_past_covariates else None,
            future_covariates=(
                ts_covs if model_same.supports_future_covariates else None
            ),
        )
        # ocl >= forecast horizon
        model_kwargs_diff = model_kwargs.copy()
        model_kwargs_diff["output_chunk_length"] = 5
        model_kwargs_diff["multi_models"] = multi_models
        model_diff = model_cls(**model_kwargs_same)
        model_diff.fit(
            series=ts[:start],
            past_covariates=ts_covs if model_diff.supports_past_covariates else None,
            future_covariates=(
                ts_covs if model_diff.supports_future_covariates else None
            ),
        )
        # no parametrization to save time on model training at the cost of test granularity
        for model in [model_same, model_diff]:
            for last_points_only in [True, False]:
                for stride in [1, 2]:
                    hist_fct = model.historical_forecasts(
                        series=ts,
                        past_covariates=(
                            ts_covs if model.supports_past_covariates else None
                        ),
                        future_covariates=(
                            ts_covs if model.supports_future_covariates else None
                        ),
                        start=start,
                        retrain=False,
                        last_points_only=last_points_only,
                        stride=stride,
                        forecast_horizon=forecast_horizon,
                        overlap_end=overlap_end,
                        enable_optimization=False,
                        verbose=False,
                        fit_kwargs={"verbose": False},
                        predict_kwargs={"verbose": False},
                    )

                    # manually packing the series in list to match expected inputs
                    seq_type = get_series_seq_type(ts)
                    opti_hist_fct = model._optimized_historical_forecasts(
                        series=series2seq(ts),
                        past_covariates=(
                            series2seq(ts_covs)
                            if model.supports_past_covariates
                            else None
                        ),
                        future_covariates=(
                            series2seq(ts_covs)
                            if model.supports_future_covariates
                            else None
                        ),
                        start=start,
                        last_points_only=last_points_only,
                        stride=stride,
                        forecast_horizon=forecast_horizon,
                        overlap_end=overlap_end,
                        verbose=False,
                        predict_kwargs={"verbose": False},
                    )
                    opti_hist_fct = series2seq(opti_hist_fct, seq_type_out=seq_type)

                    self.helper_compare_hf(hist_fct, opti_hist_fct)

        # check that historical forecasts did not mutate input series
        assert ts == ts_copy
        assert ts_covs == ts_covs_copy

    def test_optimized_historical_forecasts_autoregression_sparse_target_lags(self):
        series = TimeSeries.from_values(np.arange(10.0))
        model = LinearRegressionModel(lags=[-2]).fit(series)
        kwargs = dict(
            series=series, forecast_horizon=3, retrain=False, last_points_only=False
        )
        forecast1 = model.historical_forecasts(**kwargs, enable_optimization=False)
        forecast2 = model.historical_forecasts(**kwargs, enable_optimization=True)
        assert forecast1 == forecast2

    @pytest.mark.parametrize("multi_models", [True, False])
    @pytest.mark.parametrize(
        "forecast_horizon",
        [
            2,  # horizon <= ocl, no auto-regression
            7,  # horizon > ocl, auto-regression
        ],
    )
    @pytest.mark.parametrize(
        "default_lags",
        [
            [-12],  # unused default lag is the min lag
            [-1],  # unused default lag is the max lag
            [
                -12,
                -1,
            ],  # unused default lag is the min and max lag (contiguous with forecast start)
            [-12, -2],  # unused default lag is the min and max lag (sparse)
        ],
    )
    def test_optimized_historical_forecasts_unused_default_lags(
        self, multi_models, forecast_horizon, default_lags
    ):
        # `default_lags` is declared but unused by every component. The optimized routine must return the same
        # forecasts as the non-optimized one, which uses the declared forecastable window.
        series = tg.sine_timeseries(length=24, column_name="a", start=0).stack(
            tg.linear_timeseries(length=24, column_name="b", start=0)
        )

        model = LinearRegressionModel(
            lags={"a": [-6], "b": [-4], "default_lags": default_lags},
            output_chunk_length=2,
            multi_models=multi_models,
        ).fit(series)
        kwargs = dict(
            series=series,
            forecast_horizon=forecast_horizon,
            retrain=False,
            last_points_only=False,
        )
        forecast1 = model.historical_forecasts(**kwargs, enable_optimization=False)
        forecast2 = model.historical_forecasts(**kwargs, enable_optimization=True)
        assert len(forecast1) == len(forecast2)
        assert forecast2[-1].end_time() <= series.end_time()
        for fc1, fc2 in zip(forecast1, forecast2):
            assert fc1.time_index.equals(fc2.time_index)
            np.testing.assert_array_almost_equal(fc1.values(), fc2.values())

    @pytest.mark.parametrize("default_lags", [1, 12])
    def test_historical_forecasts_unused_default_lags_retrain_unfitted(
        self, default_lags
    ):
        # `retrain=True` computes the forecastable window before the model is fitted, it must use the lags of
        # the components too, and the forecasts must end at the end of the series
        min_tg_lag, ocl, horizon = 6, 2, 2
        min_samples = 2
        series = tg.sine_timeseries(length=24, column_name="a").stack(
            tg.linear_timeseries(length=24, column_name="b")
        )
        model = LinearRegressionModel(
            lags={"a": [-min_tg_lag], "b": [-4], "default_lags": [-default_lags]},
            output_chunk_length=ocl,
        )
        assert not model._fit_called
        hfc = model.historical_forecasts(
            series=series,
            forecast_horizon=horizon,
            retrain=True,
            last_points_only=False,
        )
        expected = len(series) - (
            max([default_lags, min_tg_lag]) + ocl + (min_samples - 1) + (horizon - 1)
        )
        assert len(hfc) == expected
        assert hfc[-1].end_time() == series.end_time()

    @pytest.mark.parametrize(
        "config",
        param_product(
            [False, True],
            [True, False],
            [False, True],
            [1, 3],
            [
                3,  # horizon < ocl
                5,  # horizon == ocl
            ],
            [True, False],
        ),
    )
    def test_optimized_historical_forecasts_regression_with_encoders(self, config):
        np.random.seed(0)
        use_covs, last_points_only, overlap_end, stride, horizon, multi_models = config
        lags = 3
        ocl = 5
        len_val_series = 10 if multi_models else 10 + (ocl - 1)
        series_train, series_val = (
            self.ts_pass_train[:10],
            self.ts_pass_val[:len_val_series],
        )
        model = LinearRegressionModel(
            lags=lags,
            lags_past_covariates=2,
            lags_future_covariates=[2, 3],
            add_encoders={
                "cyclic": {"future": ["month"]},
                "datetime_attribute": {"past": ["dayofweek"]},
            },
            output_chunk_length=ocl,
            multi_models=multi_models,
        )
        if use_covs:
            pc = tg.gaussian_timeseries(
                start=series_train.start_time() - 2 * series_train.freq,
                end=series_val.end_time(),
                freq=series_train.freq,
            )
            fc = tg.gaussian_timeseries(
                start=series_train.start_time() + 3 * series_train.freq,
                end=series_val.end_time() + 4 * series_train.freq,
                freq=series_train.freq,
            )
        else:
            pc, fc = None, None

        model.fit(self.ts_pass_train, past_covariates=pc, future_covariates=fc)

        hist_fct = model.historical_forecasts(
            series=series_val,
            past_covariates=pc,
            future_covariates=fc,
            retrain=False,
            last_points_only=last_points_only,
            overlap_end=overlap_end,
            stride=stride,
            forecast_horizon=horizon,
            enable_optimization=False,
        )

        seq_type = get_series_seq_type(series_val)
        opti_hist_fct = model._optimized_historical_forecasts(
            series=series2seq(series_val),
            past_covariates=series2seq(pc),
            future_covariates=series2seq(fc),
            last_points_only=last_points_only,
            overlap_end=overlap_end,
            stride=stride,
            forecast_horizon=horizon,
        )
        opti_hist_fct = series2seq(opti_hist_fct, seq_type_out=seq_type)

        if not isinstance(hist_fct, list):
            hist_fct = [hist_fct]
            opti_hist_fct = [opti_hist_fct]

        if not last_points_only and overlap_end:
            n_pred_series_expected = 8
            n_pred_points_expected = horizon
            first_ts_expected = series_val.time_index[lags]
            last_ts_expected = series_val.end_time() + series_val.freq * horizon
        elif not last_points_only:  # overlap_end = False
            n_pred_series_expected = len(series_val) - lags - horizon + 1
            n_pred_points_expected = horizon
            first_ts_expected = series_val.time_index[lags]
            last_ts_expected = series_val.end_time()
        elif overlap_end:  # last_points_only = True
            n_pred_series_expected = 1
            n_pred_points_expected = 8
            first_ts_expected = (
                series_val.time_index[lags] + (horizon - 1) * series_val.freq
            )
            last_ts_expected = series_val.end_time() + series_val.freq * horizon
        else:  # last_points_only = True, overlap_end = False
            n_pred_series_expected = 1
            n_pred_points_expected = len(series_val) - lags - horizon + 1
            first_ts_expected = (
                series_val.time_index[lags] + (horizon - 1) * series_val.freq
            )
            last_ts_expected = series_val.end_time()

        if not multi_models:
            first_ts_expected += series_val.freq * (ocl - 1)
            if not overlap_end:
                if not last_points_only:
                    n_pred_series_expected -= ocl - 1
                else:
                    n_pred_points_expected -= ocl - 1

        # to make it simple in case of stride, we assume that non-optimized hist fc returns correct results
        if stride > 1:
            n_pred_series_expected = len(hist_fct)
            n_pred_points_expected = len(hist_fct[0])
            first_ts_expected = hist_fct[0].start_time()
            last_ts_expected = hist_fct[-1].end_time()

        # check length match between optimized and default hist fc
        assert len(opti_hist_fct) == n_pred_series_expected
        assert len(hist_fct) == len(opti_hist_fct)
        # check hist fc start
        assert opti_hist_fct[0].start_time() == first_ts_expected
        # check hist fc end
        assert opti_hist_fct[-1].end_time() == last_ts_expected
        for hfc, ohfc in zip(hist_fct, opti_hist_fct):
            assert len(ohfc) == n_pred_points_expected
            assert (hfc.time_index == ohfc.time_index).all()
            np.testing.assert_array_almost_equal(hfc.all_values(), ohfc.all_values())

    def test_optimized_historical_forecasts_regression_with_component_specific_lags(
        self,
    ):
        horizon = 1
        lags = 3
        len_val_series = 10
        series_train, series_val = (
            self.ts_pass_train[:10],
            self.ts_pass_val[:len_val_series],
        )
        model = LinearRegressionModel(
            lags=lags,
            lags_past_covariates={"default_lags": 2, "darts_enc_pc_dta_dayofweek": 1},
            lags_future_covariates=[2, 3],
            add_encoders={
                "cyclic": {"future": ["month"]},
                "datetime_attribute": {"past": ["dayofweek"]},
            },
        )
        model.fit(series_train)
        hist_fct = model.historical_forecasts(
            series=series_val,
            retrain=False,
            enable_optimization=False,
        )

        seq_type = get_series_seq_type(series_val)
        opti_hist_fct = model._optimized_historical_forecasts(
            series=series2seq(series_val)
        )
        opti_hist_fct = series2seq(opti_hist_fct, seq_type_out=seq_type)

        if not isinstance(hist_fct, list):
            hist_fct = [hist_fct]
            opti_hist_fct = [opti_hist_fct]

        n_pred_series_expected = 1
        n_pred_points_expected = len(series_val) - lags - horizon + 1
        first_ts_expected = (
            series_val.time_index[lags] + (horizon - 1) * series_val.freq
        )
        last_ts_expected = series_val.end_time()

        # check length match between optimized and default hist fc
        assert len(opti_hist_fct) == n_pred_series_expected
        assert len(hist_fct) == len(opti_hist_fct)
        # check hist fc start
        assert opti_hist_fct[0].start_time() == first_ts_expected
        # check hist fc end
        assert opti_hist_fct[-1].end_time() == last_ts_expected
        for hfc, ohfc in zip(hist_fct, opti_hist_fct):
            assert len(ohfc) == n_pred_points_expected
            assert (hfc.time_index == ohfc.time_index).all()
            np.testing.assert_array_almost_equal(hfc.all_values(), ohfc.all_values())

    @pytest.mark.slow
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    @pytest.mark.parametrize(
        "config",
        param_product(
            [False, True],
            [True, False],
            [False, True],
            [1, 3],
            [
                3,  # horizon < ocl
                5,  # horizon == ocl
                7,  # horizon > ocl -> autoregression
            ],
            [False, True],
            [False, True],
        ),
    )
    def test_optimized_historical_forecasts_torch_with_encoders(self, config):
        (
            use_covs,
            last_points_only,
            overlap_end,
            stride,
            horizon,
            use_int_idx,
            use_multi_series,
        ) = config
        icl = 3
        ocl = 5
        len_val_series = 10
        series_train, series_val = (
            self.ts_pass_train[:10],
            self.ts_pass_val[:len_val_series],
        )
        if use_int_idx:
            series_train = TimeSeries.from_values(
                series_train.all_values(), columns=series_train.columns
            )
            series_val = TimeSeries.from_times_and_values(
                values=series_val.all_values(),
                times=pd.RangeIndex(
                    start=series_train.end_time() + series_train.freq,
                    stop=series_train.end_time()
                    + (len(series_val) + 1) * series_train.freq,
                    step=series_train.freq,
                ),
                columns=series_train.columns,
            )

        def f_encoder(idx):
            return idx.month if not use_int_idx else idx

        model = NLinearModel(
            input_chunk_length=icl,
            add_encoders={
                "custom": {"past": [f_encoder], "future": [f_encoder]},
            },
            output_chunk_length=ocl,
            n_epochs=1,
            **tfm_kwargs,
        )
        if use_covs:
            pc = tg.gaussian_timeseries(
                start=series_train.start_time(),
                end=series_val.end_time() + max(0, horizon - ocl) * series_train.freq,
                freq=series_train.freq,
            )
            fc = tg.gaussian_timeseries(
                start=series_train.start_time(),
                end=series_val.end_time() + max(ocl, horizon) * series_train.freq,
                freq=series_train.freq,
            )
        else:
            pc, fc = None, None

        model.fit(series_train, past_covariates=pc, future_covariates=fc)

        if use_multi_series:
            series_val = [
                series_val,
                (series_val + 10)
                .shift(1)
                .with_columns_renamed(series_val.columns, "test_col"),
            ]
            pc = [pc, pc.shift(1)] if pc is not None else None
            fc = [fc, fc.shift(1)] if fc is not None else None

        # check that historical forecasts did not mutate input series
        series_val_copy = series_val.copy()
        pc_copy = pc.copy() if pc is not None else None
        fc_copy = fc.copy() if fc is not None else None

        seq_type = get_series_seq_type(series_val)
        hist_fct = model.historical_forecasts(
            series=series_val,
            past_covariates=pc,
            future_covariates=fc,
            retrain=False,
            last_points_only=last_points_only,
            overlap_end=overlap_end,
            stride=stride,
            forecast_horizon=horizon,
            enable_optimization=False,
        )

        opti_hist_fct = model._optimized_historical_forecasts(
            series=series2seq(series_val),
            past_covariates=series2seq(pc),
            future_covariates=series2seq(fc),
            last_points_only=last_points_only,
            overlap_end=overlap_end,
            stride=stride,
            forecast_horizon=horizon,
        )
        opti_hist_fct = series2seq(opti_hist_fct, seq_type_out=seq_type)
        assert series_val == series_val_copy
        assert pc == pc_copy
        assert fc == fc_copy

        if not isinstance(series_val, list):
            series_val = [series_val]
            hist_fct = [hist_fct]
            opti_hist_fct = [opti_hist_fct]

        for series, hfc, ohfc in zip(series_val, hist_fct, opti_hist_fct):
            if not isinstance(hfc, list):
                hfc = [hfc]
                ohfc = [ohfc]

            if not last_points_only and overlap_end:
                n_pred_series_expected = 8
                n_pred_points_expected = horizon
                first_ts_expected = series.time_index[icl]
                last_ts_expected = series.end_time() + series.freq * horizon
            elif not last_points_only:  # overlap_end = False
                n_pred_series_expected = len(series) - icl - horizon + 1
                n_pred_points_expected = horizon
                first_ts_expected = series.time_index[icl]
                last_ts_expected = series.end_time()
            elif overlap_end:  # last_points_only = True
                n_pred_series_expected = 1
                n_pred_points_expected = 8
                first_ts_expected = series.time_index[icl] + (horizon - 1) * series.freq
                last_ts_expected = series.end_time() + series.freq * horizon
            else:  # last_points_only = True, overlap_end = False
                n_pred_series_expected = 1
                n_pred_points_expected = len(series) - icl - horizon + 1
                first_ts_expected = series.time_index[icl] + (horizon - 1) * series.freq
                last_ts_expected = series.end_time()

            # to make it simple in case of stride, we assume that non-optimized hist fc returns correct results
            if stride > 1:
                n_pred_series_expected = len(hfc)
                n_pred_points_expected = len(hfc[0])
                first_ts_expected = hfc[0].start_time()
                last_ts_expected = hfc[-1].end_time()

            # check length match between optimized and default hist fc
            assert len(ohfc) == n_pred_series_expected
            assert len(hfc) == len(ohfc)
            # check hist fc start
            assert ohfc[0].start_time() == first_ts_expected
            # check hist fc end
            assert ohfc[-1].end_time() == last_ts_expected
            for hfc_, ohfc_ in zip(hfc, ohfc):
                assert hfc_.columns.equals(series.columns)
                assert ohfc_.columns.equals(series.columns)
                assert len(ohfc_) == n_pred_points_expected
                assert (hfc_.time_index == ohfc_.time_index).all()
                np.testing.assert_array_almost_equal(
                    hfc_.all_values(), ohfc_.all_values()
                )

    def test_hist_fc_end_exact_with_covs(self):
        model = LinearRegressionModel(
            lags=2,
            lags_past_covariates=2,
            lags_future_covariates=(2, 1),
            output_chunk_length=2,
        )
        series = tg.sine_timeseries(length=10)
        model.fit(series, past_covariates=series, future_covariates=series)
        fc = model.historical_forecasts(
            series,
            past_covariates=series[:-2],
            future_covariates=series,
            forecast_horizon=2,
            stride=2,
            overlap_end=False,
            last_points_only=True,
            retrain=False,
        )
        assert len(fc) == 4
        assert fc.end_time() == series.end_time()

        fc = model.historical_forecasts(
            series,
            past_covariates=series[:-2],
            future_covariates=series,
            forecast_horizon=2,
            stride=2,
            overlap_end=False,
            last_points_only=False,
            retrain=False,
        )
        fc = concatenate(fc)
        assert len(fc) == 8
        assert fc.end_time() == series.end_time()

    @pytest.mark.parametrize("model_config", models_reg_cov_cls_kwargs)
    def test_regression_auto_start_multiple_with_cov_retrain(self, model_config):
        forecast_hrz = 10
        model_cls, kwargs, _, bounds = model_config
        model = model_cls(
            random_state=0,
            **kwargs,
        )

        forecasts_retrain = model.historical_forecasts(
            series=[self.ts_pass_val, self.ts_pass_val],
            past_covariates=(
                [
                    self.ts_past_cov_valid_same_start,
                    self.ts_past_cov_valid_same_start,
                ]
                if "lags_past_covariates" in kwargs
                else None
            ),
            future_covariates=(
                [
                    self.ts_past_cov_valid_same_start,
                    self.ts_past_cov_valid_same_start,
                ]
                if "lags_future_covariates" in kwargs
                else None
            ),
            last_points_only=True,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=True,
            overlap_end=False,
        )

        assert len(forecasts_retrain) == 2, (
            f"Model {model_cls} did not return a list of historical forecasts"
        )

        (
            min_target_lag,
            max_target_lag,
            min_past_cov_lag,
            max_past_cov_lag,
            min_future_cov_lag,
            max_future_cov_lag,
            output_chunk_shift,
        ) = model.extreme_lags

        past_lag = min(
            min_target_lag if min_target_lag else 0,
            min_past_cov_lag if min_past_cov_lag else 0,
            (
                min_future_cov_lag
                if min_future_cov_lag is not None and min_future_cov_lag < 0
                else 0
            ),
        )

        future_lag = (
            max_future_cov_lag
            if max_future_cov_lag is not None and max_future_cov_lag > 0
            else 0
        )
        # length input - largest past lag - forecast horizon - max(largest future lag, output_chunk_length)
        theorical_retrain_forecast_length = len(self.ts_pass_val) - (
            -past_lag
            + forecast_hrz
            + max(future_lag + 1, kwargs.get("output_chunk_length", 1))
        )
        assert (
            len(forecasts_retrain[0])
            == len(forecasts_retrain[1])
            == theorical_retrain_forecast_length
        ), (
            f"Model {model_cls} does not return the right number of historical forecasts in the case of "
            f"retrain=True and overlap_end=False. "
            f"Expected {theorical_retrain_forecast_length}, got {len(forecasts_retrain[0])} "
            f"and {len(forecasts_retrain[1])}"
        )

        # with last_points_only=True: start is shifted by biggest past lag + training timestamps
        # (forecast horizon + output_chunk_length)
        expected_start = (
            self.ts_pass_val.start_time()
            + (-past_lag + forecast_hrz + kwargs.get("output_chunk_length", 1))
            * self.ts_pass_val.freq
        )
        assert forecasts_retrain[0].start_time() == expected_start

        # end is shifted back by the biggest future lag
        if model.output_chunk_length - 1 > future_lag:
            shift = 0
        else:
            shift = future_lag
        expected_end = self.ts_pass_val.end_time() - shift * self.ts_pass_val.freq
        assert forecasts_retrain[0].end_time() == expected_end

    @pytest.mark.parametrize("model_config", models_reg_cov_cls_kwargs)
    def test_regression_auto_start_multiple_with_cov_no_retrain(self, model_config):
        forecast_hrz = 10
        model_cls, kwargs, _, bounds = model_config
        model = model_cls(
            random_state=0,
            **kwargs,
        )

        model.fit(
            series=[self.ts_pass_val, self.ts_pass_val],
            past_covariates=(
                [
                    self.ts_past_cov_valid_same_start,
                    self.ts_past_cov_valid_same_start,
                ]
                if "lags_past_covariates" in kwargs
                else None
            ),
            future_covariates=(
                [
                    self.ts_past_cov_valid_same_start,
                    self.ts_past_cov_valid_same_start,
                ]
                if "lags_future_covariates" in kwargs
                else None
            ),
        )
        forecasts_no_retrain = model.historical_forecasts(
            series=[self.ts_pass_val, self.ts_pass_val],
            past_covariates=(
                [
                    self.ts_past_cov_valid_same_start,
                    self.ts_past_cov_valid_same_start,
                ]
                if "lags_past_covariates" in kwargs
                else None
            ),
            future_covariates=(
                [
                    self.ts_past_cov_valid_same_start,
                    self.ts_past_cov_valid_same_start,
                ]
                if "lags_future_covariates" in kwargs
                else None
            ),
            last_points_only=True,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=False,
            overlap_end=False,
        )

        (
            min_target_lag,
            max_target_lag,
            min_past_cov_lag,
            max_past_cov_lag,
            min_future_cov_lag,
            max_future_cov_lag,
            output_chunk_shift,
        ) = model.extreme_lags

        past_lag = min(
            min_target_lag if min_target_lag else 0,
            min_past_cov_lag if min_past_cov_lag else 0,
            min_future_cov_lag if min_future_cov_lag else 0,
        )

        future_lag = (
            max_future_cov_lag
            if max_future_cov_lag is not None and max_future_cov_lag > 0
            else 0
        )

        # with last_points_only=True: start is shifted by the biggest past lag plus the forecast horizon
        expected_start = (
            self.ts_pass_val.start_time()
            + (-past_lag + forecast_hrz - 1) * self.ts_pass_val.freq
        )
        assert forecasts_no_retrain[0].start_time() == expected_start

        # end is shifted by the biggest future lag if future lag > output_chunk_length
        shift_back = future_lag if future_lag + 1 > model.output_chunk_length else 0
        expected_end = self.ts_pass_val.end_time() - shift_back * self.ts_pass_val.freq
        assert forecasts_no_retrain[0].end_time() == expected_end

    @pytest.mark.slow
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    @pytest.mark.parametrize(
        "model_config,retrain",
        param_product(models_torch_cls_kwargs, [True, False]),
    )
    def test_torch_auto_start_multiple_no_cov(self, model_config, retrain):
        n_fcs = 3
        forecast_hrz = 10
        model_cls, kwargs, bounds, _ = model_config
        ocs = kwargs.get("output_chunk_shift", 0)
        model = model_cls(
            random_state=0,
            **kwargs,
        )

        # we expect first predicted point after `min_train_series_length`
        # model is expected to generate `n_fcs` historical forecasts with `n=forecast_hrz` and
        # `series` of length `length_series_history`
        length_series_history = (
            model.min_train_series_length + forecast_hrz + n_fcs + ocs - 1
        )
        series = self.ts_pass_train[:length_series_history]
        if not retrain:
            model.fit(series)

        # check historical forecasts for several time series,
        # retrain True and overlap_end False
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=False,
            verbose=False,
            fit_kwargs={"verbose": False},
            predict_kwargs={"verbose": False},
        )
        assert len(forecasts) == 2, (
            f"Model {model_cls} did not return a list of historical forecasts"
        )

        # with the required time spans we expect to get `n_fcs` forecasts
        if not retrain or not model._requires_training:
            # with retrain=False or models that don't require training (global naive models, foundation models without
            # fine-tuning), we can start `output_chunk_length + min train samples` steps earlier
            add_fcs = model.extreme_lags[1] + model.min_train_samples
        else:
            add_fcs = 0
        assert len(forecasts[0]) == len(forecasts[1]) == n_fcs + add_fcs
        assert forecasts[0].end_time() == forecasts[1].end_time() == series.end_time()

        # check historical forecasts for several time series,
        # retrain True and overlap_end True
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=True,
        )

        assert len(forecasts) == 2, (
            f"Model {model_cls} did not return a list of historical forecasts"
        )
        # with overlap_end=True, we can generate additional `forecast_hrz`,
        # with output_chunk_shift, we can generate additional `ocs` forecasts,
        # with retrain=False, we can start `add_fcs` steps earlier
        # forecasts after the end of `series`
        assert (
            len(forecasts[0])
            == len(forecasts[1])
            == n_fcs + ocs + forecast_hrz + add_fcs
        )
        assert (
            forecasts[0].end_time()
            == forecasts[1].end_time()
            == series.end_time() + (forecast_hrz + ocs) * series.freq
        )

    @pytest.mark.slow
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    @pytest.mark.parametrize(
        "model_config,retrain",
        param_product(models_torch_cls_kwargs, [True, False]),
    )
    def test_torch_auto_start_with_past_cov(self, model_config, retrain):
        n_fcs = 3
        forecast_hrz = 10
        # past covariates only
        model_cls, kwargs, bounds, cov_type = model_config
        ocs = kwargs.get("output_chunk_shift", 0)

        model = model_cls(
            random_state=0,
            **kwargs,
        )

        if not model.supports_past_covariates:
            with pytest.raises(ValueError) as err:
                model.fit(
                    series=self.ts_pass_train, past_covariates=self.ts_past_cov_train
                )
            assert str(err.value).startswith(
                "The model does not support `past_covariates`."
            )
            return

        # we expect first predicted point after `min_train_series_length`
        # model is expected to generate `n_fcs` historical forecasts with `n=forecast_hrz`,
        # `series` of length `length_series_history`, and covariates that cover the required time range
        length_series_history = (
            model.min_train_series_length + forecast_hrz + n_fcs + ocs - 1
        )
        series = self.ts_pass_train[:length_series_history]

        # for historical forecasts, minimum required past covariates should end
        # `forecast_hrz + ocs` before the end of `series`
        pc = series[: -(forecast_hrz + ocs)]

        if not retrain:
            model.fit(series, past_covariates=pc)

        # same start, overlap_end=False
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            past_covariates=[pc] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=False,
        )
        assert len(forecasts) == 2, (
            f"Model {model_cls} did not return a list of historical forecasts"
        )

        # with the required time spans we expect to get `n_fcs` forecasts
        if not retrain:
            # with retrain=False, we can start `output_chunk_length + min train samples` steps earlier
            add_fcs = model.extreme_lags[1] + model.min_train_samples
        else:
            add_fcs = 0
        assert len(forecasts[0]) == len(forecasts[1]) == n_fcs + add_fcs
        assert forecasts[0].end_time() == forecasts[1].end_time() == series.end_time()

        # check the same for `overlap_end=True`
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            past_covariates=[pc] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=True,
        )
        assert len(forecasts[0]) == len(forecasts[1]) == n_fcs + add_fcs
        assert forecasts[0].end_time() == forecasts[1].end_time() == series.end_time()

        # same time index, `overlap_end=True`
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            past_covariates=[series] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=True,
        )
        assert len(forecasts) == 2, (
            f"Model {model_cls} did not return a list of historical forecasts"
        )
        # with overlap_end=True, we can generate additional `forecast_hrz`,
        # with output_chunk_shift, we can generate additional `ocs` forecasts,
        # with retrain=False, we can start `add_fcs` steps earlier
        # forecasts after the end of `series`
        assert (
            len(forecasts[0])
            == len(forecasts[1])
            == n_fcs + forecast_hrz + ocs + add_fcs
        )
        assert (
            forecasts[0].end_time()
            == forecasts[1].end_time()
            == series.end_time() + (forecast_hrz + ocs) * series.freq
        )

        # `pc_longer` has more than required length
        pc_longer = pc.prepend_values([0.0]).append_values([0.0])
        # `pc_before` starts before and has required times
        pc_longer_start = pc.prepend_values([0.0])
        # `pc_after` has required length but starts one step after `pc`
        pc_start_after = pc[1:].append_values([0.0])
        # `pc_end_before` has required length but end one step before `pc`
        pc_end_before = pc[:-1].prepend_values([0.0])

        # checks for long enough and shorter covariates
        forecasts = model.historical_forecasts(
            series=[series] * 4,
            past_covariates=[
                pc_longer,
                pc_longer_start,
                pc_start_after,
                pc_end_before,
            ],
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=False,
        )

        # for long enough past covariates (but too short for overlapping after the end), we expect `n_fcs` forecast
        assert len(forecasts[0]) == len(forecasts[1]) == n_fcs + add_fcs
        # `pc_start_after` and `pc_end_before` are one step too short for all `n_fcs`
        assert len(forecasts[2]) == len(forecasts[3]) == n_fcs + add_fcs - 1
        assert all([fc.end_time() == series.end_time() for fc in forecasts[:3]])
        assert forecasts[3].end_time() == series.end_time() - series.freq

    @pytest.mark.slow
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    @pytest.mark.parametrize(
        "model_config,retrain",
        param_product(models_torch_cls_kwargs, [True, False]),
    )
    def test_torch_auto_start_with_future_cov(self, model_config, retrain):
        n_fcs = 3
        forecast_hrz = 10
        # future covariates only
        model_cls, kwargs, bounds, cov_type = model_config
        ocs = kwargs.get("output_chunk_shift", 0)

        model = model_cls(
            random_state=0,
            **kwargs,
        )
        if not model.supports_future_covariates:
            with pytest.raises(ValueError) as err:
                model.fit(
                    series=self.ts_pass_train, future_covariates=self.ts_fut_cov_train
                )
            assert str(err.value).startswith(
                "The model does not support `future_covariates`."
            )
            return

        # we expect first predicted point after `min_train_series_length`
        # model is expected to generate `n_fcs` historical forecasts with `n=forecast_hrz`,
        # `series` of length `length_series_history`, and covariates that cover the required time range
        length_series_history = (
            model.min_train_series_length + forecast_hrz + n_fcs + ocs - 1
        )
        series = self.ts_pass_train[:length_series_history]

        # to generate `n_fcs` historical forecasts, and since `forecast_horizon < output_chunk_length`,
        # we need additional `output_chunk_length - horizon` future covariates steps
        add_n = max(model.extreme_lags[1] - ocs + 1 - forecast_hrz, 0)
        fc = series.append_values([0.0] * add_n) if add_n else series

        if not retrain:
            model.fit(series, future_covariates=fc)

        # same start, overlap_end=False
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            future_covariates=[fc] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=False,
        )
        assert len(forecasts) == 2, (
            f"Model {model_cls} did not return a list of historical forecasts"
        )

        # with the required time spans we expect to get `n_fcs` forecasts
        if not retrain:
            # with retrain=False, we can start `output_chunk_length + min train samples` steps earlier
            add_fcs = model.extreme_lags[1] + model.min_train_samples
        else:
            add_fcs = 0
        assert len(forecasts[0]) == len(forecasts[1]) == n_fcs + add_fcs
        assert forecasts[0].end_time() == forecasts[1].end_time() == series.end_time()

        # check the same for `overlap_end=True`
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            future_covariates=[fc] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=True,
        )
        assert len(forecasts[0]) == len(forecasts[1]) == n_fcs + add_fcs
        assert forecasts[0].end_time() == forecasts[1].end_time() == series.end_time()

        # `overlap_end=True`, with long enough future covariates
        if not isinstance(model, RNNModel):
            add_n = model.output_chunk_length
        else:
            # RNNModel is a special case with always `output_chunk_length=1`
            add_n = forecast_hrz
        fc_long = fc.append_values([0.0] * add_n)
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            future_covariates=[fc_long] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=True,
        )
        assert len(forecasts) == 2, (
            f"Model {model_cls} did not return a list of historical forecasts"
        )
        # with overlap_end=True, we can generate additional `forecast_hrz`
        # with retrain=False, we can start `add_fcs` steps earlier
        # forecasts after the end of `series`
        assert (
            len(forecasts[0])
            == len(forecasts[1])
            == n_fcs + forecast_hrz + ocs + add_fcs
        )
        assert (
            forecasts[0].end_time()
            == forecasts[1].end_time()
            == series.end_time() + (forecast_hrz + ocs) * series.freq
        )

        # `fc_longer` has more than required length
        fc_longer = fc.prepend_values([0.0]).append_values([0.0])
        # `fc_before` starts before and has required times
        fc_longer_start = fc.prepend_values([0.0])
        # `fc_after` has required length but starts one step after `fc`
        fc_start_after = fc[1:].append_values([0.0])
        # `fc_end_before` has required length but end one step before `fc`
        fc_end_before = fc[:-1].prepend_values([0.0])

        # checks for long enough and shorter covariates
        forecasts = model.historical_forecasts(
            series=[series] * 4,
            future_covariates=[
                fc_longer,
                fc_longer_start,
                fc_start_after,
                fc_end_before,
            ],
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=False,
        )

        # for long enough future covariates (but too short for overlapping after the end), we expect `n_fcs` forecast
        assert len(forecasts[0]) == len(forecasts[1]) == n_fcs + add_fcs
        # `fc_start_after` and `fc_end_before` are one step too short for all `n_fcs`
        assert len(forecasts[2]) == len(forecasts[3]) == n_fcs + add_fcs - 1
        assert all([fc.end_time() == series.end_time() for fc in forecasts[:3]])
        assert forecasts[3].end_time() == series.end_time() - series.freq

    @pytest.mark.slow
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    @pytest.mark.parametrize(
        "model_config,retrain",
        param_product(models_torch_cls_kwargs, [True, False]),
    )
    def test_torch_auto_start_with_past_and_future_cov(self, model_config, retrain):
        n_fcs = 3
        forecast_hrz = 10
        # past and future covariates
        model_cls, kwargs, bounds, cov_type = model_config
        ocs = kwargs.get("output_chunk_shift", 0)

        model = model_cls(
            random_state=0,
            **kwargs,
        )
        if not (model.supports_past_covariates and model.supports_future_covariates):
            with pytest.raises(ValueError) as err:
                model.fit(
                    self.ts_pass_train,
                    past_covariates=self.ts_past_cov_train,
                    future_covariates=self.ts_fut_cov_train,
                )
            invalid_covs = []
            if not model.supports_past_covariates:
                invalid_covs.append("`past_covariates`")
            if not model.supports_future_covariates:
                invalid_covs.append("`future_covariates`")
            assert str(err.value).startswith(
                f"The model does not support {', '.join(invalid_covs)}"
            )
            return

        # we expect first predicted point after `min_train_series_length`
        # model is expected to generate `n_fcs` historical forecasts with `n=forecast_hrz`,
        # `series` of length `length_series_history`, and covariates that cover the required time range
        length_series_history = (
            model.min_train_series_length + forecast_hrz + n_fcs + ocs - 1
        )
        series = self.ts_pass_train[:length_series_history]

        # for historical forecasts, minimum required past covariates should end
        # `forecast_hrz` before the end of `series`
        pc = series[: -(forecast_hrz + ocs)]

        # to generate `n_fcs` historical forecasts, and since `forecast_horizon > output_chunk_length`,
        # we need additional `output_chunk_length - horizon` future covariates steps
        add_n = max(model.extreme_lags[1] - ocs + 1 - forecast_hrz, 0)
        fc = series.append_values([0.0] * add_n) if add_n else series

        if not retrain:
            model.fit(series, past_covariates=pc, future_covariates=fc)

        # same start, overlap_end=False
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            past_covariates=[pc] * 2,
            future_covariates=[fc] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=False,
        )
        assert len(forecasts) == 2, (
            f"Model {model_cls} did not return a list of historical forecasts"
        )

        # with the required time spans we expect to get `n_fcs` forecasts
        if not retrain:
            # with retrain=False, we can start `output_chunk_length + min train samples` steps earlier
            add_fcs = model.extreme_lags[1] + model.min_train_samples
        else:
            add_fcs = 0
        assert len(forecasts[0]) == len(forecasts[1]) == n_fcs + add_fcs
        assert forecasts[0].end_time() == forecasts[1].end_time() == series.end_time()

        # check the same for `overlap_end=True`
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            past_covariates=[pc] * 2,
            future_covariates=[fc] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=True,
        )
        assert len(forecasts[0]) == len(forecasts[1]) == n_fcs + add_fcs
        assert forecasts[0].end_time() == forecasts[1].end_time() == series.end_time()

        # `overlap_end=True`, with long enough past and future covariates
        if not isinstance(model, RNNModel):
            add_n = model.output_chunk_length
        else:
            # RNNModel is a special case with always `output_chunk_length=1`
            add_n = forecast_hrz
        fc_long = fc.append_values([0.0] * add_n)
        forecasts = model.historical_forecasts(
            series=[series] * 2,
            past_covariates=[series] * 2,
            future_covariates=[fc_long] * 2,
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=True,
        )
        assert len(forecasts) == 2, (
            f"Model {model_cls} did not return a list of historical forecasts"
        )
        # with overlap_end=True, we can generate additional `forecast_hrz`
        # with retrain=False, we can start `add_fcs` steps earlier
        # forecasts after the end of `series`
        assert (
            len(forecasts[0])
            == len(forecasts[1])
            == n_fcs + forecast_hrz + ocs + add_fcs
        )
        assert (
            forecasts[0].end_time()
            == forecasts[1].end_time()
            == series.end_time() + (forecast_hrz + ocs) * series.freq
        )

        # `pc_longer` has more than required length
        pc_longer = pc.prepend_values([0.0]).append_values([0.0])
        # `pc_before` starts before and has required times
        pc_longer_start = pc.prepend_values([0.0])
        # `pc_after` has required length but starts one step after `pc`
        pc_start_after = pc[1:].append_values([0.0])
        # `pc_end_before` has required length but end one step before `pc`
        pc_end_before = pc[:-1].prepend_values([0.0])

        # `fc_longer` has more than required length
        fc_longer = fc.prepend_values([0.0]).append_values([0.0])
        # `fc_before` starts before and has required times
        fc_longer_start = fc.prepend_values([0.0])
        # `fc_after` has required length but starts one step after `fc`
        fc_start_after = fc[1:].append_values([0.0])
        # `fc_end_before` has required length but end one step before `fc`
        fc_end_before = fc[:-1].prepend_values([0.0])

        # checks for long enough and shorter covariates
        forecasts = model.historical_forecasts(
            series=[series] * 4,
            past_covariates=[
                pc_longer,
                pc_longer_start,
                pc_start_after,
                pc_end_before,
            ],
            future_covariates=[
                fc_longer,
                fc_longer_start,
                fc_start_after,
                fc_end_before,
            ],
            forecast_horizon=forecast_hrz,
            stride=1,
            retrain=retrain,
            overlap_end=False,
        )

        # for long enough future covariates (but too short for overlapping after the end), we expect `n_fcs` forecast
        assert len(forecasts[0]) == len(forecasts[1]) == n_fcs + add_fcs
        # `*_start_after` and `*_end_bore` are one step too short for all `n_fcs`
        assert len(forecasts[2]) == len(forecasts[3]) == n_fcs + add_fcs - 1
        assert all([fc.end_time() == series.end_time() for fc in forecasts[:3]])
        assert forecasts[3].end_time() == series.end_time() - series.freq

    def test_retrain(self):
        """test historical_forecasts for an untrained model with different retrain values."""

        def helper_hist_forecasts(retrain_val, start):
            model = LinearRegressionModel(lags=4, output_chunk_length=4)
            return model.historical_forecasts(
                self.ts_passengers, start=start, retrain=retrain_val, verbose=False
            )

        def retrain_f_invalid(
            counter, pred_time, train_series, past_covariates, future_covariates
        ):
            return False

        def retrain_f_missing_arg(
            counter, train_series, past_covariates, future_covariates
        ):
            if len(train_series) % 2 == 0:
                return True
            else:
                return False

        def retrain_f_invalid_ouput_int(
            counter, pred_time, train_series, past_covariates, future_covariates
        ):
            return 1

        def retrain_f_invalid_ouput_str(
            counter, pred_time, train_series, past_covariates, future_covariates
        ):
            return "True"

        def retrain_f_valid(
            counter, pred_time, train_series, past_covariates, future_covariates
        ):
            # only retrain once in first iteration
            if pred_time == pd.Timestamp("1959-09-01 00:00:00"):
                return True
            else:
                return False

        def retrain_f_delayed_true(
            counter, pred_time, train_series, past_covariates, future_covariates
        ):
            if counter > 1:
                return True
            else:
                return False

        # test callable
        helper_hist_forecasts(retrain_f_valid, 0.9)
        # missing the `pred_time` positional argument
        expected_msg = "the Callable `retrain` must have a signature/arguments matching the following positional"
        with pytest.raises(ValueError) as error_msg:
            helper_hist_forecasts(retrain_f_missing_arg, 0.9)
        assert str(error_msg.value).startswith(expected_msg)
        # returning a non-bool value (int)
        expected_msg = "Return value of `retrain` must be bool, received <class 'int'>"
        with pytest.raises(ValueError) as error_msg:
            helper_hist_forecasts(retrain_f_invalid_ouput_int, 0.9)
        assert str(error_msg.value).startswith(expected_msg)
        # returning a non-bool value (str)
        expected_msg = "Return value of `retrain` must be bool, received <class 'str'>"
        with pytest.raises(ValueError) as error_msg:
            helper_hist_forecasts(retrain_f_invalid_ouput_str, 0.9)
        assert str(error_msg.value).startswith(expected_msg)
        # predict fails but model could have been trained before the predict round
        expected_msg = "`retrain` is `False` in the first train iteration at prediction point (in time)"
        with pytest.raises(ValueError) as error_msg:
            helper_hist_forecasts(retrain_f_delayed_true, 0.9)
        assert str(error_msg.value).startswith(expected_msg)
        # always returns False, treated slightly different than `retrain=False` and `retrain=0`
        with pytest.raises(ValueError) as error_msg:
            helper_hist_forecasts(retrain_f_invalid, 0.9)
        assert str(error_msg.value).startswith(expected_msg)

        # test int
        helper_hist_forecasts(10, 0.9)
        expected_msg = "Model has not been fit yet."
        # `retrain=0` with not-trained model, encountering directly a predictable time index
        with pytest.raises(ValueError) as error_msg:
            helper_hist_forecasts(0, 0.9)
        assert str(error_msg.value).startswith(expected_msg), str(error_msg.value)

        # test bool
        helper_hist_forecasts(True, 0.9)
        # `retrain=False` with not-trained model, encountering directly a predictable time index
        expected_msg = "The model has not been fitted yet, and `retrain` is ``False``."
        with pytest.raises(ValueError) as error_msg:
            helper_hist_forecasts(False, 0.9)
        assert str(error_msg.value).startswith(expected_msg)

        expected_start = pd.Timestamp("1949-10-01 00:00:00")
        # start before first trainable time index should still work
        res = helper_hist_forecasts(True, pd.Timestamp("1949-09-01 00:00:00"))
        assert res.time_index[0] == expected_start
        # start at first trainable time index should still work
        res = helper_hist_forecasts(True, expected_start)
        assert res.time_index[0] == expected_start
        # start at last trainable time index should still work
        expected_end = pd.Timestamp("1960-12-01 00:00:00")
        res = helper_hist_forecasts(True, expected_end)
        assert res.time_index[0] == expected_end

    @pytest.mark.parametrize("model_type", ["regression", "torch"])
    def test_predict_likelihood_parameters(self, model_type):
        """standard checks that historical forecasts work with direct likelihood parameter predictions
        with regression and torch models."""

        model = self.create_model(1, False, model_type=model_type)
        # skip torch models if not installed
        if model is None:
            return
        # model doesn't use likelihood
        with pytest.raises(ValueError):
            model.historical_forecasts(
                self.ts_pass_train,
                predict_likelihood_parameters=True,
            )

        model = self.create_model(1, model_type=model_type)
        # forecast_horizon > output_chunk_length doesn't work
        with pytest.raises(ValueError):
            model.historical_forecasts(
                self.ts_pass_train,
                predict_likelihood_parameters=True,
                forecast_horizon=2,
            )

        model = self.create_model(1, model_type=model_type)
        # num_samples != 1 doesn't work
        with pytest.raises(ValueError):
            model.historical_forecasts(
                self.ts_pass_train,
                predict_likelihood_parameters=True,
                forecast_horizon=1,
                num_samples=2,
            )

        n = 3
        target_name = self.ts_pass_train.components[0]
        qs_expected = ["q0.050", "q0.400", "q0.500", "q0.600", "q0.950"]
        qs_expected = pd.Index([target_name + "_" + q for q in qs_expected])
        # check that it works with retrain
        model = self.create_model(1, model_type=model_type)
        hist_fc = model.historical_forecasts(
            self.ts_pass_train,
            predict_likelihood_parameters=True,
            forecast_horizon=1,
            num_samples=1,
            start=len(self.ts_pass_train) - n,  # predict on last 10 steps
            retrain=True,
        )
        assert hist_fc.components.equals(qs_expected)
        assert len(hist_fc) == n

        # check for equal results between predict and hist fc without retraining
        model = self.create_model(1, model_type=model_type)
        model.fit(series=self.ts_pass_train[:-n])
        hist_fc = model.historical_forecasts(
            self.ts_pass_train,
            predict_likelihood_parameters=True,
            forecast_horizon=1,
            num_samples=1,
            start=len(self.ts_pass_train) - n,  # predict on last 10 steps
            retrain=False,
        )
        assert hist_fc.components.equals(qs_expected)
        assert len(hist_fc) == n

        preds = []
        for n_i in range(n):
            preds.append(
                model.predict(
                    n=1,
                    series=self.ts_pass_train[: -(n - n_i)],
                    predict_likelihood_parameters=True,
                )
            )
        preds = darts.concatenate(preds)
        np.testing.assert_array_almost_equal(
            preds.all_values(copy=False), hist_fc.all_values(copy=False)
        )

        # check equal results between predict and hist fc with higher output_chunk_length and horizon,
        # and last_points_only=False
        model = self.create_model(2, model_type=model_type)
        # we take one more training step so that model trained on ocl=1 has the same training samples
        # as model above
        model.fit(series=self.ts_pass_train[: -(n - 1)])
        hist_fc = model.historical_forecasts(
            self.ts_pass_train,
            predict_likelihood_parameters=True,
            forecast_horizon=2,
            num_samples=1,
            start=len(self.ts_pass_train) - n,  # predict on last 10 steps
            retrain=False,
            last_points_only=False,
            overlap_end=True,
        )
        # because of overlap_end, we get an additional prediction
        # generate the same predictions manually
        preds = []
        for n_i in range(n + 1):
            right = -(n - n_i) if n_i < 3 else len(self.ts_pass_train)
            preds.append(
                model.predict(
                    n=2,
                    series=self.ts_pass_train[:right],
                    predict_likelihood_parameters=True,
                )
            )
        for p, hfc in zip(preds, hist_fc):
            assert p.columns.equals(hfc.columns)
            assert p.time_index.equals(hfc.time_index)
            np.testing.assert_array_almost_equal(
                p.all_values(copy=False), hfc.all_values(copy=False)
            )
            assert len(hist_fc) == n + 1

    @pytest.mark.parametrize(
        "config",
        param_product([False, True], [True, False], [1, 2, 3]),
    )
    def test_probabilistic_optimized_hist_fc_regression(self, config):
        """Tests optimized probabilistic historical forecasts for regression models."""
        np.random.seed(42)
        lpo, multi_models, n = config
        ocl = 2
        q = [0.05, 0.50, 0.95]

        y = tg.linear_timeseries(length=20)
        y = y.stack(y + 1.0)
        y = [y, y]

        icl = 3
        model = LinearRegressionModel(
            lags=icl,
            output_chunk_length=ocl,
            likelihood="quantile",
            quantiles=q,
            multi_models=multi_models,
        )
        model.fit(y)
        # probabilistic forecasts non-optimized
        hfcs_no_opt = model.historical_forecasts(
            series=y,
            forecast_horizon=n,
            last_points_only=lpo,
            retrain=False,
            enable_optimization=False,
            num_samples=1000,
            stride=n,
        )
        # probabilistic forecasts optimized
        hfcs_opt = model.historical_forecasts(
            series=y,
            forecast_horizon=n,
            last_points_only=lpo,
            retrain=False,
            enable_optimization=True,
            num_samples=1000,
            stride=n,
        )
        if n <= ocl:
            # quantile forecasts optimized
            hfcs_opt_q = model.historical_forecasts(
                series=y,
                forecast_horizon=n,
                last_points_only=lpo,
                retrain=False,
                enable_optimization=True,
                predict_likelihood_parameters=True,
                stride=n,
            )
            if lpo:
                q_med = hfcs_opt_q[0].components[1::3].tolist()
            else:
                q_med = hfcs_opt_q[0][0].components[1::3].tolist()
                hfcs_opt_q = (
                    [concatenate(hfc) for hfc in hfcs_opt_q]
                    if hfcs_opt_q is not None
                    else hfcs_opt_q
                )
            hfcs_opt_q = (
                [hfc[q_med] for hfc in hfcs_opt_q]
                if hfcs_opt_q is not None
                else hfcs_opt_q
            )
        else:
            hfcs_opt_q = [None] * len(hfcs_opt)

        if not lpo:
            hfcs_opt = [concatenate(hfc) for hfc in hfcs_opt]
            hfcs_no_opt = [concatenate(hfc) for hfc in hfcs_no_opt]

        for hfc_opt, mean_opt_q, hfc_no_opt in zip(hfcs_opt, hfcs_opt_q, hfcs_no_opt):
            mean_opt = hfc_opt.all_values().mean(axis=2)
            mean_no_opt = hfc_no_opt.all_values().mean(axis=2)
            assert np.abs(mean_opt - mean_no_opt).max() < 0.1
            if mean_opt_q is not None:
                assert np.abs(mean_opt - mean_opt_q.values()).max() < 0.1

    def helper_manual_scaling_prediction(
        self,
        model,
        ts: dict[str, TimeSeries],
        hf_scaler: dict[str, Scaler],
        retrain: bool,
        end_idx: int,
        ocl: int,
        series_idx: int | None = None,
        train_length: int | None = None,
        val_length: int = 0,
    ):
        ts_copy = deepcopy(ts)
        hf_scaler_copy = deepcopy(hf_scaler)

        end_idx_ = end_idx
        if model.supports_transferable_series_prediction:
            end_idx_ -= val_length
        start_index_ = None if train_length is None else end_idx_ - train_length

        for ts_name in hf_scaler_copy:
            # train the fittable scaler without leaking data
            if isinstance(hf_scaler_copy[ts_name], FittableDataTransformer):
                if ts_name == "series":
                    tmp_ts = ts_copy[ts_name][start_index_:end_idx_]
                elif ts_name == "past_covariates":
                    tmp_ts = ts_copy[ts_name][:end_idx_]
                else:
                    # for future covariates, the scaler may access future information
                    tmp_ts = ts_copy[ts_name][
                        : end_idx_ + max(0, model.extreme_lags[5])
                    ]
                if retrain:
                    hf_scaler_copy[ts_name].fit(tmp_ts)
            # apply the scaler on the whole series
            ts_copy[ts_name] = hf_scaler_copy[ts_name].transform(
                ts_copy[ts_name], series_idx=series_idx
            )
        series = ts_copy.pop("series")
        train_series = series[start_index_:end_idx_]
        pred_series = series[:end_idx]
        if retrain:
            # completly reset model for reproducibility of the predict()
            model = model.untrained_model()
            model.fit(series=train_series, **ts_copy)

        # local model does not support the "series" argument in predict()
        if isinstance(model, LocalForecastingModel):
            pred = model.predict(n=ocl, **ts_copy)
        else:
            pred = model.predict(n=ocl, series=pred_series, **ts_copy)

        # scale back the forecasts
        if isinstance(hf_scaler_copy.get("series"), InvertibleDataTransformer):
            return hf_scaler_copy["series"].inverse_transform(
                pred, series_idx=series_idx
            )
        else:
            return pred

    def helper_compare_hf(self, ts_A, ts_B):
        """Helper method to compare all the entries between two historical forecasts"""
        type_ts_a = get_series_seq_type(ts_A)
        type_ts_b = get_series_seq_type(ts_B)

        assert type_ts_a == type_ts_b
        assert len(ts_A) == len(ts_B)

        if type_ts_a == SeriesType.SINGLE:
            ts_A = [[ts_A]]
            ts_B = [[ts_B]]
        elif type_ts_a == SeriesType.SEQ:
            ts_A = [ts_A]
            ts_B = [ts_B]

        for ts_a, ts_b in zip(ts_A, ts_B):
            for ts_a_, ts_b_ in zip(ts_a, ts_b):
                assert ts_a_.time_index.equals(ts_b_.time_index)
                np.testing.assert_almost_equal(
                    ts_a_.all_values(),
                    ts_b_.all_values(),
                )

    def helper_get_model_params(
        self, model_cls, series: dict, output_chunk_length: int
    ) -> dict:
        model_params = {}
        if TORCH_AVAILABLE and issubclass(model_cls, NLinearModel):
            model_params["input_chunk_length"] = 5
            model_params["output_chunk_length"] = output_chunk_length
            model_params["n_epochs"] = 1
            model_params["random_state"] = 123
            model_params = {
                **model_params,
                **tfm_kwargs,
            }
        elif issubclass(model_cls, LinearRegressionModel):
            model_params["lags"] = 5
            model_params["output_chunk_length"] = output_chunk_length
            if "past_covariates" in series:
                model_params["lags_past_covariates"] = 4
            if "future_covariates" in series:
                model_params["lags_future_covariates"] = [-3, -2]

        return model_params

    @pytest.mark.parametrize(
        "params",
        param_product(
            [
                (
                    {
                        "series": sine_univariate1 - 11,
                    },
                    {"series": Scaler(scaler=MaxAbsScaler())},
                ),
                (
                    {
                        "series": sine_univariate3 + 2,
                        "past_covariates": sine_univariate1 * 3 + 3,
                    },
                    {"past_covariates": Scaler()},
                ),
                (
                    {
                        "series": sine_univariate3 + 5,
                        "future_covariates": sine_univariate1 * (-4) + 3,
                    },
                    {"future_covariates": Scaler(scaler=MaxAbsScaler())},
                ),
                (
                    {
                        "series": sine_univariate3 * 2 + 7,
                        "past_covariates": sine_univariate1 + 2,
                        "future_covariates": sine_univariate2 + 3,
                    },
                    {"series": Scaler(), "past_covariates": Scaler()},
                ),
            ],
            [True, False],
            [True, False],
            [False, True],
            [False, True],
            models,
        ),
    )
    def test_historical_forecasts_with_scaler(self, params):
        """Apply manually the scaler on the target and covariates to compare with automatic scaling for both
        optimized and un-optimized historical forecasts
        """

        (
            (ts, hf_scaler),
            retrain,
            last_points_only,
            use_train_length,
            use_val_length,
            model_cls,
        ) = params
        if not retrain and (use_train_length or use_val_length):
            # cannot run hfc with retrain=False and train_length or val_length
            return
        ocl = 6
        model_params = self.helper_get_model_params(model_cls, ts, ocl)
        model = model_cls(**model_params)

        # minimum train and validation lengths
        train_length = model.min_train_series_length if use_train_length else None
        val_length = model._target_window_lengths[1] if use_val_length else 0

        # local models do not support historical forecast with retrain=False
        if isinstance(model, LocalForecastingModel) and not retrain:
            return
        # skip test when model does not support the covariate
        if ("past_covariates" in ts and not model.supports_past_covariates) or (
            "future_covariates" in ts and not model.supports_future_covariates
        ):
            return

        # pre-train on the entire unscaled target, overfitting/accuracy is not important
        if not retrain:
            model.fit(**ts)
            for ts_name in hf_scaler.keys():
                hf_scaler[ts_name].fit(ts[ts_name])

        hf_args = {
            "start": -ocl - 1,  # in order to get 2 forecasts since stride=1
            "start_format": "position",
            "forecast_horizon": ocl,
            "stride": 1,
            "retrain": retrain,
            "overlap_end": False,
            "last_points_only": last_points_only,
            "verbose": False,
            "train_length": train_length,
            "val_length": val_length,
            "enable_optimization": False,
        }
        # un-transformed series, scaler applied within the method
        hf_auto = model.historical_forecasts(
            **ts,
            **hf_args,
            data_transformers=hf_scaler,
        )

        hf_auto_pipeline = model.historical_forecasts(
            **ts,
            **hf_args,
            data_transformers={
                key_: Pipeline([val_]) for key_, val_ in hf_scaler.items()
            },
        )

        # verify that the results are identical when using single Scaler or a Pipeline
        assert len(hf_auto) == len(hf_auto_pipeline) == 2
        self.helper_compare_hf(hf_auto, hf_auto_pipeline)

        # optimized historical forecast since horizon_length <= ocl and retrain=False
        if not retrain:
            opti_hf_args = {**hf_args, **{"enable_optimization": True}}
            assert opti_hf_args["enable_optimization"]

            opti_hf_auto = model.historical_forecasts(
                **ts,
                **opti_hf_args,
                data_transformers=hf_scaler,
            )
            assert len(opti_hf_auto) == len(hf_auto) == 2
            self.helper_compare_hf(hf_auto, opti_hf_auto)

        # for 2nd to last historical forecast
        manual_hf_0 = self.helper_manual_scaling_prediction(
            model,
            ts,
            hf_scaler,
            retrain,
            -ocl - 1,
            ocl,
            train_length=train_length,
            val_length=val_length,
        )
        # for last historical forecast
        manual_hf_1 = self.helper_manual_scaling_prediction(
            model,
            ts,
            hf_scaler,
            retrain,
            -ocl,
            ocl,
            train_length=train_length,
            val_length=val_length,
        )

        # verify that automatic and manual pre-scaling produce identical forecasts
        if last_points_only:
            tmp_ts = TimeSeries.from_times_and_values(
                times=manual_hf_1.time_index[-2:],
                values=np.array([manual_hf_0.values()[-1], manual_hf_1.values()[-1]]),
                columns=manual_hf_0.components,
            )
            self.helper_compare_hf(tmp_ts, hf_auto)
        else:
            self.helper_compare_hf(hf_auto, [manual_hf_0, manual_hf_1])

    def test_historical_forecasts_with_scaler_errors(self, caplog):
        """Check that the appropriate exception is raised when providing incorrect parameters or the expected
        warning is display in the corner cases."""
        ocl = 2
        hf_args = {
            "start": -ocl - 1,
            "start_format": "position",
            "forecast_horizon": ocl,
            "verbose": False,
        }
        model = LinearRegressionModel(lags=5, output_chunk_length=ocl)
        model.fit(self.sine_univariate1)

        # retrain=False and unfitted data transformers
        with pytest.raises(ValueError) as err:
            model.historical_forecasts(
                **hf_args,
                series=self.sine_univariate1,
                data_transformers={"series": Scaler()},
                retrain=False,
            )
        assert str(err.value).startswith(
            "All the fittable entries in `data_transformers` must already be fitted when `retrain=False`, the "
        )

        # retrain=False, multiple series not matching the fitted data transformers dimensions
        with pytest.raises(ValueError) as err:
            model.historical_forecasts(
                **hf_args,
                series=[self.sine_univariate1] * 2,
                data_transformers={
                    "series": Scaler(global_fit=False).fit([self.sine_univariate1] * 3)
                },
                retrain=False,
            )
        assert str(err.value).startswith(
            "When multiple series are provided, their number should match the number of "
            "`TimeSeries` used to fit the data transformers `n=3`"
        )

        # retrain=True, multiple series and unfitted data transformers with global_fit=True
        expected_warning = (
            "When `retrain=True` and multiple series are provided, the fittable `data_transformers` "
            "are trained on each series independently (`global_fit=True` will be ignored)."
        )
        with caplog.at_level(logging.WARNING):
            model.historical_forecasts(
                **hf_args,
                series=[self.sine_univariate1, self.sine_univariate2],
                data_transformers={"series": Scaler(global_fit=True)},
                retrain=True,
            )
            assert expected_warning in caplog.text

        # data transformer (global_fit=False) prefitted on several series but only series is forecasted
        expected_warning = (
            "Provided only a single series, but at least one of the `data_transformers` "
            "that use `global_fit=False` was fitted on multiple `TimeSeries`."
        )
        with caplog.at_level(logging.WARNING):
            model.historical_forecasts(
                **hf_args,
                series=[self.sine_univariate2],
                data_transformers={
                    "series": Scaler(global_fit=False).fit([
                        self.sine_univariate1,
                        self.sine_univariate2,
                    ])
                },
                retrain=False,
            )
            assert expected_warning in caplog.text

    @pytest.mark.parametrize("params", param_product([True, False], [True, False]))
    def test_historical_forecasts_with_scaler_multiple_series(self, params):
        """Verify that the scaling in historical forecasts behave as expected when multiple series are used.

        The difference in behavior is caused by the difference in number of parameters when a scaler is fitted on
        a single series/multiple series with global_fit=True or with multplie series with global_fit=False.
        """
        retrain, global_fit = params
        # due to either of the argument, the scaler will have only one set of parameters
        unique_param_entry = retrain or global_fit
        ocl = 2
        hf_args = {
            "start": -ocl,
            "start_format": "position",
            "forecast_horizon": ocl,
            "last_points_only": False,
            "retrain": retrain,
            "verbose": False,
        }
        series = [self.sine_univariate1, self.sine_univariate2, self.sine_univariate3]

        model = LinearRegressionModel(lags=5, output_chunk_length=ocl)
        model.fit(series)

        def get_scaler(fit: bool):
            if fit:
                return Scaler(global_fit=global_fit).fit(series)
            else:
                return Scaler(global_fit=global_fit)

        # using all the series used to fit the scaler
        hf = model.historical_forecasts(
            **hf_args,
            series=series,
            data_transformers={"series": get_scaler(fit=True)},
        )
        manual_hf_0 = self.helper_manual_scaling_prediction(
            model,
            {"series": series[0]},
            {"series": get_scaler(fit=True)},
            retrain,
            -ocl,
            ocl,
            series_idx=None if unique_param_entry else 0,
        )
        manual_hf_1 = self.helper_manual_scaling_prediction(
            model,
            {"series": series[1]},
            {"series": get_scaler(fit=True)},
            retrain,
            -ocl,
            ocl,
            series_idx=None if unique_param_entry else 1,
        )
        manual_hf_2 = self.helper_manual_scaling_prediction(
            model,
            {"series": series[2]},
            {"series": get_scaler(fit=True)},
            retrain,
            -ocl,
            ocl,
            series_idx=None if unique_param_entry else 2,
        )
        self.helper_compare_hf(hf, [[manual_hf_0], [manual_hf_1], [manual_hf_2]])

        # scaler fit on 3 series, historical forecast only over the first one
        hf = model.historical_forecasts(
            **hf_args,
            series=series[0],
            data_transformers={"series": get_scaler(fit=True)},
        )
        manual_hf_0 = self.helper_manual_scaling_prediction(
            model,
            {"series": series[0]},
            {"series": get_scaler(fit=True)},
            retrain,
            -ocl,
            ocl,
        )
        self.helper_compare_hf(hf, [manual_hf_0])

        # scaler fit on 3 series, historical forecast only over the last one, causing a mismatch
        hf = model.historical_forecasts(
            **hf_args,
            series=series[2],
            data_transformers={"series": get_scaler(fit=True)},
        )
        # note that the series_idx is not specified, only the first transformer is used (instead of the 3rd)
        manual_hf_2 = self.helper_manual_scaling_prediction(
            model,
            {"series": series[2]},
            {"series": get_scaler(fit=True)},
            retrain,
            -ocl,
            ocl,
        )
        self.helper_compare_hf(hf, [manual_hf_2])

        # data_transformers are not pre-fitted
        if retrain:
            hf = model.historical_forecasts(
                **hf_args,
                series=series,
                data_transformers={"series": get_scaler(fit=False)},
            )
            manual_hf_0 = self.helper_manual_scaling_prediction(
                model,
                {"series": series[0]},
                {"series": get_scaler(fit=False)},
                retrain,
                -ocl,
                ocl,
            )
            manual_hf_1 = self.helper_manual_scaling_prediction(
                model,
                {"series": series[1]},
                {"series": get_scaler(fit=False)},
                retrain,
                -ocl,
                ocl,
            )
            manual_hf_2 = self.helper_manual_scaling_prediction(
                model,
                {"series": series[2]},
                {"series": get_scaler(fit=False)},
                retrain,
                -ocl,
                ocl,
            )
            self.helper_compare_hf(hf, [[manual_hf_0], [manual_hf_1], [manual_hf_2]])

    @pytest.mark.parametrize(
        "model_type,enable_optimization",
        param_product(["regression", "torch"], [True, False]),
    )
    def test_fit_kwargs(self, model_type, enable_optimization):
        """check that the parameters provided in fit_kwargs are correctly processed"""
        valid_fit_kwargs = {"max_samples_per_ts": 3}
        invalid_fit_kwargs = {"series": self.ts_pass_train}
        unsupported_fit_kwargs = {"unsupported": "unsupported"}

        n = 2
        model = self.create_model(1, use_ll=False, model_type=model_type)

        # torch not available
        if model is None:
            return

        model.fit(series=self.ts_pass_train[:-n])

        # supported argument
        hist_fc = model.historical_forecasts(
            self.ts_pass_train,
            forecast_horizon=1,
            num_samples=1,
            start=len(self.ts_pass_train) - n,
            retrain=True,
            enable_optimization=enable_optimization,
            fit_kwargs=valid_fit_kwargs,
        )

        assert hist_fc.components.equals(self.ts_pass_train.components)
        assert len(hist_fc) == n

        # passing unsupported argument
        with pytest.raises(TypeError):
            hist_fc = model.historical_forecasts(
                self.ts_pass_train,
                forecast_horizon=1,
                start=len(self.ts_pass_train) - n,
                retrain=True,
                enable_optimization=enable_optimization,
                fit_kwargs=unsupported_fit_kwargs,
            )

        # passing hist_fc parameters in fit_kwargs, with retrain=False
        hist_fc = model.historical_forecasts(
            self.ts_pass_train,
            forecast_horizon=1,
            start=len(self.ts_pass_train) - n,
            retrain=False,
            enable_optimization=enable_optimization,
            fit_kwargs=invalid_fit_kwargs,
        )

        assert hist_fc.components.equals(self.ts_pass_train.components)
        assert len(hist_fc) == n

        # passing hist_fc parameters in fit_kwargs, interfering with the logic
        with pytest.raises(ValueError) as msg:
            model.historical_forecasts(
                self.ts_pass_train,
                forecast_horizon=1,
                start=len(self.ts_pass_train) - n,
                retrain=True,
                enable_optimization=enable_optimization,
                fit_kwargs=invalid_fit_kwargs,
            )
        assert str(msg.value).startswith(
            "The following parameters cannot be passed in `fit_kwargs`"
        )

    @pytest.mark.parametrize(
        "model_type,enable_optimization",
        param_product(["regression", "torch"], [True, False]),
    )
    def test_predict_kwargs(self, model_type, enable_optimization):
        """check that the parameters provided in predict_kwargs are correctly processed"""
        invalid_predict_kwargs = {"predict_likelihood_parameters": False}
        unsupported_predict_kwargs = {"unsupported": "unsupported"}
        if model_type == "regression":
            valid_predict_kwargs = {}
        else:
            valid_predict_kwargs = {"batch_size": 10}

        n = 2
        model = self.create_model(1, use_ll=False, model_type=model_type)

        # torch not available
        if model is None:
            return

        model.fit(series=self.ts_pass_train[:-n])

        # supported argument
        hist_fc = model.historical_forecasts(
            self.ts_pass_train,
            forecast_horizon=1,
            start=len(self.ts_pass_train) - n,
            retrain=False,
            enable_optimization=enable_optimization,
            predict_kwargs=valid_predict_kwargs,
        )

        assert hist_fc.components.equals(self.ts_pass_train.components)
        assert len(hist_fc) == n

        # passing unsupported prediction argument
        with pytest.raises(TypeError):
            hist_fc = model.historical_forecasts(
                self.ts_pass_train,
                forecast_horizon=1,
                start=len(self.ts_pass_train) - n,
                retrain=False,
                enable_optimization=enable_optimization,
                predict_kwargs=unsupported_predict_kwargs,
            )

        # passing hist_fc parameters in predict_kwargs, interfering with the logic
        with pytest.raises(ValueError) as msg:
            hist_fc = model.historical_forecasts(
                self.ts_pass_train,
                forecast_horizon=1,
                start=len(self.ts_pass_train) - n,
                retrain=False,
                enable_optimization=enable_optimization,
                predict_kwargs=invalid_predict_kwargs,
            )
        assert str(msg.value).startswith(
            "The following parameters cannot be passed in `predict_kwargs`"
        )

    @pytest.mark.parametrize(
        "config",
        param_product(["regression", "torch"], [True, False], [True, False]),
    )
    def test_sample_weight(self, config):
        """check that passing sample weights work and that it yields different results than without sample weights."""
        model_type, manual_weight, multi_series = config
        ts = self.ts_pass_train
        if manual_weight:
            sample_weight = np.linspace(0, 1, len(ts))
            sample_weight = ts.with_values(np.expand_dims(sample_weight, -1))
        else:
            sample_weight = "linear"

        if multi_series:
            ts = [ts] * 2
            sample_weight = [sample_weight] * 2 if manual_weight else sample_weight

        model_kwargs = (
            {"n_epochs": 3, "optimizer_kwargs": {"lr": 0.1}}
            if model_type == "torch"
            else {}
        )
        model = self.create_model(
            1, use_ll=False, model_type=model_type, **model_kwargs
        )

        # torch not available
        if model is None:
            return

        start_kwargs = {"start": -1, "start_format": "position"}
        hfc_non_weighted = model.historical_forecasts(series=ts, **start_kwargs)

        model = self.create_model(1, use_ll=False, model_type=model_type)
        hfc_weighted = model.historical_forecasts(
            series=ts, sample_weight=sample_weight, **start_kwargs
        )

        if not multi_series:
            hfc_weighted = [hfc_weighted]
            hfc_non_weighted = [hfc_non_weighted]

        # check that the predictions are different
        for hfc_nw, hfc_w in zip(hfc_non_weighted, hfc_weighted):
            with pytest.raises(AssertionError):
                np.testing.assert_array_almost_equal(
                    hfc_w.all_values(), hfc_nw.all_values()
                )

        if manual_weight:
            if multi_series:
                sample_weight[1] = sample_weight[1][1:]
                invalid_idx = 1
            else:
                sample_weight = sample_weight[:-1]
                invalid_idx = 0

            with pytest.raises(ValueError) as err:
                _ = model.historical_forecasts(
                    series=ts, sample_weight=sample_weight, **start_kwargs
                )
            assert (
                str(err.value)
                == f"`sample_weight` at series index {invalid_idx} must contain "
                f"at least all times of the corresponding target `series`."
            )

    def test_historical_forecast_additional_sanity_checks(self):
        model = LinearRegressionModel(lags=1)

        # `stride <= 0`
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=self.ts_pass_train,
                stride=0,
            )
        assert str(err.value) == "`stride` must be a positive integer."

        # invalid `start_format`
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=self.ts_pass_train,
                start=0.5,
                start_format="invalid",
            )
        assert str(err.value).startswith(
            "`start_format` must be one of ['position', 'value']. Received 'invalid'."
        )

        # `data_transformers` must be a dict
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=self.ts_pass_train,
                data_transformers=Scaler(),
            )
        assert str(err.value) == (
            "`data_transformers` must be either `None` or a dictionary."
        )

        # `data_transformers` keys must be supported
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=self.ts_pass_train,
                data_transformers={"invalid_key": Scaler()},
            )
        assert str(err.value).startswith(
            "The keys supported by `data_transformers` are"
        )

        # `start_format="position"` but `start` is not `int`
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=self.ts_pass_train,
                start=pd.Timestamp("01-01-2020"),
                start_format="position",
            )
        assert str(err.value).startswith(
            "Since `start_format='position'`, `start` must be an integer, received"
        )

        # cannot specify `val_length` and a validation set in `fit_kwargs`
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=self.ts_pass_train,
                retrain=True,
                val_length=1,
                fit_kwargs={"val_series": self.ts_pass_train},
            )
        assert str(err.value).startswith(
            "`val_length` must be `0` when `val_series` is provided in `fit_kwargs`."
        )

        # `retrain` has unexpected type
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=self.ts_pass_train,
                retrain="1",
            )
        assert str(err.value).startswith(
            "`retrain` must be either `bool`, positive `int`"
        )

        # `retrain` fn is False in first iteration and model has not been fit
        def retrain_fn(
            counter, pred_time, train_series, past_covariates, future_covariates
        ):
            return False

        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=self.ts_pass_train,
                retrain=retrain_fn,
            )
        assert str(err.value).startswith(
            "`retrain` is `False` in the first train iteration at prediction point"
        )

        model.fit(self.ts_pass_train)
        # `retrain=False` but `train_length` is not None
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=self.ts_pass_train,
                retrain=False,
                train_length=1,
            )
        assert str(err.value).startswith(
            "Cannot use `train_length` with `retrain=False`."
        )

        # `retrain=False` but `val_length` larger than 0
        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=self.ts_pass_train,
                retrain=False,
                val_length=1,
            )
        assert str(err.value).startswith(
            "Cannot use `val_length` with `retrain=False`."
        )

    @pytest.mark.parametrize(
        "config",
        param_product(
            [False, True],
            [True, False],
            [True, False],
            [1, 3],
            [
                3,  # horizon < ocl
                5,  # horizon == ocl
                7,  # horizon > ocl -> autoregression
            ],
            [False, True],
            [False, True],
            [0, 1],
        ),
    )
    def test_conformal_historical_forecasts(self, config):
        """Tests historical forecasts output naive conformal model with last points only, covariates, stride,
        different horizons and overlap end.
        Tests that the returned dimensions, lengths and start / end times are correct.
        """
        (
            use_covs,
            last_points_only,
            overlap_end,
            stride,
            horizon,
            use_int_idx,
            use_multi_series,
            ocs,
        ) = config
        q = [0.1, 0.5, 0.9]
        pred_lklp = {"num_samples": 1, "predict_likelihood_parameters": True}
        # compute minimum series length to generate n forecasts
        icl = 3
        ocl = 5
        horizon_ocs = horizon + ocs
        min_len_val_series = icl + horizon_ocs + int(not overlap_end) * horizon_ocs
        n_forecasts = 3
        # get train and val series of that length
        series = self.ts_pass_val[: min_len_val_series + n_forecasts - 1]
        if use_int_idx:
            series = TimeSeries.from_values(
                values=series.all_values(),
                columns=series.columns,
            )
        # check that too short input raises error
        series_too_short = series[:-n_forecasts]

        # optionally, generate covariates
        if use_covs:
            pc = tg.gaussian_timeseries(
                start=series.start_time(),
                end=series.end_time() + max(0, horizon - ocl) * series.freq,
                freq=series.freq,
            )
            fc = tg.gaussian_timeseries(
                start=series.start_time(),
                end=series.end_time() + (max(ocl, horizon) + ocs) * series.freq,
                freq=series.freq,
            )
        else:
            pc, fc = None, None

        # first train the ForecastingModel
        model_kwargs = (
            {}
            if not use_covs
            else {"lags_past_covariates": icl, "lags_future_covariates": (icl, ocl)}
        )
        forecasting_model = LinearRegressionModel(
            lags=icl, output_chunk_length=ocl, output_chunk_shift=ocs, **model_kwargs
        )
        forecasting_model.fit(series, past_covariates=pc, future_covariates=fc)

        # add an offset and rename columns in second series to make sure that conformal hist fc works as expected
        if use_multi_series:
            series = [
                series,
                (series + 10).shift(1).with_columns_renamed(series.columns, "test_col"),
            ]
            pc = [pc, pc.shift(1)] if pc is not None else None
            fc = [fc, fc.shift(1)] if fc is not None else None

        # conformal model
        model = ConformalNaiveModel(forecasting_model, quantiles=q)

        hfc_kwargs = dict(
            {
                "retrain": False,
                "last_points_only": last_points_only,
                "overlap_end": overlap_end,
                "stride": stride,
                "forecast_horizon": horizon,
            },
            **pred_lklp,
        )
        # cannot perform auto regression with output chunk shift
        if ocs and horizon > ocl:
            with pytest.raises(ValueError) as exc:
                _ = model.historical_forecasts(
                    series=series,
                    past_covariates=pc,
                    future_covariates=fc,
                    **hfc_kwargs,
                )
            assert str(exc.value).startswith("Cannot perform auto-regression")
            return

        # compute conformal historical forecasts
        hist_fct = model.historical_forecasts(
            series=series, past_covariates=pc, future_covariates=fc, **hfc_kwargs
        )
        # raises error with too short target series
        with pytest.raises(ValueError) as exc:
            _ = model.historical_forecasts(
                series=series_too_short,
                past_covariates=pc,
                future_covariates=fc,
                **hfc_kwargs,
            )
        assert str(exc.value).startswith(
            "Could not build the minimum required calibration input with the provided `series`"
        )

        if not isinstance(series, list):
            series = [series]
            hist_fct = [hist_fct]

        for (
            series_,
            hfc,
        ) in zip(series, hist_fct):
            if not isinstance(hfc, list):
                hfc = [hfc]

            n_preds_with_overlap = (
                len(series_)
                - icl  # input for first prediction
                - horizon_ocs  # skip first forecasts to avoid look-ahead bias
                + 1  # minimum one forecast
            )
            if not last_points_only:
                # last points only = False gives a list of forecasts per input series
                # where each forecast contains the predictions over the entire horizon
                n_pred_series_expected = n_preds_with_overlap
                n_pred_points_expected = horizon
                first_ts_expected = series_.time_index[icl] + series_.freq * (
                    horizon_ocs + ocs
                )
                last_ts_expected = series_.end_time() + series_.freq * horizon_ocs
                # no overlapping means less predictions
                if not overlap_end:
                    n_pred_series_expected -= horizon_ocs
            else:
                # last points only = True gives one contiguous time series per input series
                # with only predictions from the last point in the horizon
                n_pred_series_expected = 1
                n_pred_points_expected = n_preds_with_overlap
                first_ts_expected = series_.time_index[icl] + series_.freq * (
                    horizon_ocs + ocs + horizon - 1
                )
                last_ts_expected = series_.end_time() + series_.freq * horizon_ocs
                # no overlapping means less predictions
                if not overlap_end:
                    n_pred_points_expected -= horizon_ocs

            # no overlapping means less predictions
            if not overlap_end:
                last_ts_expected -= series_.freq * horizon_ocs

            # adapt based on stride
            if stride > 1:
                if not last_points_only:
                    n_pred_series_expected = n_pred_series_expected // stride + int(
                        n_pred_series_expected % stride
                    )
                else:
                    n_pred_points_expected = n_pred_points_expected // stride + int(
                        n_pred_points_expected % stride
                    )
                first_ts_expected = hfc[0].start_time()
                last_ts_expected = hfc[-1].end_time()

            cols_excpected = likelihood_component_names(
                series_.columns, quantile_names(q)
            )
            # check length match between optimized and default hist fc
            assert len(hfc) == n_pred_series_expected
            # check hist fc start
            assert hfc[0].start_time() == first_ts_expected
            # check hist fc end
            assert hfc[-1].end_time() == last_ts_expected
            for hfc_ in hfc:
                assert hfc_.columns.tolist() == cols_excpected
                assert len(hfc_) == n_pred_points_expected

    @pytest.mark.parametrize(
        "config",
        param_product(
            [False, True],
            [None, 1, 2],
            [False, True],
            ["value", "position"],
            [False, True],
            [False, True],
            [0, 1],
        ),
    )
    def test_conformal_historical_start_cal_length(self, config):
        """Tests naive conformal model historical forecasts without `cal_stride`."""
        (
            last_points_only,
            cal_length,
            use_start,
            start_format,
            use_int_idx,
            use_multi_series,
            ocs,
        ) = config
        q = [0.1, 0.5, 0.9]
        pred_lklp = {"num_samples": 1, "predict_likelihood_parameters": True}
        # compute minimum series length to generate n forecasts
        icl = 3
        ocl = 5
        horizon = 5
        horizon_ocs = horizon + ocs
        add_cal_length = cal_length - 1 if cal_length is not None else 0
        add_start = 2 * int(use_start)
        min_len_val_series = icl + 2 * horizon_ocs + add_cal_length + add_start
        n_forecasts = 3
        # get train and val series of that length
        series = self.ts_pass_val[: min_len_val_series + n_forecasts - 1]

        if use_int_idx:
            series = TimeSeries.from_values(
                values=series.all_values(),
                columns=series.columns,
            )

        # first train the ForecastingModel
        forecasting_model = LinearRegressionModel(
            lags=icl,
            output_chunk_length=ocl,
            output_chunk_shift=ocs,
        )
        forecasting_model.fit(series)

        # optionally compute the start as a positional index
        start_position = icl + horizon_ocs + add_cal_length + add_start
        start = None
        if use_start:
            if start_format == "value":
                start = series.time_index[start_position]
            else:
                start = start_position

        # add an offset and rename columns in second series to make sure that conformal hist fc works as expected
        if use_multi_series:
            series = [
                series,
                (series + 10).shift(1).with_columns_renamed(series.columns, "test_col"),
            ]

        # compute conformal historical forecasts (skips some of the first forecasts to get minimum required cal set)
        model = ConformalNaiveModel(
            forecasting_model, quantiles=q, cal_length=cal_length
        )
        hist_fct = model.historical_forecasts(
            series=series,
            retrain=False,
            start=start,
            start_format=start_format,
            last_points_only=last_points_only,
            forecast_horizon=horizon,
            overlap_end=False,
            **pred_lklp,
        )

        if not isinstance(series, list):
            series = [series]
            hist_fct = [hist_fct]

        for idx, (
            series_,
            hfc,
        ) in enumerate(zip(series, hist_fct)):
            if not isinstance(hfc, list):
                hfc = [hfc]

            # multi series: second series is shifted by one time step (+/- idx);
            # start_format = "value" requires a shift
            add_start_series_2 = idx * int(use_start) * int(start_format == "value")

            n_preds_without_overlap = (
                len(series_)
                - icl  # input for first prediction
                - horizon_ocs  # skip first forecasts to avoid look-ahead bias
                - horizon_ocs  # cannot compute with `overlap_end=False`
                + 1  # minimum one forecast
                - add_cal_length  # skip based on train length
                - add_start  # skip based on start
                + add_start_series_2  # skip based on start if second series
            )
            if not last_points_only:
                n_pred_series_expected = n_preds_without_overlap
                n_pred_points_expected = horizon
                # seconds series is shifted by one time step (- idx)
                first_ts_expected = series_.time_index[
                    start_position - add_start_series_2 + ocs
                ]
                last_ts_expected = series_.end_time()
            else:
                n_pred_series_expected = 1
                n_pred_points_expected = n_preds_without_overlap
                # seconds series is shifted by one time step (- idx)
                first_ts_expected = (
                    series_.time_index[start_position - add_start_series_2]
                    + (horizon_ocs - 1) * series_.freq
                )
                last_ts_expected = series_.end_time()

            cols_excpected = likelihood_component_names(
                series_.columns, quantile_names(q)
            )
            # check historical forecasts dimensions
            assert len(hfc) == n_pred_series_expected
            # check hist fc start
            assert hfc[0].start_time() == first_ts_expected
            # check hist fc end
            assert hfc[-1].end_time() == last_ts_expected
            for hfc_ in hfc:
                assert hfc_.columns.tolist() == cols_excpected
                assert len(hfc_) == n_pred_points_expected

    @pytest.mark.parametrize(
        "config",
        param_product(
            [False, True], [None, 2], ["value", "position"], [2, 4], [1, 2], [0, 1]
        ),
    )
    def test_conformal_historical_forecast_start_stride(self, caplog, config):
        """Tests naive conformal model with `start` being the first forecastable index is identical to a start
        before forecastable index (including stride, cal stride).
        """
        (
            last_points_only,
            cal_length,
            start_format,
            stride,
            cal_stride,
            ocs,
        ) = config
        q = [0.1, 0.5, 0.9]
        pred_lklp = {"num_samples": 1, "predict_likelihood_parameters": True}
        # compute minimum series length to generate n forecasts
        icl = 3
        ocl = 5
        horizon = 2

        # the position of the first conformal forecast start point without look-ahead bias; assuming min cal_length=1
        horizon_ocs = math.ceil((horizon + ocs) / cal_stride) * cal_stride
        # adjust by the number of calibration examples
        add_cal_length = cal_stride * (cal_length - 1) if cal_length is not None else 0
        # the minimum series length is the sum of the above, plus the length of one forecast (horizon + ocs)
        min_len_val_series = icl + horizon_ocs + add_cal_length + horizon + ocs
        n_forecasts = 3
        # to get `n_forecasts` with `stride`, we need more points
        n_forecasts_stride = stride * n_forecasts - int(1 % stride > 0)
        # get train and val series of that length
        series = tg.linear_timeseries(
            length=min_len_val_series + n_forecasts_stride - 1
        )

        # first train the ForecastingModel
        forecasting_model = LinearRegressionModel(
            lags=icl,
            output_chunk_length=ocl,
            output_chunk_shift=ocs,
        )
        forecasting_model.fit(series)

        # optionally compute the start as a positional index
        start_position = icl + horizon_ocs + add_cal_length
        if start_format == "value":
            start = series.time_index[start_position]
            start_too_early = series.time_index[start_position - 1]
            start_too_early_stride = series.time_index[start_position - stride]
        else:
            start = start_position
            start_too_early = start_position - 1
            start_too_early_stride = start_position - stride
        start_first_fc = series.time_index[start_position] + series.freq * (
            horizon + ocs - 1 if last_points_only else ocs
        )
        too_early_warn_exp = "is before the first predictable/trainable historical"

        hfc_params = {
            "series": series,
            "retrain": False,
            "start_format": start_format,
            "stride": stride,
            "last_points_only": last_points_only,
            "forecast_horizon": horizon,
        }
        # compute regular historical forecasts
        hist_fct_all = forecasting_model.historical_forecasts(start=start, **hfc_params)
        assert len(hist_fct_all) == n_forecasts
        assert hist_fct_all[0].start_time() == start_first_fc
        assert (
            hist_fct_all[1].start_time() - stride * series.freq
            == hist_fct_all[0].start_time()
        )

        # compute conformal historical forecasts (starting at first possible conformal forecast)
        model = ConformalNaiveModel(
            forecasting_model, quantiles=q, cal_length=cal_length, cal_stride=cal_stride
        )
        with caplog.at_level(logging.WARNING):
            hist_fct = model.historical_forecasts(
                start=start, **hfc_params, **pred_lklp
            )
            assert too_early_warn_exp not in caplog.text
        caplog.clear()
        assert len(hist_fct) == len(hist_fct_all)
        assert hist_fct_all[0].start_time() == hist_fct[0].start_time()
        assert (
            hist_fct[1].start_time() - stride * series.freq == hist_fct[0].start_time()
        )

        # start one earlier gives warning
        with caplog.at_level(logging.WARNING):
            _ = model.historical_forecasts(
                start=start_too_early, **hfc_params, **pred_lklp
            )
            assert too_early_warn_exp in caplog.text
        caplog.clear()

        # starting stride before first valid start, gives identical results
        hist_fct_too_early = model.historical_forecasts(
            start=start_too_early_stride, **hfc_params, **pred_lklp
        )
        assert hist_fct_too_early == hist_fct

    @pytest.mark.parametrize(
        "config",
        param_product(
            [
                # doesn't support val set, and no transferable series for prediction
                (NaiveSeasonal, {"K": 3}),
                # doesn't support val set, global model (multi series)
                (LinearRegressionModel, {"lags": 3, "output_chunk_length": 2}),
                # supports val set, global model (multi series)
            ]
            + (
                [
                    # doesn't support val set, supports transferable series for prediction
                    (AutoARIMA, {}),
                ]
                if SF_AVAILABLE
                else []
            )
            + (
                [
                    # supports val set, global model (multi series)
                    (
                        NLinearModel,
                        {
                            "input_chunk_length": 3,
                            "output_chunk_length": 2,
                            "n_epochs": 1,
                            **tfm_kwargs,
                        },
                    ),
                ]
                if TORCH_AVAILABLE
                else []
            )
            + (
                [
                    (
                        XGBModel,
                        {
                            "lags": 3,
                            "output_chunk_length": 2,
                            "output_chunk_shift": 1,
                            **xgb_test_params,
                        },
                    ),
                ]
                if XGB_AVAILABLE
                else []
            ),
            [False, True],
        ),
    )
    def test_val_length(self, config, caplog):
        """Tests that `val_length` is correctly handled for models with different validation requirements."""
        (model_cls, kwargs), use_covariates = config
        model = model_cls(**kwargs)
        ocs = model.output_chunk_shift
        ocl = model.output_chunk_length or 0
        horizon = ocl + 2 if not ocs else ocl

        min_val_length = model._target_window_lengths[1]
        assert min_val_length == ocs + ocl

        # number of steps to generate two forecasts (with minimum val_length and `overlap_end=False`)
        n_steps = (
            model.min_train_series_length + horizon + ocs + (min_val_length or 1) + 1
        )
        series = tg.linear_timeseries(length=n_steps)

        pc, fc = None, None
        if use_covariates and model.supports_past_covariates:
            pc = series
        if use_covariates and model.supports_future_covariates:
            fc = tg.linear_timeseries(length=n_steps + ocs + horizon)

        if model.supports_sample_weight:
            sample_weight = tg.constant_timeseries(length=n_steps)
        else:
            sample_weight = None

        model.fit(series)

        with pytest.raises(ValueError) as err:
            _ = model.historical_forecasts(
                series=series,
                past_covariates=pc,
                future_covariates=fc,
                sample_weight=sample_weight,
                forecast_horizon=horizon,
                val_length=-1,
                overlap_end=False,
            )
        assert str(err.value) == "`val_length` must be a non-negative integer."

        # must be at least output_chunk_length + output_chunk_shift (one valid output window)
        if min_val_length > 0:
            with pytest.raises(ValueError) as err:
                _ = model.historical_forecasts(
                    series=series,
                    past_covariates=pc,
                    future_covariates=fc,
                    sample_weight=sample_weight,
                    forecast_horizon=horizon,
                    val_length=min_val_length - 1,
                    overlap_end=False,
                )
            assert str(err.value).startswith(
                f"`val_length` is too small for the validation requirements of this model. Must be `>={min_val_length}`"
            )

        # use minimum val length for model's supporting val set, and 1 otherwise
        val_length = min_val_length or 1
        # with the minimum val length, we can generate two forecasts
        with caplog.at_level(logging.WARNING):
            forecast = model.historical_forecasts(
                series=series,
                past_covariates=pc,
                future_covariates=fc,
                sample_weight=sample_weight,
                forecast_horizon=horizon,
                val_length=val_length,
                overlap_end=False,
                last_points_only=False,
            )
            warning_expected = (
                "`val_length` is ignored (no validation set will be created)"
            )
            if not model.supports_transferable_series_prediction:
                assert warning_expected in caplog.text
            else:
                assert warning_expected not in caplog.text
        caplog.clear()

        theoretical_forecast_length = (
            n_steps
            - model.min_train_series_length  # because we train
            - val_length  # because we have overlap_end = False
            - horizon  # because we forecast at least one horizon
            - ocs  # because we have output_chunk_shift
            + 1  # because we include the first element
        )
        assert len(forecast) == theoretical_forecast_length == 2
        assert (
            forecast[0].start_time()
            == series.time_index[-(theoretical_forecast_length + (horizon - 1))]
        )

        # increasing val length reduces the number of forecasts
        forecast = model.historical_forecasts(
            series=series,
            past_covariates=pc,
            future_covariates=fc,
            sample_weight=sample_weight,
            forecast_horizon=horizon,
            val_length=val_length + 1,
            overlap_end=False,
            last_points_only=False,
        )
        theoretical_forecast_length -= 1
        assert len(forecast) == theoretical_forecast_length
        assert (
            forecast[0].start_time()
            == series.time_index[-(theoretical_forecast_length + (horizon - 1))]
        )

        intercepted_fit_args = []

        def intercept_fit_args(*args, **kwargs):
            intercepted_fit_args.append({"args": args, "kwargs": kwargs})
            return model

        # target is categorical by default for classifiers supporting it
        with (
            patch.object(model.__class__, "fit", side_effect=intercept_fit_args),
            patch.object(model.__class__, "predict", side_effect=series[:horizon]),
        ):
            _ = model.historical_forecasts(
                series=series,
                past_covariates=pc,
                future_covariates=fc,
                sample_weight=sample_weight,
                forecast_horizon=horizon,
                val_length=val_length + 1,
                overlap_end=False,
                last_points_only=False,
            )

            expected_val_set = model._supports_val_series
            expected_val_pc = expected_val_set and pc is not None
            expected_val_fc = expected_val_set and fc is not None
            expected_val_sw = expected_val_set and sample_weight is not None
            for call in intercepted_fit_args:
                has_val_series = call["kwargs"].get("val_series") is not None
                has_val_pc = call["kwargs"].get("val_past_covariates") is not None
                has_val_fc = call["kwargs"].get("val_future_covariates") is not None
                has_val_sw = call["kwargs"].get("val_sample_weight") is not None
                assert has_val_series is expected_val_set
                assert has_val_pc is expected_val_pc
                assert has_val_fc is expected_val_fc
                assert has_val_sw is expected_val_sw

    @pytest.mark.parametrize(
        "config",
        param_product(["past", "future", "none"], [1, 2], [0, 1], [0, 1]),
    )
    def test_train_length_warnings(self, config, caplog):
        """Tests that `train_length` raises correct warning for models with input requirements and shorter
        covariates."""
        covariates_type, ocl, ocs, train_length_longer = config
        if covariates_type == "past":
            kwargs = {"lags_past_covariates": 10}
        elif covariates_type == "future":
            kwargs = {"lags_future_covariates": (0, 9)}
        else:
            kwargs = {}
        horizon = ocl

        model = LinearRegressionModel(
            lags=1, output_chunk_length=ocl, output_chunk_shift=ocs, **kwargs
        )

        if covariates_type == "none":
            add_length = 0
        else:
            # + 9 as lags_past/future_covariates look 9 steps further back / ahead than target lags
            add_length = 9 + (ocs if covariates_type == "future" else 0)
        series = tg.linear_timeseries(length=model.min_train_series_length + add_length)

        if covariates_type != "none":
            kwargs = {f"{covariates_type}_covariates": series}
        else:
            kwargs = {}
        with caplog.at_level(logging.WARNING):
            preds = model.historical_forecasts(
                series=series,
                train_length=model.min_train_series_length + train_length_longer,
                overlap_end=True,
                forecast_horizon=horizon,
                **kwargs,
            )
            assert len(preds) == 1
            assert ("`train_length` is too large" in caplog.text) is bool(
                train_length_longer
            )
            if covariates_type == "past":
                # the current past covariates make predictions start at the end of the series
                assert (
                    preds.start_time()
                    == series.end_time() + (horizon + ocs) * series.freq
                )
            else:
                # the current future covariates make predictions start towards the beginning of the series
                assert preds.start_time() == (
                    series.start_time()
                    + (model.min_train_series_length + horizon - 1 + ocs) * series.freq
                )
        caplog.clear()

    @pytest.mark.parametrize(
        "config",
        param_product(["past", "future", "none"], [1, 2], [0, 1], [0, 1]),
    )
    def test_val_length_warnings(self, config, caplog):
        """Tests that `val_length` raises correct warning for models with input requirements and shorter covariates."""
        covariates_type, ocl, ocs, val_length_longer = config
        if covariates_type == "past":
            kwargs = {"lags_past_covariates": 10}
        elif covariates_type == "future":
            kwargs = {"lags_future_covariates": (0, 9)}
        else:
            kwargs = {}
        horizon = ocl

        model = LinearRegressionModel(
            lags=1, output_chunk_length=ocl, output_chunk_shift=ocs, **kwargs
        )

        if covariates_type == "none":
            add_length = 0
        else:
            # + 9 as lags_past/future_covariates look 9 steps further back / ahead than target lags
            add_length = 9 + (ocs if covariates_type == "future" else 0)

        # minimum requirements for val_length is one output window
        min_val_length = model._target_window_lengths[1]
        add_length += min_val_length

        series = tg.linear_timeseries(length=model.min_train_series_length + add_length)

        if covariates_type != "none":
            kwargs = {f"{covariates_type}_covariates": series}
        else:
            kwargs = {}
        with caplog.at_level(logging.WARNING):
            preds = model.historical_forecasts(
                series=series,
                val_length=min_val_length + val_length_longer,
                overlap_end=True,
                forecast_horizon=horizon,
                **kwargs,
            )
            assert ("`val_length` is too large" in caplog.text) is bool(
                val_length_longer
            )
            # if val length too long, we ignore it and start the prediction earlier
            assert len(preds) == 1 + (min_val_length if val_length_longer else 0)

            if covariates_type == "past":
                # the current past covariates make predictions start at the end of the series
                adjust_end = horizon + ocs
                if val_length_longer:
                    # if val length too long, we ignore it and start the prediction earlier
                    adjust_end -= min_val_length
                assert (
                    preds.start_time() == series.end_time() + adjust_end * series.freq
                )
            else:
                # the current future covariates make predictions start towards the beginning of the series
                adjust_start = model.min_train_series_length + horizon - 1 + ocs
                if not val_length_longer:
                    # if val length is valid, we start the prediction after the val set
                    adjust_start += min_val_length
                assert (
                    preds.start_time()
                    == series.start_time() + adjust_start * series.freq
                )
        caplog.clear()

    models_test_global_hfc = [
        (
            ConformalNaiveModel,
            {
                "quantiles": [0.1, 0.5, 0.9],
                "model": LinearRegressionModel(lags=3).fit(ts_passengers),
                "random_state": 42,
            },
        ),
        (NaiveSeasonal, {"K": 3}),
        (LinearRegressionModel, {"lags": 3}),  # global model target only
        (
            LinearRegressionModel,
            {"lags": 3, "lags_past_covariates": 3},
        ),  # global model with pc
        (
            LinearRegressionModel,
            {"lags": 3, "lags_future_covariates": (3, 1)},
        ),  # global model with fc
        (
            LinearRegressionModel,
            {"lags": 3, "lags_past_covariates": 3, "lags_future_covariates": (3, 1)},
        ),  # global model with all covs
    ] + (
        [
            (
                BlockRNNModel,
                {
                    "input_chunk_length": 3,
                    "output_chunk_length": 1,
                    "n_epochs": 1,
                    "random_state": 42,
                    **tfm_kwargs,
                },
            )
        ]
        if TORCH_AVAILABLE
        else []
    )

    @pytest.mark.parametrize(
        "config",
        param_product(models_test_global_hfc, [1, 2], [True, False], [1, 5]),
    )
    def test_global_historical_forecasts_single_series(self, config):
        """Tests that globally applied historical forecasts on a single series is the same as 'local' forecast."""
        (model_cls, model_kwargs), n_fc, lpo, horizon = config

        model = model_cls(**model_kwargs)
        fit_kwargs = self.helper_prepare_global_hfc_input(
            model, n_fc=n_fc, horizon=horizon
        )
        fit_kwargs = {name: series[0] for name, series in fit_kwargs.items()}
        hfc_kwargs = {
            "retrain": True,
            "overlap_end": True,
            "last_points_only": lpo,
            "forecast_horizon": horizon,
            "random_state": 42,
            **fit_kwargs,
        }
        # generate historical forecasts applied globally
        preds_global = model.historical_forecasts(apply_globally=True, **hfc_kwargs)
        preds_local = model.historical_forecasts(apply_globally=False, **hfc_kwargs)
        assert preds_global == preds_local

        if not isinstance(model, GlobalForecastingModel):
            return

        # pre-trained historical forecasts
        fit_kwargs = {
            name: tg.linear_timeseries(length=model.min_train_series_length + 5)
            for name in fit_kwargs
        }
        model.fit(**fit_kwargs)
        hfc_kwargs["retrain"] = False
        preds_global = model.historical_forecasts(apply_globally=True, **hfc_kwargs)
        preds_local = model.historical_forecasts(apply_globally=False, **hfc_kwargs)
        assert preds_global == preds_local

    @pytest.mark.parametrize(
        "config",
        param_product(models_test_global_hfc, [1, 2], [True, False]),
    )
    def test_global_historical_forecasts_fit_predict(self, config):
        """Tests globally applied historical forecasts for model fit and predict."""
        (model_cls, model_kwargs), n_fc, lpo = config
        horizon = 1

        # Create a custom model that tracks fit and predict arguments
        class TrackingModel(model_cls):
            fit_calls = []
            pred_calls = []

            def fit(self, *args, **kwargs):
                self.fit_calls.append(kwargs)
                return super().fit(*args, **kwargs)

            def predict(self, *args, **kwargs):
                self.pred_calls.append(kwargs)
                return super().predict(*args, **kwargs)

        model = TrackingModel(**model_kwargs)
        is_global = isinstance(model, GlobalForecastingModel)
        hfc_kwargs = self.helper_prepare_global_hfc_input(model, n_fc=n_fc)

        # generate historical forecasts applied globally
        preds = model.historical_forecasts(
            retrain=True,
            apply_globally=True,
            overlap_end=True,
            last_points_only=lpo,
            forecast_horizon=horizon,
            **hfc_kwargs,
        )

        for name, series_expected in hfc_kwargs.items():
            # prepare expected series input
            series_expected = slice_intersect(series_expected)
            if n_fc == 1 and is_global:
                series_expected = [series_expected]
            elif n_fc == 2:
                # we have two forecast iterations; they behave differently for global/local models
                if name == "series":
                    # target series is sliced for the given forecast iteration
                    if is_global:
                        # global model uses all series together in each forecast iteration
                        series_expected = [[s_[:-1] for s_ in series_expected]] + [
                            series_expected
                        ]
                    else:
                        # local model must go through each series separately
                        series_expected = [
                            series_expected[0][:-1],
                            series_expected[0],
                            series_expected[1][:-1],
                            series_expected[1],
                        ]
                else:
                    # covariates and weights will be aligned to the target series inside the models
                    if is_global:
                        series_expected = [series_expected] * 2
                    else:
                        series_expected = [series_expected[0]] * 2 + [
                            series_expected[1]
                        ] * 2

            # check fit input
            if isinstance(model, ConformalNaiveModel):
                # conformal model has a dedicated logic (no underlying model fit/predict, only historical forecasts)
                # we simply check that the predictions are made correctly
                assert len(model.fit_calls) == 0
                assert len(model.pred_calls) == 0
                continue

            assert len(model.fit_calls) == len(series_expected)
            for fit_call, s_expected in zip(model.fit_calls, series_expected):
                assert fit_call[name] == s_expected

            # check predict input
            assert len(model.pred_calls) == len(series_expected)

            # check predict input (sample weight not part of prediction)
            if name == "sample_weight":
                continue
            # series is not passed to local model prediction
            if name == "series" and not is_global:
                assert "series" not in model.pred_calls
                continue

            for pred_call, s_expected in zip(model.pred_calls, series_expected):
                assert pred_call[name] == s_expected

        # check predictions
        series = slice_intersect(hfc_kwargs["series"])
        assert len(preds) == len(hfc_kwargs["series"])
        for pred in preds:
            # for n_fc == 1; start is one step after end of the target series
            # for n_fc == 2; start is at the end of the target series
            if lpo:
                assert isinstance(pred, TimeSeries) and len(pred) == n_fc
                assert (
                    pred.start_time()
                    == series[0].end_time() - (n_fc - 2) * series[0].freq
                )
            else:
                assert isinstance(pred, list) and len(pred) == n_fc
                for idx, pred_i in enumerate(pred):
                    assert isinstance(pred_i, TimeSeries)
                    assert (
                        pred_i.start_time()
                        == series[0].end_time() - (n_fc - idx - 2) * series[0].freq
                    )

    @pytest.mark.parametrize("config", param_product(models_test_global_hfc, [1, 2]))
    def test_global_historical_forecasts_data_transformer(self, config):
        """Tests historical forecasts on a global model with data transformers."""
        (model_cls, model_kwargs), n_fc = config
        if issubclass(model_cls, ConformalNaiveModel):
            # conformal model has a dedicated logic (retrain=False, e.g. different transformer logic)
            return

        model = model_cls(**model_kwargs)
        hfc_kwargs = self.helper_prepare_global_hfc_input(model, n_fc=n_fc)

        # Create a custom Pipeline subclass that tracks fit, transform, and inverse_transform arguments
        class TrackingPipeline(Pipeline):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fit_calls = []
                self.transform_calls = []
                self.inverse_transform_calls = []

            def __deepcopy__(self, memo=None):
                if memo is None:
                    memo = {}

                copied = type(self)(
                    deepcopy(self._transformers, memo),
                    copy=False,
                )
                memo[id(self)] = copied

                # Share tracking logs so the test can observe calls on the copy.
                copied.fit_calls = self.fit_calls
                copied.transform_calls = self.transform_calls
                copied.inverse_transform_calls = self.inverse_transform_calls

                return copied

            def fit(self, data, *args, **kwargs):
                self.fit_calls.append(data)
                return super().fit(data, *args, **kwargs)

            def transform(self, data, *args, **kwargs):
                self.transform_calls.append(data)
                return super().transform(data, *args, **kwargs)

            def inverse_transform(self, data, *args, **kwargs):
                self.inverse_transform_calls.append(data)
                return super().inverse_transform(data, *args, **kwargs)

        # Create transformers for each data type using our tracking pipeline
        transformers = {}
        for name in ["series", "past_covariates", "future_covariates"]:
            if name in hfc_kwargs:
                transformers[name] = TrackingPipeline([Scaler(global_fit=True)])

        hfc_kwargs["data_transformers"] = transformers

        # Run historical forecasts
        preds = model.historical_forecasts(
            retrain=True, apply_globally=True, overlap_end=True, **hfc_kwargs
        )

        # Verify that predictions are generated correctly
        series = slice_intersect(hfc_kwargs["series"])
        assert len(preds) == len(hfc_kwargs["series"])
        for pred in preds:
            assert isinstance(pred, TimeSeries) and len(pred) == n_fc
            assert (
                pred.start_time() == series[0].end_time() - (n_fc - 2) * series[0].freq
            )

        # Verify that transformers were fitted with correct arguments
        is_global = isinstance(model, GlobalForecastingModel)
        for name, transformer in transformers.items():
            # prepare expected series input
            series_expected = slice_intersect(hfc_kwargs[name])
            if n_fc == 1 and is_global:
                series_expected = [series_expected]
            elif n_fc == 2:
                # we have two forecast iterations; they behave differently for global/local models
                # target series is sliced for the given forecast iteration
                if is_global:
                    # global model uses all series together in each forecast iteration
                    series_expected = [[s_[:-1] for s_ in series_expected]] + [
                        series_expected
                    ]
                else:
                    # local model must go through each series separately
                    series_expected = [
                        series_expected[0][:-1],
                        series_expected[0],
                        series_expected[1][:-1],
                        series_expected[1],
                    ]

            if not is_global:
                series_expected = [[s] for s in series_expected]

            # The behavior depends on the model type:
            # - global hfc fits once on all series per forecast iteration
            # - local hfc fits separately on each series per forecast iteration
            assert transformer.fit_calls == series_expected

            # target transformer transforms the sliced series for training and prediction (* 2),
            # covariates transformer only transforms the covariates once (on the entire time frame)
            if name == "series":
                series_expected_tr = []
                for series in series_expected:
                    series_expected_tr.extend([series] * 2)
            else:
                series_expected_tr = slice_intersect(hfc_kwargs[name])
                if is_global:
                    series_expected_tr = [slice_intersect(hfc_kwargs[name])] * n_fc
                elif n_fc == 2:
                    series_expected_tr = [
                        series_expected_tr[0],
                        series_expected_tr[0],
                        series_expected_tr[1],
                        series_expected_tr[1],
                    ]
                if not is_global:
                    series_expected_tr = [[s] for s in series_expected_tr]
            assert transformer.transform_calls == series_expected_tr

            # only target forecasts are inverse transformed
            if name != "series":
                assert len(transformer.inverse_transform_calls) == 0
            else:
                assert (
                    len(transformer.inverse_transform_calls) == len(series_expected)
                    if name == "series"
                    else 0
                )
                for inv_call, s_expected in zip(
                    transformer.transform_calls, series_expected
                ):
                    assert isinstance(inv_call, list)
                    assert len(inv_call) == len(s_expected)

    def test_historical_forecasts_future_cov_transformer_unsupported(self):
        """Future covariates given to a model that does not use them must raise the explicit ValueError, also
        when a fittable data transformer is registered for the future covariates."""
        series = tg.linear_timeseries(length=30)
        fc = tg.linear_timeseries(length=35)
        model = LinearRegressionModel(lags=3)  # no `lags_future_covariates`
        with pytest.raises(
            ValueError, match="cannot be fit/trained with `future_covariates`"
        ):
            model.historical_forecasts(
                series,
                future_covariates=fc,
                forecast_horizon=1,
                retrain=True,
                data_transformers={"future_covariates": Scaler()},
            )

    def test_global_historical_forecasts_no_intersection(self):
        """Tests that the series intersection must not be empty."""
        model = LinearRegressionModel(
            lags=3,
            lags_past_covariates=3,
            lags_future_covariates=(3, 1),
        )
        series = [
            tg.linear_timeseries(
                start="2000-01-01", length=model.min_train_series_length
            ),
            tg.linear_timeseries(
                start="2020-01-01", length=model.min_train_series_length
            ),
        ]
        with pytest.raises(ValueError) as exc:
            model.historical_forecasts(series=series, apply_globally=True)
        assert str(exc.value) == (
            "The slice intersection of the `series` is empty. Cannot apply historical forecasts globally."
        )

        valid_series = [series[0]] * 2
        for name in ["past_covariates", "future_covariates", "sample_weight"]:
            with pytest.raises(ValueError) as exc:
                hfc_kwargs = {name: series}
                model.historical_forecasts(
                    series=valid_series, apply_globally=True, **hfc_kwargs
                )
            if name != "sample_weight":
                assert str(exc.value) == (
                    f"The slice intersection of the `{name}` is empty. Cannot apply historical forecasts globally."
                )
            else:
                assert str(exc.value).startswith(
                    "`sample_weight` at series index 1 must contain at least"
                )

    def helper_prepare_global_hfc_input(self, model, n_fc: int, horizon: int = 1):
        # global model
        s1 = tg.linear_timeseries(length=model.min_train_series_length + 10)
        s2 = s1[1 : model.min_train_series_length + (n_fc - 1) + horizon] + 1.0

        series = [s1, s2]
        pc = [s2 + 5.0, s1 + 5.0]
        fc = [
            s1.append_values(np.array([1.0])) + 15.0,
            s2.append_values(np.array([1.0])) + 15.0,
        ]  # fc must be one longer than target due to lags_future_covariates
        sw = [s1, s1.slice_intersect(s2)]

        # covariates only for models that support it
        use_pc = model.supports_past_covariates
        use_fc = model.supports_future_covariates
        use_sw = model.supports_sample_weight
        kwargs = {"series": series}
        if use_pc:
            kwargs["past_covariates"] = pc
        if use_fc:
            kwargs["future_covariates"] = fc
        if use_sw:
            kwargs["sample_weight"] = sw
        return kwargs

    @pytest.mark.parametrize(
        "model",
        [LinearRegressionModel(lags=3, output_chunk_length=2)]
        + (
            [
                NLinearModel(
                    input_chunk_length=3,
                    output_chunk_length=2,
                    n_epochs=1,
                    **tfm_kwargs,
                )
            ]
            if TORCH_AVAILABLE
            else []
        ),
    )
    def test_historical_forecast_start_after_end_of_series(self, model):
        series = tg.linear_timeseries(length=model.min_train_series_length)
        model = model.untrained_model().fit(series)

        series_minimal = series[:3]
        preds = model.historical_forecasts(
            forecast_horizon=model.output_chunk_length,
            series=series_minimal,
            overlap_end=True,
            retrain=False,
            last_points_only=False,
        )
        assert isinstance(preds, list) and len(preds) == 1
        assert preds[0].start_time() == series_minimal.end_time() + series_minimal.freq


class TestHistoricalForecastNaNs:
    @staticmethod
    def _make_nan_series(n: int = 40, nan_at: tuple[int, ...] = (10, 11)):
        idx = pd.date_range("2020-01-01", periods=n, freq="D")
        values = np.arange(n, dtype=float).reshape(-1, 1)
        clean = TimeSeries.from_times_and_values(idx, values)
        nan_values = values.copy()
        for i in nan_at:
            nan_values[i, 0] = np.nan
        nan_series = TimeSeries.from_times_and_values(idx, nan_values)
        return clean, nan_series

    @staticmethod
    def _assert_nan_match(hfc, expected_times):
        nan_mask = np.isnan(hfc.values(copy=False)).any(axis=1)
        np.testing.assert_array_equal(nan_mask, hfc.time_index.isin(expected_times))
        return nan_mask

    def test_nan_global_pretrained(self):
        clean, nan_series = self._make_nan_series()
        model = LinearRegressionModel(lags=3, output_chunk_length=1).fit(clean)
        expected_times = clean.time_index[11:15]
        kwargs = dict(
            start=5,
            start_format="position",
            retrain=False,
            forecast_horizon=1,
            last_points_only=True,
            verbose=False,
        )
        hfc_clean = model.historical_forecasts(series=clean, **kwargs)
        for enable_optimization in [True, False]:
            hfc = model.historical_forecasts(
                series=nan_series,
                enable_optimization=enable_optimization,
                **kwargs,
            )
            nan_mask = self._assert_nan_match(hfc, expected_times)
            np.testing.assert_almost_equal(
                hfc.values(copy=False)[~nan_mask],
                hfc_clean.values(copy=False)[~nan_mask],
            )

        # strided forecasts only mask the forecast points whose own input window contains a NaN
        hfc_stride_clean = model.historical_forecasts(series=clean, stride=2, **kwargs)
        hfc_stride = model.historical_forecasts(series=nan_series, stride=2, **kwargs)
        expected_stride = clean.time_index[[11, 13]]
        nan_mask = self._assert_nan_match(hfc_stride, expected_stride)
        np.testing.assert_almost_equal(
            hfc_stride.values(copy=False)[~nan_mask],
            hfc_stride_clean.values(copy=False)[~nan_mask],
        )

    def test_nan_retrain(self):
        clean, nan_series = self._make_nan_series()
        hfc_clean = LinearRegressionModel(
            lags=3, output_chunk_length=1
        ).historical_forecasts(
            clean,
            start=5,
            start_format="position",
            retrain=True,
            forecast_horizon=1,
            last_points_only=True,
            verbose=False,
        )
        # retraining on a series with NaN no longer raises, but masks all points whose training data has NaN
        hfc = LinearRegressionModel(lags=3, output_chunk_length=1).historical_forecasts(
            nan_series,
            start=5,
            start_format="position",
            retrain=True,
            forecast_horizon=1,
            last_points_only=True,
            verbose=False,
        )
        nan_mask = np.isnan(hfc.values(copy=False)).any(axis=1)
        np.testing.assert_array_equal(nan_mask, hfc.time_index >= clean.time_index[11])
        valid = ~nan_mask
        assert valid.sum() == 6
        np.testing.assert_almost_equal(
            hfc.values(copy=False)[valid], hfc_clean.values(copy=False)[valid]
        )

        # a rolling training window resumes forecasting once the NaN values leave the training window
        roll_kwargs = dict(
            start=5,
            start_format="position",
            retrain=True,
            train_length=6,
            forecast_horizon=1,
            last_points_only=True,
            verbose=False,
        )
        hfc_roll_clean = LinearRegressionModel(
            lags=3, output_chunk_length=1
        ).historical_forecasts(clean, **roll_kwargs)
        hfc_roll = LinearRegressionModel(
            lags=3, output_chunk_length=1
        ).historical_forecasts(nan_series, **roll_kwargs)
        nan_mask_roll = np.isnan(hfc_roll.values(copy=False)).any(axis=1)
        expected_roll = (hfc_roll.time_index >= clean.time_index[11]) & (
            hfc_roll.time_index <= clean.time_index[17]
        )
        np.testing.assert_array_equal(nan_mask_roll, expected_roll)
        valid_roll = ~nan_mask_roll
        assert hfc_roll.time_index.equals(hfc_roll_clean.time_index)
        assert valid_roll.sum() == len(hfc_roll) - 7
        np.testing.assert_almost_equal(
            hfc_roll.values(copy=False)[valid_roll],
            hfc_roll_clean.values(copy=False)[valid_roll],
        )

    def test_nan_covariates(self):
        clean, _ = self._make_nan_series()
        cov_values = np.arange(40, dtype=float).reshape(-1, 1) * 2 + 1
        cov_clean = TimeSeries.from_times_and_values(clean.time_index, cov_values)
        cov_nan_values = cov_values.copy()
        cov_nan_values[10, 0] = np.nan
        cov_nan = TimeSeries.from_times_and_values(clean.time_index, cov_nan_values)
        kwargs = dict(
            start=5,
            start_format="position",
            retrain=False,
            forecast_horizon=1,
            last_points_only=True,
            verbose=False,
        )

        # past covariates with lags [-2, -1]
        model = LinearRegressionModel(
            lags=3, lags_past_covariates=2, output_chunk_length=1
        ).fit(clean, past_covariates=cov_clean)
        hfc_clean = model.historical_forecasts(
            clean, past_covariates=cov_clean, **kwargs
        )
        hfc = model.historical_forecasts(clean, past_covariates=cov_nan, **kwargs)
        nan_mask = self._assert_nan_match(hfc, clean.time_index[11:13])
        np.testing.assert_almost_equal(
            hfc.values(copy=False)[~nan_mask],
            hfc_clean.values(copy=False)[~nan_mask],
        )

        # future covariates with lags [0, 1]
        model = LinearRegressionModel(
            lags=3, lags_future_covariates=[0, 1], output_chunk_length=1
        ).fit(clean, future_covariates=cov_clean)
        hfc_clean = model.historical_forecasts(
            clean, future_covariates=cov_clean, **kwargs
        )
        hfc = model.historical_forecasts(clean, future_covariates=cov_nan, **kwargs)
        nan_mask = self._assert_nan_match(hfc, clean.time_index[9:11])
        np.testing.assert_almost_equal(
            hfc.values(copy=False)[~nan_mask],
            hfc_clean.values(copy=False)[~nan_mask],
        )

    @pytest.mark.parametrize(
        "model_kwargs,expected_forecast_idx",
        [
            ({"lags": 3, "output_chunk_length": 1}, [11, 12, 13, 14]),
            (
                {"lags": 3, "output_chunk_length": 2, "multi_models": False},
                [11, 12, 13, 14, 15],
            ),
            (
                {"lags": 3, "output_chunk_length": 2, "output_chunk_shift": 2},
                [13, 14, 15, 16],
            ),
        ],
    )
    def test_nan_target_lags(self, model_kwargs, expected_forecast_idx):
        clean, nan_series = self._make_nan_series()
        model = LinearRegressionModel(**model_kwargs).fit(clean)
        kwargs = dict(
            start=5,
            start_format="position",
            retrain=False,
            forecast_horizon=1,
            last_points_only=True,
            verbose=False,
        )
        hfc_clean = model.historical_forecasts(clean, **kwargs)
        hfc = model.historical_forecasts(nan_series, **kwargs)
        expected_times = clean.time_index[expected_forecast_idx]
        nan_mask = self._assert_nan_match(hfc, expected_times)
        np.testing.assert_almost_equal(
            hfc.values(copy=False)[~nan_mask],
            hfc_clean.values(copy=False)[~nan_mask],
        )

    def test_nan_autoregressive_horizon(self):
        clean, nan_series = self._make_nan_series()
        model = LinearRegressionModel(lags=3, output_chunk_length=1).fit(clean)
        hfc = model.historical_forecasts(
            nan_series,
            start=5,
            start_format="position",
            retrain=False,
            forecast_horizon=3,
            last_points_only=False,
            verbose=False,
        )
        affected = set(clean.time_index[11:15])
        assert len(hfc) == 33
        for fc in hfc:
            values = fc.values(copy=False)
            if fc.start_time() in affected:
                assert np.isnan(values).all()
            else:
                assert not np.isnan(values).any()

    def test_nan_probabilistic_and_likelihood_params(self):
        clean, nan_series = self._make_nan_series()
        expected_times = clean.time_index[11:15]
        kwargs = dict(
            start=5,
            start_format="position",
            retrain=False,
            forecast_horizon=1,
            last_points_only=True,
            verbose=False,
        )
        model = LinearRegressionModel(
            lags=3, output_chunk_length=1, likelihood="gaussian"
        ).fit(clean)
        hfc = model.historical_forecasts(nan_series, num_samples=2, **kwargs)
        values = hfc.all_values(copy=False)
        assert values.shape == (len(hfc), 1, 2)
        nan_mask = np.isnan(values).any(axis=(1, 2))
        np.testing.assert_array_equal(nan_mask, hfc.time_index.isin(expected_times))
        assert not np.isnan(values[~nan_mask]).any()

        model = LinearRegressionModel(
            lags=3,
            output_chunk_length=1,
            likelihood="quantile",
            quantiles=[0.1, 0.5, 0.9],
        ).fit(clean)
        hfc = model.historical_forecasts(
            nan_series, predict_likelihood_parameters=True, **kwargs
        )
        assert list(hfc.columns) == model.likelihood.component_names(series=clean)
        nan_mask = np.isnan(hfc.values(copy=False)).any(axis=1)
        np.testing.assert_array_equal(nan_mask, hfc.time_index.isin(expected_times))

    def test_nan_backtest(self):
        clean, nan_series = self._make_nan_series()
        model = LinearRegressionModel(lags=3, output_chunk_length=1).fit(clean)
        bt_clean = model.backtest(
            clean,
            start=5,
            start_format="position",
            retrain=False,
            forecast_horizon=1,
            last_points_only=True,
            metric=metrics.mae,
            verbose=False,
        )
        for last_points_only in [True, False]:
            bt = model.backtest(
                nan_series,
                start=5,
                start_format="position",
                retrain=False,
                forecast_horizon=1,
                last_points_only=last_points_only,
                metric=metrics.mae,
                verbose=False,
            )
            assert np.isfinite(bt)
            np.testing.assert_allclose(bt, bt_clean, atol=1e-8)

        # retraining model no longer raises on NaN inputs
        bt_retrain = LinearRegressionModel(lags=3, output_chunk_length=1).backtest(
            nan_series,
            start=5,
            start_format="position",
            retrain=True,
            forecast_horizon=1,
            last_points_only=True,
            metric=metrics.mae,
            verbose=False,
        )
        assert np.isfinite(bt_retrain)
        np.testing.assert_allclose(bt_retrain, bt_clean, atol=1e-8)

    def test_nan_apply_globally(self):
        clean, nan_series = self._make_nan_series()
        other = clean + 10
        model = LinearRegressionModel(lags=3, output_chunk_length=1).fit([
            clean,
            other,
        ])
        kwargs = dict(
            start=5,
            start_format="position",
            retrain=False,
            forecast_horizon=1,
            apply_globally=True,
            last_points_only=True,
            verbose=False,
        )
        hfc_clean = model.historical_forecasts([clean, other], **kwargs)
        hfc = model.historical_forecasts([nan_series, other], **kwargs)
        assert len(hfc) == 2
        expected_times = clean.time_index[11:15]
        values_0 = hfc[0].values(copy=False)
        nan_mask = np.isnan(values_0).any(axis=1)
        np.testing.assert_array_equal(nan_mask, hfc[0].time_index.isin(expected_times))
        assert not np.isnan(hfc[1].values(copy=False)).any()
        np.testing.assert_almost_equal(
            values_0[~nan_mask], hfc_clean[0].values(copy=False)[~nan_mask]
        )
        np.testing.assert_almost_equal(
            hfc[1].values(copy=False), hfc_clean[1].values(copy=False)
        )

    def test_nan_local_model_behavior_unchanged(self):
        clean, nan_series = self._make_nan_series()
        kwargs = dict(
            start=5,
            start_format="position",
            retrain=True,
            forecast_horizon=1,
            last_points_only=True,
            verbose=False,
        )
        hfc_clean = NaiveSeasonal(K=1).historical_forecasts(clean, **kwargs)
        hfc = NaiveSeasonal(K=1).historical_forecasts(nan_series, **kwargs)
        values = hfc.values(copy=False)
        nan_mask = np.isnan(values).any(axis=1)
        # local models are not masked: NaiveSeasonal only propagates its single NaN input lag
        np.testing.assert_array_equal(
            nan_mask, hfc.time_index.isin(clean.time_index[[11, 12]])
        )
        np.testing.assert_almost_equal(
            values[~nan_mask], hfc_clean.values(copy=False)[~nan_mask]
        )

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    def test_nan_torch_model(self):
        clean, nan_series = self._make_nan_series()
        model = NLinearModel(
            input_chunk_length=3,
            output_chunk_length=1,
            normalize=False,
            n_epochs=1,
            random_state=42,
            **tfm_kwargs,
        ).fit(clean)
        kwargs = dict(
            start=5,
            start_format="position",
            retrain=False,
            forecast_horizon=1,
            last_points_only=True,
            verbose=False,
        )
        hfc_clean = model.historical_forecasts(clean, **kwargs)
        hfc = model.historical_forecasts(nan_series, **kwargs)
        values = hfc.values(copy=False)
        nan_mask = np.isnan(values).any(axis=1)
        np.testing.assert_array_equal(
            nan_mask, hfc.time_index.isin(clean.time_index[11:15])
        )
        np.testing.assert_allclose(
            values[~nan_mask],
            hfc_clean.values(copy=False)[~nan_mask],
            rtol=1e-5,
            atol=1e-5,
        )
