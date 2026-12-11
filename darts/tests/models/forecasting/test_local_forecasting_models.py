import copy
import math
import os
import pathlib
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from darts.tests.conftest import PROPHET_AVAILABLE, SF_AVAILABLE

if SF_AVAILABLE:
    from statsforecast.models import AutoARIMA as SFAutoARIMA

from darts import TimeSeries
from darts.datasets import AirPassengersDataset, IceCreamHeaterDataset
from darts.metrics import mape
from darts.models import (
    ARIMA,
    FFT,
    VARIMA,
    ExponentialSmoothing,
    FourTheta,
    KalmanForecaster,
    LinearRegressionModel,
    MultivariateModel,
    NaiveDrift,
    NaiveMean,
    NaiveMovingAverage,
    NaiveSeasonal,
    RandomForestModel,
    RegressionEnsembleModel,
    SKLearnModel,
    Theta,
)

if PROPHET_AVAILABLE:
    from darts.models import Prophet
if SF_AVAILABLE:
    from darts.models import (
        TBATS,
        AutoARIMA,
        AutoCES,
        AutoETS,
        AutoMFLES,
        AutoTBATS,
        AutoTheta,
        Croston,
        StatsForecastModel,
    )
from darts.models.forecasting.forecasting_model import (
    LocalForecastingModel,
    TransferableFutureCovariatesLocalForecastingModel,
)
from darts.tests.parametrize_helpers import param_product
from darts.utils import timeseries_generation as tg
from darts.utils._modes import ADDITIVE, EXPONENTIAL, MULTIPLICATIVE
from darts.utils.utils import generate_index

# (forecasting models, maximum error) tuples
models = [
    (ExponentialSmoothing(), 5.4),
    (ARIMA(12, 2, 1), 5.2),
    (ARIMA(1, 1, 1), 24),
    (Theta(), 11),
    (Theta(1), 17),
    (Theta(-1), 12),
    (FourTheta(1), 17),
    (FourTheta(-1), 12),
    (FourTheta(trend_mode=EXPONENTIAL), 6.0),
    (FourTheta(model_mode=MULTIPLICATIVE), 10),
    (FourTheta(season_mode=ADDITIVE), 12),
    (FFT(trend="poly"), 13),
    (KalmanForecaster(dim_x=3), 20),
    (LinearRegressionModel(lags=12), 13),
    (RandomForestModel(lags=12, n_estimators=5, max_depth=3), 14),
    (MultivariateModel(model="NaiveSeasonal"), 32),
]

# forecasting models with exogenous variables support
multivariate_models = [
    (VARIMA(1, 0, 0), 32),
    (VARIMA(1, 1, 1), 25),
    (KalmanForecaster(dim_x=30), 16),
    (NaiveSeasonal(), 32),
    (NaiveMean(), 37),
    (NaiveDrift(), 39),
    (NaiveMovingAverage(input_chunk_length=5), 34),
    (MultivariateModel(model="NaiveSeasonal"), 32),
]

dual_models = [
    ARIMA(),
]

# test only a few models for encoder support reduce time
encoder_support_models = [
    VARIMA(1, 0, 0),
    ARIMA(),
    KalmanForecaster(dim_x=30),
]

if PROPHET_AVAILABLE:
    models.append((Prophet(), 9.0))
    dual_models.append(Prophet())
    encoder_support_models.append(Prophet())

if SF_AVAILABLE:
    models.extend([
        (AutoARIMA(season_length=12), 4.6),
        (StatsForecastModel(SFAutoARIMA(season_length=12)), 4.6),
        (AutoTheta(season_length=12), 5.5),
        (AutoCES(season_length=12, model="Z"), 7.3),
        (AutoETS(season_length=12, model="AAZ"), 7.3),
        (AutoMFLES(season_length=12, test_size=12), 9.8),
        (AutoTBATS(season_length=12), 10.0),
        (Croston(version="classic"), 23),
        (Croston(version="tsb", alpha_d=0.1, alpha_p=0.1), 23),
        (
            TBATS(
                season_length=12, use_trend=True, use_arma_errors=True, use_boxcox=True
            ),
            10,
        ),
    ])
    dual_models.extend([
        AutoARIMA(season_length=12),
        AutoMFLES(season_length=12, test_size=12),
        AutoETS(season_length=12),
    ])


class TestLocalForecastingModels:
    # forecasting horizon used in runnability tests
    forecasting_horizon = 5

    # dummy timeseries for runnability tests
    np.random.seed(1)
    ts_gaussian = tg.gaussian_timeseries(length=100, mean=50)
    ts_gaussian_copy = ts_gaussian.copy()
    # for testing covariate slicing
    ts_gaussian_long = tg.gaussian_timeseries(
        length=len(ts_gaussian) + 2 * forecasting_horizon,
        start=ts_gaussian.start_time() - forecasting_horizon * ts_gaussian.freq,
        mean=50,
    )

    # real timeseries for functionality tests
    ts_passengers = AirPassengersDataset().load()
    ts_pass_train, ts_pass_val = ts_passengers.split_after(pd.Timestamp("19570101"))

    # real multivariate timeseries for functionality tests
    ts_ice_heater = IceCreamHeaterDataset().load()
    ts_ice_heater_train, ts_ice_heater_val = ts_ice_heater.split_after(split_point=0.7)

    def retrain_func(
        counter, pred_time, train_series, past_covariates, future_covariates
    ):
        return len(train_series) % 2 == 0

    def test_save_model_parameters(self):
        # model creation parameters were saved before. check if re-created model has same params as original
        for model, _ in models:
            # take string values since StatsForecastModel has `model` as input which does not have `__eq__`
            model_orig_params = {k: str(v) for k, v in model._model_params.items()}
            model_fresh_params = {
                k: str(v) for k, v in model.untrained_model()._model_params.items()
            }
            assert model_fresh_params == model_orig_params

    @pytest.mark.parametrize("model", [ARIMA(1, 1, 1)])
    def test_save_load_model(self, tmpdir_module, model):
        # check if save and load methods work and if loaded model creates same forecasts as original model
        model_path_str = type(model).__name__
        model_path_pathlike = pathlib.Path(model_path_str + "_pathlike")
        model_path_binary = model_path_str + "_binary"
        model_paths = [model_path_str, model_path_pathlike, model_path_binary]
        full_model_paths = [os.path.join(tmpdir_module, p) for p in model_paths]

        model.fit(self.ts_gaussian)
        model_prediction = model.predict(self.forecasting_horizon)

        # test save
        model.save()
        model.save(model_path_str)
        model.save(model_path_pathlike)
        with open(model_path_binary, "wb") as f:
            model.save(f)

        for p in full_model_paths:
            assert os.path.exists(p)

        assert (
            len([
                p
                for p in os.listdir(tmpdir_module)
                if p.startswith(type(model).__name__)
            ])
            == len(full_model_paths) + 1
        )

        # test load
        loaded_model_str = type(model).load(model_path_str)
        loaded_model_pathlike = type(model).load(model_path_pathlike)
        with open(model_path_binary, "rb") as f:
            loaded_model_binary = type(model).load(f)
        loaded_models = [
            loaded_model_str,
            loaded_model_pathlike,
            loaded_model_binary,
        ]

        for loaded_model in loaded_models:
            assert model_prediction == loaded_model.predict(self.forecasting_horizon)

    def test_save_load_model_invalid_path(self):
        # check if save and load methods raise an error when given an invalid path
        model = ARIMA(1, 1, 1)
        model.fit(self.ts_gaussian)

        # Use a byte string as path (, which is not supported)
        model_path_invalid = b"invalid_path"

        # test save
        with pytest.raises(ValueError):
            model.save(model_path_invalid)

        # test load
        with pytest.raises(ValueError):
            type(model).load(model_path_invalid)

    @pytest.mark.parametrize("config", models)
    def test_models_runnability(self, config):
        model, _ = config
        if not isinstance(model, SKLearnModel):
            assert isinstance(model, LocalForecastingModel)
        prediction = model.fit(self.ts_gaussian, verbose=False).predict(
            self.forecasting_horizon,
            verbose=False,
        )
        assert len(prediction) == self.forecasting_horizon
        # check that the input series was not mutated
        assert self.ts_gaussian == self.ts_gaussian_copy

    @pytest.mark.parametrize("config", models)
    def test_models_performance(self, config):
        # for every model, check whether its errors do not exceed the given bounds
        model, max_mape = config
        np.random.seed(1)  # some models are probabilist...
        model.fit(self.ts_pass_train)
        prediction = model.predict(len(self.ts_pass_val))
        current_mape = mape(self.ts_pass_val, prediction)
        assert current_mape < max_mape, (
            f"{str(model)} model exceeded the maximum MAPE of {max_mape}. "
            f"with a MAPE of {current_mape}"
        )

    @pytest.mark.parametrize("config", multivariate_models)
    def test_multivariate_models_performance(self, config):
        # for every model, check whether its errors do not exceed the given bounds
        model, max_mape = config
        np.random.seed(1)
        model.fit(self.ts_ice_heater_train)
        prediction = model.predict(len(self.ts_ice_heater_val))
        current_mape = mape(self.ts_ice_heater_val, prediction)
        assert current_mape < max_mape, (
            f"{str(model)} model exceeded the maximum MAPE of {max_mape}. "
            f"with a MAPE of {current_mape}"
        )

    def test_multivariate_input(self):
        es_model = ExponentialSmoothing()
        ts_passengers_enhanced = self.ts_passengers.add_datetime_attribute("month")
        with pytest.raises(ValueError):
            es_model.fit(ts_passengers_enhanced)
        es_model.fit(ts_passengers_enhanced["#Passengers"])
        with pytest.raises(KeyError):
            es_model.fit(ts_passengers_enhanced["2"])

    @pytest.mark.parametrize("model", dual_models)
    def test_exogenous_variables_support(self, model):
        # test case with pd.DatetimeIndex
        target_dt_idx = self.ts_gaussian
        fc_dt_idx = self.ts_gaussian_long

        # test case with numerical pd.RangeIndex
        target_num_idx = TimeSeries.from_times_and_values(
            times=generate_index(start=0, length=len(self.ts_gaussian)),
            values=self.ts_gaussian.all_values(copy=False),
        )
        fc_num_idx = TimeSeries.from_times_and_values(
            times=generate_index(start=0, length=len(self.ts_gaussian_long)),
            values=self.ts_gaussian_long.all_values(copy=False),
        )

        for target, future_covariates in zip(
            [target_dt_idx, target_num_idx], [fc_dt_idx, fc_num_idx]
        ):
            if isinstance(target.time_index, pd.RangeIndex):
                try:
                    # _supports_range_index raises a ValueError if model does not support RangeIndex
                    model._supports_range_index
                except ValueError:
                    continue

            # Test models runnability - proper future covariates slicing
            model.fit(target, future_covariates=future_covariates)
            prediction = model.predict(
                self.forecasting_horizon, future_covariates=future_covariates
            )

            assert len(prediction) == self.forecasting_horizon

            # Test mismatch in length between exogenous variables and forecasting horizon
            with pytest.raises(ValueError):
                model.predict(
                    self.forecasting_horizon,
                    future_covariates=tg.gaussian_timeseries(
                        start=future_covariates.start_time(),
                        length=self.forecasting_horizon - 1,
                    ),
                )

            # Test mismatch in time-index/length between series and exogenous variables
            with pytest.raises(ValueError):
                model.fit(target, future_covariates=target[:-1])
            with pytest.raises(ValueError):
                model.fit(target[1:], future_covariates=target[:-1])

    @pytest.mark.parametrize("model_cls", [NaiveMean, Theta])
    def test_encoders_no_support(self, model_cls):
        # test some models that do not support encoders
        add_encoders = {"custom": {"future": [lambda x: x.dayofweek]}}

        with pytest.raises(TypeError):
            _ = model_cls(add_encoders=add_encoders)

    @pytest.mark.parametrize(
        "config",
        param_product(
            encoder_support_models, [ts_gaussian, None]
        ),  # tuple of (model class, future covs)
    )
    def test_encoders_support(self, config):
        # test some models that support encoders, once with user supplied covariates and once without
        model_object, fc = config
        # test case with pd.DatetimeIndex
        n = 3

        target = self.ts_gaussian[:-3]

        # encoder must be named function for pickling
        def extract_dayofweek(index):
            return index.dayofweek

        add_encoders = {"custom": {"future": [extract_dayofweek]}}

        series = (
            target
            if not isinstance(model_object, VARIMA | MultivariateModel)
            else target.stack(target.map(np.log))
        )
        model_params = {
            k: vals for k, vals in copy.deepcopy(model_object.model_params).items()
        }
        model_params["add_encoders"] = add_encoders
        model = model_object.__class__(**model_params)

        # Test models with user supplied covariates
        fc_copy = fc.copy() if fc is not None else None
        model.fit(series, future_covariates=fc)

        prediction = model.predict(n, future_covariates=fc)
        assert len(prediction) == n

        if fc_copy is not None:
            # check that the input covariates were not mutated
            assert fc == fc_copy

        if isinstance(model, TransferableFutureCovariatesLocalForecastingModel):
            prediction = model.predict(n, series=series, future_covariates=fc)
            assert len(prediction) == n

    def test_dummy_series(self):
        values = np.random.uniform(low=-10, high=10, size=100)
        ts = TimeSeries.from_dataframe(pd.DataFrame({"V1": values}))

        varima = VARIMA(trend="t")
        with pytest.raises(ValueError):
            varima.fit(series=ts)

    @pytest.mark.parametrize(
        "enforce_stationarity,enforce_invertibility",
        [(True, True), (False, True), (True, False), (False, False)],
    )
    def test_arima_enforce_params(self, enforce_stationarity, enforce_invertibility):
        model = ARIMA(
            p=1,
            d=0,
            q=1,
            enforce_stationarity=enforce_stationarity,
            enforce_invertibility=enforce_invertibility,
        )
        model.fit(self.ts_gaussian)
        assert model.model.model.enforce_stationarity is enforce_stationarity
        assert model.model.model.enforce_invertibility is enforce_invertibility

        # the parameters are kept when the fitted model is applied to a new series
        pred = model.predict(n=3, series=self.ts_gaussian_long)
        assert len(pred) == 3
        assert model.model.model.enforce_stationarity is enforce_stationarity
        assert model.model.model.enforce_invertibility is enforce_invertibility

    def test_arima_enforce_stationarity_explosive_series(self):
        # an explosive AR(1) process; with the constraint the AR coefficient stays inside the unit circle
        rng = np.random.default_rng(42)
        values = np.zeros(100)
        for i in range(1, len(values)):
            values[i] = 1.05 * values[i - 1] + rng.normal()
        series = TimeSeries.from_values(values)

        default = ARIMA(p=1, d=0, q=0, trend="n").fit(series)
        unconstrained = ARIMA(p=1, d=0, q=0, trend="n", enforce_stationarity=False).fit(
            series
        )
        assert abs(default.model.arparams[0]) < 1
        assert unconstrained.model.arparams[0] > 1

    def test_forecast_time_index(self):
        # the forecast time index should follow that of the train series

        # integer-index, with step>1
        values = np.random.rand(20)
        idx = pd.RangeIndex(start=10, stop=50, step=2)
        ts = TimeSeries.from_times_and_values(idx, values)

        model = NaiveSeasonal(K=1)
        model.fit(ts)
        pred = model.predict(n=5)
        assert all(pred.time_index == pd.RangeIndex(start=50, stop=60, step=2))

        # datetime-index
        ts = tg.constant_timeseries(start=pd.Timestamp("20130101"), length=20, value=1)
        model = NaiveSeasonal(K=1)
        model.fit(ts)
        pred = model.predict(n=5)
        assert pred.start_time() == pd.Timestamp("20130121")
        assert pred.end_time() == pd.Timestamp("20130125")

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "params",
        [  # tuple of (model class, model params, uni/multivariate case)
            (ARIMA, {}, "univariate"),
            (VARIMA, {"d": 0}, "multivariate"),
            (VARIMA, {"d": 1}, "multivariate"),
        ],
    )
    def test_statsmodels_future_models(self, params):
        # same tests, but VARIMA requires to work on a multivariate target series
        model_cls, kwargs, model_type = params
        pred_len = 5
        if model_type == "multivariate":
            series1 = self.ts_ice_heater_train
            series2 = self.ts_ice_heater_val
        else:
            series1 = self.ts_pass_train
            series2 = self.ts_pass_val

        # creating covariates from series + noise
        noise1 = tg.gaussian_timeseries(length=len(series1))
        noise2 = tg.gaussian_timeseries(length=len(series2))

        for _ in range(1, series1.n_components):
            noise1 = noise1.stack(tg.gaussian_timeseries(length=len(series1)))
            noise2 = noise2.stack(tg.gaussian_timeseries(length=len(series2)))

        exog1 = series1 + noise1
        exog2 = series2 + noise2

        exog1_longer = exog1.concatenate(exog1, ignore_time_axis=True)
        exog2_longer = exog2.concatenate(exog2, ignore_time_axis=True)

        # shortening of pred_len so that exog are enough for the training series prediction
        series1 = series1[:-pred_len]
        series2 = series2[:-pred_len]

        # check runnability with different time series
        model = model_cls(**kwargs)
        model.fit(series1)
        _ = model.predict(n=pred_len)
        _ = model.predict(n=pred_len, series=series2)

        # check probabilistic forecast
        n_samples = 3
        pred1 = model.predict(n=pred_len, num_samples=n_samples)
        pred2 = model.predict(n=pred_len, series=series2, num_samples=n_samples)

        # check that the results with a second custom ts are different from the results given with the training ts
        assert not np.array_equal(pred1.values, pred2.values())

        # check runnability with exogeneous variables
        model = model_cls(**kwargs)
        model.fit(series1, future_covariates=exog1)
        pred1 = model.predict(n=pred_len, future_covariates=exog1)
        pred2 = model.predict(n=pred_len, series=series2, future_covariates=exog2)

        assert not np.array_equal(pred1.values(), pred2.values())

        # check runnability with future covariates with extra time steps in the past compared to the target series
        model = model_cls(**kwargs)
        model.fit(series1, future_covariates=exog1_longer)
        _ = model.predict(n=pred_len, future_covariates=exog1_longer)
        _ = model.predict(n=pred_len, series=series2, future_covariates=exog2_longer)

        # check error is raised if model expects covariates but those are not passed when predicting with new data
        with pytest.raises(ValueError):
            model = model_cls(**kwargs)
            model.fit(series1, future_covariates=exog1)
            model.predict(n=pred_len, series=series2)

        # check error is raised if new future covariates are not wide enough for prediction (on the original series)
        with pytest.raises(ValueError):
            model = model_cls(**kwargs)
            model.fit(series1, future_covariates=exog1)
            model.predict(n=pred_len, future_covariates=exog1[:-pred_len])

        # check error is raised if new future covariates are not wide enough for prediction (on a new series)
        with pytest.raises(ValueError):
            model = model_cls(**kwargs)
            model.fit(series1, future_covariates=exog1)
            model.predict(
                n=pred_len, series=series2, future_covariates=exog2[:-pred_len]
            )
        # and checking the case with insufficient historic future covariates
        with pytest.raises(ValueError):
            model = model_cls(**kwargs)
            model.fit(series1, future_covariates=exog1)
            model.predict(
                n=pred_len, series=series2, future_covariates=exog2[pred_len:]
            )

        # verify that we can still forecast the original training series after predicting a new target series
        model = model_cls(**kwargs)
        model.fit(series1, future_covariates=exog1)
        pred1 = model.predict(n=pred_len, future_covariates=exog1)
        model.predict(n=pred_len, series=series2, future_covariates=exog2)
        pred3 = model.predict(n=pred_len, future_covariates=exog1)

        np.testing.assert_array_equal(pred1.values(), pred3.values())
        model.backtest(series1, future_covariates=exog1, start=0.5, retrain=False)

    @patch("typing.Callable", autospec=retrain_func, return_value=True)
    @pytest.mark.parametrize(
        "params",
        [  # tuple of (model class, retrain-able, multivariate, retrain parameter, model type, uni/multivariate args)
            (
                ExponentialSmoothing,
                {"seasonal_periods": 12},
                False,
                False,
                "hello",
                "LocalForecastingModel",
                None,
            ),
            (
                ExponentialSmoothing,
                {"seasonal_periods": 12},
                False,
                False,
                True,
                "LocalForecastingModel",
                None,
            ),
            (
                ExponentialSmoothing,
                {"seasonal_periods": 12},
                False,
                False,
                -2,
                "LocalForecastingModel",
                None,
            ),
            (
                ExponentialSmoothing,
                {"seasonal_periods": 12},
                False,
                False,
                2,
                "LocalForecastingModel",
                None,
            ),
            (
                ExponentialSmoothing,
                {"seasonal_periods": 12},
                False,
                False,
                "patch_retrain_func",
                "LocalForecastingModel",
                None,
            ),
            (
                LinearRegressionModel,
                {},
                True,
                False,
                True,
                "GlobalForecastingModel",
                "lr_univ_args",
            ),
            (
                LinearRegressionModel,
                {},
                True,
                False,
                2,
                "GlobalForecastingModel",
                "lr_univ_args",
            ),
            (
                LinearRegressionModel,
                {},
                True,
                False,
                "patch_retrain_func",
                "GlobalForecastingModel",
                "lr_univ_args",
            ),
            (
                LinearRegressionModel,
                {},
                True,
                True,
                True,
                "GlobalForecastingModel",
                "lr_multi_args",
            ),
            (
                LinearRegressionModel,
                {},
                True,
                True,
                2,
                "GlobalForecastingModel",
                "lr_multi_args",
            ),
            (
                LinearRegressionModel,
                {},
                True,
                True,
                "patch_retrain_func",
                "GlobalForecastingModel",
                "lr_multi_args,",
            ),
        ],
    )
    def test_backtest_retrain(self, patch_retrain_func, params):
        """
        Test backtest method with different retrain arguments
        """
        (
            model_cls,
            model_kwargs,
            retrainable,
            multivariate,
            retrain,
            model_type,
            variate_args,
        ) = params
        if variate_args is not None:
            if variate_args == "lr_univ_args":
                model_kwargs = {"lags": [-1, -2, -3], **model_kwargs}
            else:  # "lr_multiv_args"
                model_kwargs = {
                    "lags": [-1, -2, -3],
                    "lags_past_covariates": [-1, -2, -3],
                    **model_kwargs,
                }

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
        n_fc_expected = 3
        series = self.ts_pass_train[: model.min_train_series_length + n_fc_expected]

        retrain_patched = False
        if str(retrain) == "patch_retrain_func":
            retrain = patch_retrain_func
            retrain.call_count = 0
            # first call is from sanity check, afterwards it's called at each forecast iteration
            retrain.side_effect = [True] + [
                bool((idx + 1) % 2) for idx in range(n_fc_expected)
            ]
            retrain_patched = True

        if (
            not isinstance(retrain, int | bool | Callable)
            or (isinstance(retrain, int) and retrain < 0)
            or (isinstance(retrain, (Callable)) and (not retrainable))
            or ((retrain != 1) and (not retrainable))
        ):
            with pytest.raises(ValueError):
                _ = model.historical_forecasts(series, retrain=retrain)
            return

        # run backtest
        _ = model.historical_forecasts(
            series,
            past_covariates=series if multivariate else None,
            retrain=retrain,
        )

        expected_fit_calls = (
            n_fc_expected if retrain is True else math.ceil(n_fc_expected / 2)
        )
        assert len(model.fit_calls) == expected_fit_calls
        assert len(model.pred_calls) == n_fc_expected

        if retrain_patched:
            # check that patch_retrain_func has been called at each iteration (+1 for initial sanity check)
            assert retrain.call_count == n_fc_expected + 1

    @pytest.mark.parametrize(
        "config",
        [  # tuple of (model, expected string representation)
            (ExponentialSmoothing(), "ExponentialSmoothing()"),  # no params changed
            (ARIMA(1, 1, 1), "ARIMA(p=1, q=1)"),  # default value for a param
            (
                KalmanForecaster(
                    add_encoders={"cyclic": {"past": ["month"]}}
                ),  # data structure param
                "KalmanForecaster(add_encoders={'cyclic': {'past': ['month']}})",
            ),
            (
                Theta(
                    theta=12,
                    seasonality_period=3,
                    season_mode=ADDITIVE,
                ),
                "Theta(theta=12, seasonality_period=3, season_mode=additive)",
            ),
        ],
    )
    def test_model_str_call(self, config):
        model, expected = config
        assert expected == str(model)

    @pytest.mark.parametrize(
        "config",
        [  # tuple of (model, expected representation)
            (
                ExponentialSmoothing(),
                "ExponentialSmoothing(trend=additive, damped=False, seasonal=additive, "
                + "seasonal_periods=None, error=add, random_errors=None, random_state=None, min_train_length=None, "
                + "kwargs=None)",
            ),  # no params changed
            (
                ARIMA(1, 1, 1),
                "ARIMA(p=1, d=1, q=1, seasonal_order=(0, 0, 0, 0), trend=None, enforce_stationarity=True, "
                + "enforce_invertibility=True, random_state=None, add_encoders=None, "
                + "min_train_length=None)",
            ),  # default value for a param
        ],
    )
    def test_model_repr_call(self, config):
        model, expected = config
        assert expected == repr(model)


class TestForecastingModelInputValidation:
    series = AirPassengersDataset().load()

    def test_gridsearch_mutually_exclusive_args(self):
        with pytest.raises(ValueError, match="exactly one of the arguments"):
            NaiveDrift.gridsearch(
                parameters={},
                series=self.series,
                forecast_horizon=None,
                val_series=None,
                use_fitted_values=False,
            )
        with pytest.raises(ValueError, match="exactly one of the arguments"):
            NaiveDrift.gridsearch(
                parameters={},
                series=self.series,
                forecast_horizon=5,
                val_series=self.series[-10:],
            )

    def test_gridsearch_use_fitted_values_unsupported(self):
        with pytest.raises(ValueError, match="fitted_values"):
            NaiveDrift.gridsearch(
                parameters={},
                series=self.series,
                use_fitted_values=True,
            )

    def test_gridsearch_val_series_width_mismatch(self):
        multi = self.series.stack(self.series)
        with pytest.raises(ValueError, match="same number of components"):
            NaiveDrift.gridsearch(
                parameters={},
                series=self.series,
                val_series=multi,
            )

    def test_generate_encodings_not_available(self):
        model = NaiveDrift()
        model.fit(self.series)
        with pytest.raises(ValueError, match="Encodings are not available"):
            model.generate_fit_encodings(series=self.series)
        with pytest.raises(ValueError, match="Encodings are not available"):
            model.generate_predict_encodings(n=1, series=self.series)
        with pytest.raises(ValueError, match="Encodings are not available"):
            model.generate_fit_predict_encodings(n=1, series=self.series)

    def test_load_nonexistent_path(self):
        from darts.models.forecasting.forecasting_model import ForecastingModel

        with pytest.raises(ValueError, match="doesn't exist"):
            ForecastingModel.load("/nonexistent/path/model.pkl")

    def test_transferable_local_model_generate_predict_encodings_unavailable(self):
        model = ARIMA()
        model.fit(self.series)
        with pytest.raises(ValueError, match="Encodings are not available"):
            model.generate_predict_encodings(n=1, series=self.series)

    @pytest.mark.parametrize(
        "model_cls",
        [ARIMA, VARIMA, Theta, FourTheta, FFT, KalmanForecaster]
        + ([Prophet] if PROPHET_AVAILABLE else []),
    )
    def test_min_train_length_on_local_models(self, model_cls):
        # the default minimum required training series length is unchanged
        assert model_cls().min_train_series_length >= 3
        # `min_train_length` overrides the default requirement
        assert model_cls(min_train_length=2).min_train_series_length == 2
        # invalid values are rejected
        with pytest.raises(ValueError, match="`min_train_length` must be"):
            model_cls(min_train_length=0)


class TestModelCreationParams:
    def test_concurrent_model_creation_is_thread_safe(self):
        barrier = threading.Barrier(2, timeout=10)

        barrier_enabled = [True]

        class _SlowNaiveSeasonal(NaiveSeasonal):
            def __init__(self, K: int = 1):
                if barrier_enabled[0]:
                    barrier.wait()
                super().__init__(K=K)

        with ThreadPoolExecutor(max_workers=2) as executor:
            future1 = executor.submit(lambda: _SlowNaiveSeasonal(K=1))
            future2 = executor.submit(lambda: _SlowNaiveSeasonal(K=2))
            model1 = future1.result()
            model2 = future2.result()

        assert model1.model_params["K"] == 1
        assert model1.K == 1
        barrier_enabled[0] = False
        assert model1.untrained_model().model_params["K"] == 1

        assert model2.model_params["K"] == 2
        assert model2.K == 2
        assert model2.untrained_model().model_params["K"] == 2

    def test_nested_model_creation_keeps_outer_params(self):
        class _Outer(NaiveSeasonal):
            def __init__(self, K: int = 1):
                self.inner = NaiveSeasonal(K=2)
                super().__init__(K=K)

        outer = _Outer(K=3)
        assert outer.model_params == {"K": 3}
        assert outer.inner.model_params == {"K": 2}

        ensemble = RegressionEnsembleModel(
            [NaiveSeasonal(K=1), NaiveSeasonal(K=2)], regression_train_n_points=10
        )
        assert "forecasting_models" in ensemble.model_params
        assert ensemble.model_params["regression_train_n_points"] == 10
        assert ensemble.forecasting_models[0].model_params["K"] == 1
        assert ensemble.forecasting_models[1].model_params["K"] == 2
        assert "lags" not in ensemble.model_params

    def test_failed_model_creation_does_not_leak_params(self):
        class _FailingModel(NaiveSeasonal):
            def __init__(self, K: int = 1):
                raise ValueError("Fail")

        with pytest.raises(ValueError):
            _FailingModel(K=4)

        subsequent = NaiveSeasonal(K=5)
        assert subsequent.model_params == {"K": 5}
        assert subsequent.untrained_model().model_params == {"K": 5}
