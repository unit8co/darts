import logging

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from darts import TimeSeries
from darts.metrics import mape, rmse
from darts.models import (
    LinearRegressionModel,
    NaiveDrift,
    NaiveSeasonal,
    RandomForestModel,
    RegressionEnsembleModel,
    SKLearnModel,
    Theta,
)
from darts.models.forecasting.forecasting_model import (
    FutureCovariatesLocalForecastingModel,
)
from darts.tests.conftest import TORCH_AVAILABLE, tfm_kwargs
from darts.tests.models.forecasting.test_ensemble_models import _make_ts
from darts.tests.models.forecasting.test_sklearn_models import train_test_split
from darts.tests.parametrize_helpers import param_product
from darts.utils import timeseries_generation as tg

if TORCH_AVAILABLE:
    import torch

    from darts.models import BlockRNNModel, RNNModel


class NaiveFutureCovariatesModel(FutureCovariatesLocalForecastingModel):
    """Simple local model that accepts future covariates"""

    def __init__(self, K: int):
        super().__init__()
        self.K = K

    @property
    def supports_multivariate(self) -> bool:
        return True

    @property
    def _target_window_lengths(self):
        return max(self.K, 3), 0

    def _fit(self, *args, **kwargs):
        super()._fit(*args, **kwargs)
        return self

    def _predict(self, n, *args, **kwargs):
        super()._predict(n, *args, **kwargs)
        return self._build_forecast_series(
            np.zeros((n,) + self.training_series.shape[1:])
        )


class TestRegressionEnsembleModels:
    RANDOM_SEED = 111

    sine_series = tg.sine_timeseries(
        value_frequency=(1 / 5), value_y_offset=10, length=50
    )
    lin_series = tg.linear_timeseries(length=50)

    combined = sine_series + lin_series

    seq1 = [_make_ts(0), _make_ts(10), _make_ts(20)]
    cov1 = [_make_ts(5), _make_ts(15), _make_ts(25)]

    seq2 = [_make_ts(0, 20), _make_ts(10, 20), _make_ts(20, 20)]
    cov2 = [_make_ts(5, 30), _make_ts(15, 30), _make_ts(25, 30)]

    # dummy feature and target TimeSeries instances
    ts_periodic = tg.sine_timeseries(length=500)
    ts_gaussian = tg.gaussian_timeseries(length=500)
    ts_random_walk = tg.random_walk_timeseries(length=500)

    ts_cov1 = ts_periodic.stack(ts_gaussian)
    ts_cov1 = ts_cov1.to_dataframe()
    ts_cov1.columns = ["Periodic", "Gaussian"]
    ts_cov1 = TimeSeries.from_dataframe(ts_cov1)
    ts_sum1: TimeSeries = ts_periodic + ts_gaussian

    ts_cov2 = ts_sum1.stack(ts_random_walk)
    ts_sum2 = ts_sum1 + ts_random_walk

    def get_local_models(self):
        return [NaiveDrift(), NaiveSeasonal(5), NaiveSeasonal(10)]

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    def get_global_models(
        self, output_chunk_length=5, input_chunk_length=20, training_length=24
    ):
        return [
            RNNModel(
                input_chunk_length=input_chunk_length,
                training_length=training_length,
                n_epochs=1,
                random_state=42,
                **tfm_kwargs,
            ),
            BlockRNNModel(
                input_chunk_length=input_chunk_length,
                output_chunk_length=output_chunk_length,
                n_epochs=1,
                random_state=42,
                **tfm_kwargs,
            ),
        ]

    @staticmethod
    def get_global_ensemble_model(output_chunk_length=5):
        lags = [-1, -2, -5]
        return RegressionEnsembleModel(
            forecasting_models=[
                LinearRegressionModel(
                    lags=lags,
                    lags_past_covariates=lags,
                    output_chunk_length=output_chunk_length,
                ),
                LinearRegressionModel(
                    lags=lags,
                    lags_past_covariates=lags,
                    output_chunk_length=output_chunk_length,
                ),
            ],
            regression_train_n_points=10,
        )

    def test_accepts_different_regression_models(self):
        regr1 = LinearRegression()
        regr2 = RandomForestRegressor()
        regr3 = RandomForestModel(lags_future_covariates=[0])

        model0 = RegressionEnsembleModel(self.get_local_models(), 10)
        model1 = RegressionEnsembleModel(self.get_local_models(), 10, regr1)
        model2 = RegressionEnsembleModel(self.get_local_models(), 10, regr2)
        model3 = RegressionEnsembleModel(self.get_local_models(), 10, regr3)

        models = [model0, model1, model2, model3]
        for model in models:
            model.fit(series=self.combined)
            model.predict(10)

    def test_accepts_one_model(self):
        regr1 = LinearRegression()
        regr2 = RandomForestModel(lags_future_covariates=[0])

        model0 = RegressionEnsembleModel([self.get_local_models()[0]], 10)
        model1 = RegressionEnsembleModel([self.get_local_models()[0]], 10, regr1)
        model2 = RegressionEnsembleModel([self.get_local_models()[0]], 10, regr2)

        models = [model0, model1, model2]
        for model in models:
            model.fit(series=self.combined)
            model.predict(10)

    def test_accept_pretrain_global_models(self):
        linreg1 = LinearRegressionModel(lags=1)
        linreg2 = LinearRegressionModel(lags=2)

        linreg1.fit(self.lin_series[:30])
        linreg2.fit(self.lin_series[:30])

        model_ens = RegressionEnsembleModel(
            forecasting_models=[linreg1, linreg2],
            regression_train_n_points=10,
            train_forecasting_models=False,
        )
        model_ens.fit(self.sine_series[:45])
        model_ens.predict(5)

        # train_forecasting_models=True requires all the model to be reset
        with pytest.raises(ValueError):
            RegressionEnsembleModel(
                forecasting_models=[linreg1, linreg2],
                regression_train_n_points=10,
                train_forecasting_models=True,
            )
        model_ens_ft = RegressionEnsembleModel(
            forecasting_models=[linreg1.untrained_model(), linreg2.untrained_model()],
            regression_train_n_points=10,
            train_forecasting_models=True,
        )
        model_ens_ft.fit(self.sine_series[:45])
        model_ens_ft.predict(5)

    def test_train_n_points(self):
        regr = LinearRegressionModel(lags_future_covariates=[0])

        # same values
        _ = RegressionEnsembleModel(self.get_local_models(), 5, regr)

        # too big value to perform the split
        ensemble = RegressionEnsembleModel(self.get_local_models(), 100)
        with pytest.raises(ValueError):
            ensemble.fit(self.combined)

        ensemble = RegressionEnsembleModel(self.get_local_models(), 50)
        with pytest.raises(ValueError):
            ensemble.fit(self.combined)

        # too big value considering min_train_series_length
        ensemble = RegressionEnsembleModel(self.get_local_models(), 45)
        with pytest.raises(ValueError):
            ensemble.fit(self.combined)

        # using regression_train_n_point=-1 without pretraining
        if TORCH_AVAILABLE:
            with pytest.raises(ValueError):
                RegressionEnsembleModel(
                    self.get_global_models(), regression_train_n_points=-1
                )

        # using regression_train_n_point=-1 with pretraining
        forecasting_models = [
            LinearRegressionModel(lags=1).fit(self.sine_series),
            LinearRegressionModel(lags=3).fit(self.sine_series),
        ]
        ensemble = RegressionEnsembleModel(
            forecasting_models=forecasting_models,
            regression_train_n_points=-1,
            train_forecasting_models=False,
        )
        ensemble.fit(self.combined)

        # 3 values are necessary to predict the first value for the 2nd forecasting model
        assert ensemble.ensemble_model.training_series == self.combined[3:]

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    def test_torch_models_retrain(self):
        model1 = BlockRNNModel(
            input_chunk_length=12,
            output_chunk_length=1,
            random_state=0,
            n_epochs=2,
            **tfm_kwargs,
        )
        model2 = BlockRNNModel(
            input_chunk_length=12,
            output_chunk_length=1,
            random_state=0,
            n_epochs=2,
            **tfm_kwargs,
        )

        ensemble = RegressionEnsembleModel([model1], 5)
        # forecasting model is retrained from scratch with the entire series once the regression model is trained
        ensemble.fit(self.combined)
        model1_fitted = ensemble.forecasting_models[0]
        forecast1 = model1_fitted.predict(3)
        # train torch model outside of ensemble model
        model2.fit(self.combined)
        forecast2 = model2.predict(3)

        assert model1_fitted.training_series.time_index.equals(
            model2.training_series.time_index
        )
        assert forecast1.time_index.equals(forecast2.time_index)
        np.testing.assert_array_almost_equal(forecast1.values(), forecast2.values())

    @pytest.mark.parametrize("config", [(1, 1), (5, 2), (4, 3)])
    def test_train_with_historical_forecasts_no_covs(self, config):
        """
        Training regression model of ensemble with output from historical forecasts instead of predict should
        yield better results when the forecasting models are global and regression_train_n_points >> ocl.

        config[0] : both ocl = 1
        config[1] : both ocl are multiple of regression_train_n_points
        config[2] : ocl1 is multiple, ocl2 is not but series is long enough to shift the historical forecats start
        """
        ocl1, ocl2 = config
        regression_train_n_points = 20
        train, val = self.combined.split_after(self.combined.time_index[-10])

        # using predict to generate the future covs for the ensemble model
        ensemble_predict = RegressionEnsembleModel(
            forecasting_models=[
                LinearRegressionModel(lags=5, output_chunk_length=ocl1),
                LinearRegressionModel(lags=2, output_chunk_length=ocl2),
            ],
            regression_train_n_points=regression_train_n_points,
            train_using_historical_forecasts=False,
        )
        ensemble_predict.fit(train)
        pred_predict = ensemble_predict.predict(len(val))

        assert (
            len(ensemble_predict.ensemble_model.training_series)
            == regression_train_n_points
        )

        # using historical forecasts to generate the future covs for the ensemble model
        ensemble_hist_fct = RegressionEnsembleModel(
            forecasting_models=[
                LinearRegressionModel(lags=5, output_chunk_length=ocl1),
                LinearRegressionModel(lags=2, output_chunk_length=ocl2),
            ],
            regression_train_n_points=regression_train_n_points,
            train_using_historical_forecasts=True,
        )
        ensemble_hist_fct.fit(train)
        pred_hist_fct = ensemble_hist_fct.predict(len(val))

        assert (
            len(ensemble_hist_fct.ensemble_model.training_series)
            == regression_train_n_points
        )

        mape_hfc, mape_pred = mape(pred_hist_fct, val), mape(pred_predict, val)
        assert mape_hfc < mape_pred or mape_hfc == pytest.approx(mape_pred)

        rmse_hfc, rmse_pred = rmse(pred_hist_fct, val), rmse(pred_predict, val)
        assert rmse_hfc < rmse_pred or rmse_hfc == pytest.approx(rmse_pred)

    def test_train_with_historical_forecasts_warn_fewer_predictions(self, caplog):
        regression_train_n_points = 20
        icl = 5
        series = tg.linear_timeseries(length=regression_train_n_points + icl)

        base_model = LinearRegressionModel(
            lags=icl, lags_past_covariates=icl, output_chunk_length=1
        ).fit(series=series, past_covariates=series)
        ensemble = RegressionEnsembleModel(
            forecasting_models=[base_model],
            regression_train_n_points=regression_train_n_points,
            train_using_historical_forecasts=True,
            train_forecasting_models=False,
            show_warnings=True,
        )
        with caplog.at_level(logging.WARNING):
            ensemble.fit(series=series, past_covariates=series[1:])
        assert "Generated fewer forecasts than the requested" in caplog.text
        caplog.clear()

        with caplog.at_level(logging.WARNING):
            ensemble.fit(series=series, past_covariates=series)
        assert "Generated fewer forecasts than the requested" not in caplog.text
        caplog.clear()

    @pytest.mark.parametrize(
        "config",
        [(1, 1), (5, 2), (4, 3)],
    )
    def test_train_with_historical_forecasts_with_covs(self, config):
        """
        config[0] : both ocl = 1, covs are long enough
        config[1] : both ocl are multiple, covs are long enough
        config[2] : ocl1 multiple, ocl2 not multiple
        """
        ocl1, ocl2 = config
        regression_train_n_points = 10
        # shortening the series to make test simpler, 10 for forecasting models, 20 for the regression model
        ts = self.combined[:30]

        # past covariates starts 5 steps before the target series
        past_covs = tg.linear_timeseries(
            start=ts.start_time() - 5 * ts.freq,
            length=len(ts) + 5,
        )

        ensemble = RegressionEnsembleModel(
            forecasting_models=[
                LinearRegressionModel(
                    lags=5, lags_past_covariates=5, output_chunk_length=ocl1
                ),
                LinearRegressionModel(
                    lags=2, lags_past_covariates=5, output_chunk_length=ocl2
                ),
            ],
            regression_train_n_points=regression_train_n_points,
            train_using_historical_forecasts=True,
        )
        # covariates have the appropriate length
        ensemble.fit(ts, past_covariates=past_covs)
        assert len(ensemble.ensemble_model.training_series) == regression_train_n_points
        # since past covariates extend far in the past, they are available for the regression model

        # future covariates finishes 5 steps after the target series
        future_covs = tg.linear_timeseries(
            start=ts.start_time(),
            length=len(ts) + 2,
        )

        ensemble = RegressionEnsembleModel(
            forecasting_models=[
                LinearRegressionModel(
                    lags=2, lags_future_covariates=[1, 2], output_chunk_length=ocl1
                ),
                LinearRegressionModel(
                    lags=1, lags_future_covariates=[1, 2], output_chunk_length=ocl2
                ),
            ],
            regression_train_n_points=regression_train_n_points,
            train_using_historical_forecasts=True,
        )

        # covariates have the appropriate length
        ensemble.fit(ts, future_covariates=future_covs)
        assert len(ensemble.ensemble_model.training_series) == regression_train_n_points

        with pytest.raises(ValueError):
            # covariates are too short (ends too early)
            ensemble.fit(ts, future_covariates=future_covs[: -min(ocl1, ocl2)])

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    def test_train_predict_global_models_univar(self):
        ensemble_models = self.get_global_models(output_chunk_length=10)
        ensemble_models.append(SKLearnModel(lags=1))
        ensemble = RegressionEnsembleModel(ensemble_models, 10)
        ensemble.fit(series=self.combined)
        ensemble.predict(10)

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    def test_train_predict_global_models_multivar_no_covariates(self):
        ensemble_models = self.get_global_models(output_chunk_length=10)
        ensemble_models.append(SKLearnModel(lags=1))
        ensemble = RegressionEnsembleModel(ensemble_models, 10)
        ensemble.fit(self.seq1)
        ensemble.predict(10, self.seq1)

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    def test_train_predict_global_models_multivar_with_covariates(self):
        ensemble_models = self.get_global_models(output_chunk_length=10)
        ensemble_models.append(SKLearnModel(lags=1, lags_past_covariates=[-1]))
        ensemble = RegressionEnsembleModel(ensemble_models, 10)
        ensemble.fit(self.seq1, self.cov1)
        ensemble.predict(10, self.seq2, self.cov2)

    def test_train_predict_models_with_future_covariates(self):
        ensemble_models = [
            LinearRegressionModel(lags=1, lags_future_covariates=[1]),
            RandomForestModel(lags=1, lags_future_covariates=[1]),
        ]
        ensemble = RegressionEnsembleModel(ensemble_models, 10)
        ensemble.fit(self.sine_series, future_covariates=self.ts_cov1)
        # expected number of coefs is lags*components -> we have 1 lag for each target (1 comp)
        # and future covs (2 comp)
        expected_coefs = len(self.sine_series.components) + len(self.ts_cov1.components)
        assert len(ensemble.forecasting_models[0].model.coef_) == expected_coefs
        ensemble.predict(10, self.sine_series, future_covariates=self.ts_cov1)

    def test_predict_with_target(self):
        series_long = self.combined
        series_short = series_long[:25]

        # train with a single series
        ensemble_model = self.get_global_ensemble_model()
        ensemble_model.fit(series_short, past_covariates=series_long)
        # predict after end of train series
        preds = ensemble_model.predict(n=5, past_covariates=series_long)
        assert isinstance(preds, TimeSeries)
        # predict a new target series
        preds = ensemble_model.predict(
            n=5, series=series_long, past_covariates=series_long
        )
        assert isinstance(preds, TimeSeries)
        # predict multiple target series
        preds = ensemble_model.predict(
            n=5, series=[series_long] * 2, past_covariates=[series_long] * 2
        )
        assert isinstance(preds, list) and len(preds) == 2
        # predict single target series in list
        preds = ensemble_model.predict(
            n=5, series=[series_long], past_covariates=[series_long]
        )
        assert isinstance(preds, list) and len(preds) == 1

        # train with multiple series
        ensemble_model = self.get_global_ensemble_model()
        ensemble_model.fit([series_short] * 2, past_covariates=[series_long] * 2)
        with pytest.raises(ValueError):
            # predict without passing series should raise an error
            ensemble_model.predict(n=5, past_covariates=series_long)
        # predict a new target series
        preds = ensemble_model.predict(
            n=5, series=series_long, past_covariates=series_long
        )
        assert isinstance(preds, TimeSeries)
        # predict multiple target series
        preds = ensemble_model.predict(
            n=5, series=[series_long] * 2, past_covariates=[series_long] * 2
        )
        assert isinstance(preds, list) and len(preds) == 2
        # predict single target series in list
        preds = ensemble_model.predict(
            n=5, series=[series_long], past_covariates=[series_long]
        )
        assert isinstance(preds, list) and len(preds) == 1

    def helper_test_models_accuracy(
        self, model_instance, n, series, past_covariates, min_rmse
    ):
        # for every model, test whether it predicts the target with a minimum r2 score of `min_rmse`
        train_series, test_series = train_test_split(series, pd.Timestamp("20010101"))
        train_past_covariates, _ = train_test_split(
            past_covariates, pd.Timestamp("20010101")
        )

        model_instance.fit(series=train_series, past_covariates=train_past_covariates)
        prediction = model_instance.predict(n=n, past_covariates=past_covariates)
        current_rmse = rmse(test_series, prediction)

        assert current_rmse <= min_rmse, (
            f"Model was not able to denoise data. A rmse score of {current_rmse} was recorded."
        )

    def denoising_input(self):
        np.random.seed(self.RANDOM_SEED)

        ts_periodic = tg.sine_timeseries(length=500)
        ts_gaussian = tg.gaussian_timeseries(length=500)
        ts_random_walk = tg.random_walk_timeseries(length=500)

        ts_cov1 = ts_periodic.stack(ts_gaussian)
        ts_cov1 = ts_cov1.to_dataframe()
        ts_cov1.columns = ["Periodic", "Gaussian"]
        ts_cov1 = TimeSeries.from_dataframe(ts_cov1)
        ts_sum1 = ts_periodic + ts_gaussian

        ts_cov2 = ts_sum1.stack(ts_random_walk)
        ts_sum2 = ts_sum1 + ts_random_walk

        return ts_sum1, ts_cov1, ts_sum2, ts_cov2

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    def test_ensemble_models_denoising(self):
        # for every model, test whether it correctly denoises ts_sum using ts_gaussian and ts_sum as inputs
        # WARNING: this test isn't numerically stable, changing self.RANDOM_SEED can lead to exploding coefficients
        horizon = 10
        ts_sum1, ts_cov1, _, _ = self.denoising_input()
        torch.manual_seed(self.RANDOM_SEED)

        ensemble_models = [
            RNNModel(
                input_chunk_length=20,
                output_chunk_length=horizon,
                n_epochs=1,
                random_state=self.RANDOM_SEED,
                **tfm_kwargs,
            ),
            BlockRNNModel(
                input_chunk_length=20,
                output_chunk_length=horizon,
                n_epochs=1,
                random_state=self.RANDOM_SEED,
                **tfm_kwargs,
            ),
            SKLearnModel(lags_past_covariates=[-1]),
        ]

        ensemble = RegressionEnsembleModel(ensemble_models, horizon)
        self.helper_test_models_accuracy(ensemble, horizon, ts_sum1, ts_cov1, 3)

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    def test_ensemble_models_denoising_multi_input(self):
        # for every model, test whether it correctly denoises ts_sum_2 using ts_random_multi and ts_sum_2 as inputs
        # WARNING: this test isn't numerically stable, changing self.RANDOM_SEED can lead to exploding coefficients
        horizon = 10
        _, _, ts_sum2, ts_cov2 = self.denoising_input()
        torch.manual_seed(self.RANDOM_SEED)

        ensemble_models = [
            RNNModel(
                input_chunk_length=20,
                output_chunk_length=horizon,
                n_epochs=1,
                random_state=self.RANDOM_SEED,
                **tfm_kwargs,
            ),
            BlockRNNModel(
                input_chunk_length=20,
                output_chunk_length=horizon,
                n_epochs=1,
                random_state=self.RANDOM_SEED,
                **tfm_kwargs,
            ),
            SKLearnModel(lags_past_covariates=[-1]),
            SKLearnModel(lags_past_covariates=[-1]),
        ]

        ensemble = RegressionEnsembleModel(ensemble_models, horizon)
        self.helper_test_models_accuracy(ensemble, horizon, ts_sum2, ts_cov2, 3)

    def test_call_backtest_regression_ensemble_local_models(self):
        regr_train_n = 10
        ensemble = RegressionEnsembleModel(
            forecasting_models=[NaiveSeasonal(5), Theta(2, 5)],
            regression_train_n_points=regr_train_n,
        )
        assert (
            max(m_.min_train_series_length for m_ in ensemble.forecasting_models) == 10
        )
        # 10 from training the forecasting models, and 10 from training the regression model
        assert ensemble.min_train_series_length == 10 + regr_train_n

        ensemble.fit(self.sine_series)
        # -10 comes from the maximum minimum train series length of all models
        assert ensemble.extreme_lags == (
            -10,
            -1,
            None,
            None,
            None,
            None,
            0,
        )
        preds = ensemble.historical_forecasts(self.sine_series)

        expected_start = (
            self.sine_series.start_time() + (10 + regr_train_n) * self.sine_series.freq
        )
        assert preds.start_time() == expected_start
        ensemble.backtest(self.sine_series)

    @pytest.mark.parametrize(
        "config",
        param_product(
            [
                (
                    2,
                    10,
                ),  # the 2 points are within first output chunk of m2 (4) -> min length=icl + ocl
                (4, 12),  # same as above
                (
                    5,
                    13,
                ),  # the fifth point is outside the first output chunk of m2 (4) -> min length=icl + ocl + 1
            ],
            [
                ("local", "local"),
                ("local", "sklearn"),
            ]
            + [
                ("local", "torch"),
            ]
            if TORCH_AVAILABLE
            else [],
            [False, True],
        ),
    )
    def test_with_fcm_retrain_local_and_global(self, config):
        """Test the case where the forecasting models (global and local) are retrained and the ensemble model is also
        trained. In this case, the minimum training length depends on the forecasting models' min_train_samples
        since they are retrained.
        """
        (n_points, expected_min_length), (m1_type, m2_type), multi_series = config

        m1 = NaiveSeasonal(K=4)
        # icl = K
        assert m1._target_window_lengths == (4, 0)

        if m2_type == "sklearn":
            m2 = LinearRegressionModel(lags=3, output_chunk_length=4)
        elif m2_type == "local":
            m2 = NaiveSeasonal(K=3)
            # local models have no fixed output window (vs 4 for global models)
            expected_min_length -= 4
        else:
            m2 = BlockRNNModel(
                input_chunk_length=3, output_chunk_length=4, **tfm_kwargs, n_epochs=1
            )

        self.helper_test_min_train_series_requirements(
            models=[m1, m2],
            n_points=n_points,
            train_fcm=True,
            train_with_hfc=False,
            expected_min_length=expected_min_length,
            multi_series=multi_series,
        )

    @pytest.mark.parametrize(
        "config",
        param_product(
            [
                (
                    2,
                    10,
                ),  # the 2 points are within first output chunk of m2 (4) -> min length=icl + ocl
                (4, 12),  # same as above
                (
                    5,
                    13,
                ),  # the fifth point is outside the first output chunk of m2 (4) -> min length=icl + ocl + 1
            ],
            [
                ("sklearn", "sklearn"),
            ]
            + [
                ("sklearn", "torch"),
                ("torch", "torch"),
            ]
            if TORCH_AVAILABLE
            else [],
            [True, False],
            [False, True],
        ),
    )
    def test_with_fcm_retrain_global_only(self, config):
        """Test the case where the forecasting models (global only) are retrained and the ensemble model is also
        trained. In this case, the minimum training length depends on the forecasting models' min_train_samples
        since they are retrained.
        """
        (
            (n_points, expected_min_length),
            (m1_type, m2_type),
            train_with_hfc,
            multi_series,
        ) = config

        if m1_type == "sklearn":
            m1 = LinearRegressionModel(lags=4, output_chunk_length=1)
        else:
            m1 = BlockRNNModel(
                input_chunk_length=4, output_chunk_length=1, **tfm_kwargs, n_epochs=1
            )

        if m2_type == "sklearn":
            m2 = LinearRegressionModel(lags=3, output_chunk_length=4)
        else:
            m2 = BlockRNNModel(
                input_chunk_length=3, output_chunk_length=4, **tfm_kwargs, n_epochs=1
            )

        self.helper_test_min_train_series_requirements(
            models=[m1, m2],
            n_points=n_points,
            train_fcm=True,
            train_with_hfc=train_with_hfc,
            expected_min_length=expected_min_length,
            multi_series=multi_series,
        )

    @pytest.mark.parametrize(
        "config",
        param_product(
            [
                (
                    -1,
                    8,
                ),  # -1 means at least one sample which is within first output chunk of m2 (4) -> min length=icl + ocl
                (
                    2,
                    8,
                ),  # the 2 points are within first output chunk of m2 (4) -> min length=icl + ocl
                (4, 8),  # same as above
                (
                    5,
                    9,
                ),  # the fifth point is outside the first output chunk of m2 (4) -> min length=icl + ocl + 1
            ],
            [True, False],
            [False, True],
        ),
    )
    def test_without_fcm_retrain_global_only(self, config):
        """Test the case where the forecasting models (global only) are pretrained and only the ensemble model is
        trained. In this case, the minimum training length does not depend on the forecasting models' min_train_samples
        since they are not retrained.
        """

        (n_points, expected_min_length), train_with_hfc, multi_series = config
        m1 = LinearRegressionModel(lags=4, output_chunk_length=1)
        if TORCH_AVAILABLE:
            m2 = BlockRNNModel(3, 4, **tfm_kwargs, n_epochs=1)
        else:
            m2 = LinearRegressionModel(lags=3, output_chunk_length=4)
        for model in [m1, m2]:
            model.fit(self.sine_series[: model.min_train_series_length])

        self.helper_test_min_train_series_requirements(
            models=[m1, m2],
            n_points=n_points,
            train_fcm=False,
            train_with_hfc=train_with_hfc,
            expected_min_length=expected_min_length,
            multi_series=multi_series,
        )

    def helper_test_min_train_series_requirements(
        self,
        models,
        n_points,
        train_fcm,
        train_with_hfc,
        expected_min_length,
        multi_series,
    ):
        ensemble = RegressionEnsembleModel(
            forecasting_models=models,
            regression_train_n_points=n_points,
            train_forecasting_models=train_fcm,
            train_using_historical_forecasts=train_with_hfc,
        )

        if train_fcm:
            min_samples_fc = (
                max(m_.min_train_samples for m_ in ensemble.forecasting_models) - 1
            )
        else:
            min_samples_fc = 0
        assert ensemble.min_train_series_length == expected_min_length + min_samples_fc

        # using the minimum length and `overlap_end=True` should return a single forecast
        series = self.sine_series[: ensemble.min_train_series_length]
        if multi_series:
            series = [series, series.shift(1)]
        hfc = ensemble.historical_forecasts(
            series=series,
            retrain=True,
            overlap_end=True,
            last_points_only=False,
        )
        if not multi_series:
            series = [series]
            hfc = [hfc]

        for series_, hfc_ in zip(series, hfc):
            assert len(hfc_) == 1
            assert hfc_[0].start_time() == series_.end_time() + series_.freq

        series = series[0]
        # anything less than min_train_series_length should raise an error
        with pytest.raises(ValueError) as exc:
            _ = ensemble.historical_forecasts(
                series=series[:-1],
                retrain=True,
                overlap_end=True,
                last_points_only=False,
            )
        assert str(exc.value).startswith("Cannot build any dataset to train the model")
        with pytest.raises(ValueError) as exc:
            _ = ensemble.fit(series=series[:-1])
        assert str(exc.value).startswith(
            f"`series` must have a minimum length of `{ensemble.min_train_series_length}` to fit the model."
        )

    def test_extreme_lags(self):
        # forecasting models do not use target lags
        train_n_points = 10
        model1 = RandomForestModel(
            lags_future_covariates=[0],
        )
        model2 = SKLearnModel(lags_past_covariates=3)
        model = RegressionEnsembleModel(
            forecasting_models=[model1, model2],
            regression_train_n_points=train_n_points,
        )

        assert model.extreme_lags == (None, 0, -3, -1, 0, 0, 0)
        assert model.min_train_samples == model2.min_train_samples + train_n_points

        # mix of all the lags
        model3 = RandomForestModel(
            lags_future_covariates=[-2, 5],
        )
        model4 = SKLearnModel(lags=[-7, -3], lags_past_covariates=3)
        model = RegressionEnsembleModel(
            forecasting_models=[model3, model4],
            regression_train_n_points=train_n_points,
        )

        assert model.extreme_lags == (-7, 0, -3, -1, -2, 5, 0)
        assert model.min_train_samples == model3.min_train_samples + train_n_points

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch")
    @pytest.mark.parametrize("rnn_out_larger", [False, True])
    def test_extreme_lags_torch(self, rnn_out_larger):
        # test RNN case which has the 8th extreme lags element (max_target_lag_train)
        train_n_points = 2
        icl = 20
        if rnn_out_larger:
            ocl = 1
        else:
            ocl = 20
        training_length = 24
        model = RegressionEnsembleModel(
            forecasting_models=self.get_global_models(ocl, icl, training_length),
            regression_train_n_points=train_n_points,
        )
        # RNN's training length requires more samples (training_length - icl + 1)
        # plus the points for training the regression ensemble model
        expected_samples = (training_length - icl + 1) + train_n_points
        assert model.extreme_lags == (
            -icl,
            ocl - 1,
            -icl,  # past covs from BlockRNN
            -1,  # past covs from BlockRNN
            -icl,  # future covs from RNN
            ocl - 1,  # future covs from RNN
            0,
        )
        assert model.min_train_samples == expected_samples
        assert model.min_train_series_length == icl + ocl + (expected_samples - 1)

        series = self.sine_series[: model.min_train_series_length]
        preds = model.historical_forecasts(series, overlap_end=True)
        assert preds.start_time() == series.end_time() + series.freq

        with pytest.raises(ValueError) as exc:
            model.historical_forecasts(series[:-1], overlap_end=True)
        assert str(exc.value).startswith("Cannot build any dataset to train the model")

        with pytest.raises(ValueError) as exc:
            model.fit(series[:-1])
        assert str(exc.value).startswith(
            f"`series` must have a minimum length of `{model.min_train_series_length}` to fit the model."
        )

    def test_stochastic_regression_ensemble_model(self):
        quantiles = [0.25, 0.5, 0.75]

        # probabilistic ensembling model
        linreg_prob = LinearRegressionModel(
            quantiles=quantiles, lags_future_covariates=[0], likelihood="quantile"
        )

        # deterministic ensembling model
        linreg_dete = LinearRegressionModel(lags_future_covariates=[0])

        # every models are probabilistic
        ensemble_allproba = RegressionEnsembleModel(
            forecasting_models=[
                self.get_probabilistic_global_model(lags=[-1, -3], quantiles=quantiles),
                self.get_probabilistic_global_model(lags=[-2, -4], quantiles=quantiles),
            ],
            regression_train_n_points=10,
            regression_model=linreg_prob.untrained_model(),
        )

        assert ensemble_allproba._models_are_probabilistic
        assert ensemble_allproba.supports_probabilistic_prediction
        ensemble_allproba.fit(self.ts_random_walk[:100])
        # probabilistic forecasting is supported
        pred = ensemble_allproba.predict(5, num_samples=10)
        assert pred.n_samples == 10

        # forecasting models are a mix of probabilistic and deterministic, probabilistic regressor
        ensemble_mixproba = RegressionEnsembleModel(
            forecasting_models=[
                self.get_probabilistic_global_model(lags=[-1, -3], quantiles=quantiles),
                self.get_deterministic_global_model(lags=[-2, -4]),
            ],
            regression_train_n_points=10,
            regression_model=linreg_prob.untrained_model(),
        )

        assert not ensemble_mixproba._models_are_probabilistic
        assert ensemble_mixproba.supports_probabilistic_prediction
        ensemble_mixproba.fit(self.ts_random_walk[:100])
        # probabilistic forecasting is supported
        pred = ensemble_mixproba.predict(5, num_samples=10)
        assert pred.n_samples == 10

        # forecasting models are a mix of probabilistic and deterministic, probabilistic regressor
        # with regression_train_num_samples > 1
        ensemble_mixproba2 = RegressionEnsembleModel(
            forecasting_models=[
                self.get_probabilistic_global_model(lags=[-1, -3], quantiles=quantiles),
                self.get_deterministic_global_model(lags=[-2, -4]),
            ],
            regression_train_n_points=10,
            regression_model=linreg_prob.untrained_model(),
            regression_train_num_samples=100,
            regression_train_samples_reduction="median",
        )

        assert not ensemble_mixproba2._models_are_probabilistic
        assert ensemble_mixproba2.supports_probabilistic_prediction
        ensemble_mixproba2.fit(self.ts_random_walk[:100])
        pred = ensemble_mixproba2.predict(5, num_samples=10)
        assert pred.n_samples == 10

        # only regression model is probabilistic
        ensemble_proba_reg = RegressionEnsembleModel(
            forecasting_models=[
                self.get_deterministic_global_model(lags=[-1, -3]),
                self.get_deterministic_global_model(lags=[-2, -4]),
            ],
            regression_train_n_points=10,
            regression_model=linreg_prob.untrained_model(),
        )

        assert not ensemble_proba_reg._models_are_probabilistic
        assert ensemble_proba_reg.supports_probabilistic_prediction
        ensemble_proba_reg.fit(self.ts_random_walk[:100])
        # probabilistic forecasting is supported
        pred = ensemble_proba_reg.predict(5, num_samples=10)
        assert pred.n_samples == 10

        # every models but regression model are probabilistics
        ensemble_dete_reg = RegressionEnsembleModel(
            forecasting_models=[
                self.get_probabilistic_global_model(lags=[-1, -3], quantiles=quantiles),
                self.get_probabilistic_global_model(lags=[-2, -4], quantiles=quantiles),
            ],
            regression_train_n_points=10,
            regression_model=linreg_dete.untrained_model(),
        )

        assert ensemble_dete_reg._models_are_probabilistic
        assert not ensemble_dete_reg.supports_probabilistic_prediction
        ensemble_dete_reg.fit(self.ts_random_walk[:100])
        # deterministic forecasting is supported
        ensemble_dete_reg.predict(5, num_samples=1)
        # probabilistic forecasting is not supported
        with pytest.raises(ValueError):
            ensemble_dete_reg.predict(5, num_samples=10)

        # every models are deterministic
        ensemble_alldete = RegressionEnsembleModel(
            forecasting_models=[
                self.get_deterministic_global_model([-1, -3]),
                self.get_deterministic_global_model([-2, -4]),
            ],
            regression_train_n_points=10,
            regression_model=linreg_dete.untrained_model(),
        )

        assert not ensemble_alldete._models_are_probabilistic
        assert not ensemble_alldete.supports_probabilistic_prediction
        ensemble_alldete.fit(self.ts_random_walk[:100])
        # deterministic forecasting is supported
        ensemble_alldete.predict(5, num_samples=1)
        # probabilistic forecasting is not supported
        with pytest.raises(ValueError):
            ensemble_alldete.predict(5, num_samples=10)

        # deterministic forecasters cannot be sampled
        with pytest.raises(ValueError):
            RegressionEnsembleModel(
                forecasting_models=[
                    self.get_deterministic_global_model(lags=[-1, -3]),
                    self.get_deterministic_global_model(lags=[-2, -4]),
                ],
                regression_train_n_points=10,
                regression_model=linreg_prob.untrained_model(),
                regression_train_num_samples=10,
            )

    def test_train_samples_reduction_using_historical_forecasts(self):
        quantiles = [0.25, 0.5, 0.75]

        # probabilistic ensembling model
        base_model = [
            LinearRegressionModel(
                lags=2,
                likelihood="quantile",
                quantiles=quantiles,
            )
        ]

        ensemble_model = LinearRegressionModel(
            lags_future_covariates=(0, 1),
            likelihood="quantile",
            quantiles=quantiles,
        )

        # every models are probabilistic
        model = RegressionEnsembleModel(
            forecasting_models=base_model,
            regression_model=ensemble_model,
            regression_train_n_points=10,
            regression_train_num_samples=100,
            train_using_historical_forecasts=True,
        )

        model.fit(self.sine_series)
        # probabilistic forecasting is supported
        pred = model.predict(5, num_samples=10)
        assert pred.shape == (5, self.sine_series.n_components, 10)

    def test_stochastic_training_regression_ensemble_model(self):
        """
        regression model is deterministic (default) but the forecasting models are
        probabilistic and they can be sampled to train the regression model.
        """
        quantiles = [0.25, 0.5, 0.75]

        def _get_kwargs(mode: str):
            kwargs = dict()
            if mode == "probabilistic":
                model_create_fn = self.get_probabilistic_global_model
                kwargs["quantiles"] = quantiles
            else:
                model_create_fn = self.get_deterministic_global_model

            return dict(
                forecasting_models=[
                    model_create_fn(lags=[-1, -3], **kwargs),
                    model_create_fn(lags=[-2, -4], **kwargs),
                ],
                regression_train_n_points=50,
                regression_train_num_samples=500,
            )

        # cannot sample deterministic forecasting models
        with pytest.raises(ValueError):
            RegressionEnsembleModel(**_get_kwargs("deterministic"))

        # must use appropriate reduction method
        with pytest.raises(ValueError):
            RegressionEnsembleModel(
                regression_train_samples_reduction="wrong",
                **_get_kwargs("probabilistic"),
            )

        # invalid float (not in between 0.<=x<=1.)
        with pytest.raises(ValueError):
            RegressionEnsembleModel(
                regression_train_samples_reduction=1.2,
                **_get_kwargs("probabilistic"),
            )

        # neither float, None, or str
        with pytest.raises(ValueError):
            RegressionEnsembleModel(
                regression_train_samples_reduction=1,
                **_get_kwargs("probabilistic"),
            )

        # by default, does not reduce samples and convert them to components
        ensemble_model_mean = RegressionEnsembleModel(
            regression_train_samples_reduction="mean",
            **_get_kwargs("probabilistic"),
        )

        ensemble_model_median = RegressionEnsembleModel(**_get_kwargs("probabilistic"))
        assert ensemble_model_median.train_samples_reduction == "median"

        ensemble_model_0_5_quantile = RegressionEnsembleModel(
            regression_train_samples_reduction=0.5, **_get_kwargs("probabilistic")
        )

        train, val = self.ts_sum1.split_after(0.9)
        ensemble_model_mean.fit(train)
        ensemble_model_median.fit(train)
        ensemble_model_0_5_quantile.fit(train)

        pred_mean_training = ensemble_model_mean.predict(len(val))
        pred_median_training = ensemble_model_median.predict(len(val))
        pred_0_5_qt_training = ensemble_model_0_5_quantile.predict(len(val))

        assert pred_median_training == pred_0_5_qt_training
        assert (
            pred_mean_training.all_values().shape
            == pred_median_training.all_values().shape
        )

        # deterministic regression model -> deterministic ensemble
        with pytest.raises(ValueError):
            ensemble_model_mean.predict(len(val), num_samples=100)
        with pytest.raises(ValueError):
            ensemble_model_median.predict(len(val), num_samples=100)
        with pytest.raises(ValueError):
            ensemble_model_0_5_quantile.predict(len(val), num_samples=100)

        # possible to use very small regression_train_num_samples
        kwargs_1_sample = _get_kwargs("probabilistic")
        kwargs_1_sample["regression_train_num_samples"] = 1
        ensemble_model_mean_1_sample = RegressionEnsembleModel(**kwargs_1_sample)
        ensemble_model_mean_1_sample.fit(train)
        ensemble_model_mean_1_sample.predict(len(val))

        # multi-series support
        ensemble_model_median.fit([train, train + 100])
        ensemble_model_mean.predict(len(val), series=train)

    def test_train_samples_reduction_quantile_with_deterministic_models(self):
        """Quantile reduction of the training samples must leave the predictions of
        deterministic forecasting models unchanged."""
        model = RegressionEnsembleModel(
            forecasting_models=[
                LinearRegressionModel(lags=5),
                LinearRegressionModel(
                    lags=5,
                    likelihood="quantile",
                    quantiles=[0.1, 0.5, 0.9],
                ),
            ],
            regression_train_n_points=10,
            regression_train_num_samples=10,
            regression_train_samples_reduction=0.5,
        )
        model.fit(self.ts_sum1)
        assert model.predict(3).n_samples == 1

        # deterministic predictions are unchanged, stochastic ones are reduced
        pred_det = TimeSeries.from_values(np.arange(3))
        pred_stoch = TimeSeries.from_values(np.arange(3 * 10).reshape(3, 1, 10))
        reduced = model._predictions_reduction([pred_det, pred_stoch])
        assert reduced[0] == pred_det
        assert reduced[1] == pred_stoch.quantile(0.5)

    def test_predict_likelihood_parameters_univariate_regression_ensemble(self):
        quantiles = [0.05, 0.5, 0.95]
        ensemble = RegressionEnsembleModel(
            [
                self.get_probabilistic_global_model(
                    lags=2, output_chunk_length=2, quantiles=quantiles
                ),
                self.get_probabilistic_global_model(
                    lags=3, output_chunk_length=3, quantiles=quantiles
                ),
            ],
            regression_train_n_points=10,
            regression_model=LinearRegressionModel(
                lags_future_covariates=[0],
                output_chunk_length=4,
                likelihood="quantile",
                quantiles=quantiles,
            ),
        )
        ensemble.fit(self.sine_series)
        pred_ens = ensemble.predict(n=4, predict_likelihood_parameters=True)

        assert all(pred_ens.components == ["sine_q0.050", "sine_q0.500", "sine_q0.950"])
        assert all(
            pred_ens["sine_q0.050"].values() < pred_ens["sine_q0.500"].values()
        ) and all(pred_ens["sine_q0.500"].values() < pred_ens["sine_q0.950"].values())

    def test_predict_likelihood_parameters_multivariate_regression_ensemble(self):
        quantiles = [0.05, 0.5, 0.95]
        multivariate_series = self.sine_series.stack(self.lin_series)

        ensemble = RegressionEnsembleModel(
            [
                self.get_probabilistic_global_model(
                    lags=2, output_chunk_length=2, quantiles=quantiles
                ),
                self.get_probabilistic_global_model(
                    lags=3, output_chunk_length=3, quantiles=quantiles
                ),
            ],
            regression_train_n_points=10,
            regression_model=LinearRegressionModel(
                lags_future_covariates=[0],
                output_chunk_length=4,
                likelihood="quantile",
                quantiles=quantiles,
            ),
        )
        ensemble.fit(multivariate_series)
        pred_ens = ensemble.predict(n=4, predict_likelihood_parameters=True)

        assert all(
            pred_ens.components
            == [
                "sine_q0.050",
                "sine_q0.500",
                "sine_q0.950",
                "linear_q0.050",
                "linear_q0.500",
                "linear_q0.950",
            ]
        )
        assert all(
            pred_ens["sine_q0.050"].values() < pred_ens["sine_q0.500"].values()
        ) and all(pred_ens["sine_q0.500"].values() < pred_ens["sine_q0.950"].values())
        assert all(
            pred_ens["linear_q0.050"].values() < pred_ens["linear_q0.500"].values()
        ) and all(
            pred_ens["linear_q0.500"].values() < pred_ens["linear_q0.950"].values()
        )

    def test_wrong_model_creation_params(self):
        """Since `multi_models=False` requires to shift the regression model lags in the past (outside of the
        forecasting model predictions), it is not supported."""
        forcasting_models = [
            self.get_deterministic_global_model(2),
            self.get_deterministic_global_model([-5, -7]),
        ]
        RegressionEnsembleModel(
            forecasting_models=forcasting_models,
            regression_train_n_points=10,
            regression_model=LinearRegressionModel(
                lags_future_covariates=[0], output_chunk_length=2, multi_models=True
            ),
        )
        with pytest.raises(ValueError):
            RegressionEnsembleModel(
                forecasting_models=forcasting_models,
                regression_train_n_points=10,
                regression_model=LinearRegressionModel(
                    lags_future_covariates=[0],
                    output_chunk_length=2,
                    multi_models=False,
                ),
            )

    def test_invalid_base_models_list(self):
        with pytest.raises(
            ValueError,
            match="`forecasting_models` must be a non-empty list of forecasting models.",
        ):
            RegressionEnsembleModel(
                forecasting_models=1,
                regression_train_n_points=5,
            )

    def test_only_future_lags_allowed(self):
        with pytest.raises(
            ValueError,
            match="lags` and `lags_past_covariates` of `regression_model` must be `None`.",
        ):
            RegressionEnsembleModel(
                forecasting_models=[LinearRegressionModel(lags=2)],
                regression_model=LinearRegressionModel(lags=2),
                regression_train_n_points=5,
            )

    def test_using_hfc_only_for_global_models(self):
        with pytest.raises(
            ValueError,
            match=(
                "`train_using_historical_forecasts=True` is only available "
                "when all `forecasting_models` are global models."
            ),
        ):
            RegressionEnsembleModel(
                forecasting_models=[NaiveSeasonal(K=2)],
                regression_train_n_points=5,
                train_using_historical_forecasts=True,
            )

    @pytest.mark.parametrize("use_auto", [True, False])
    def test_output_chunk_shift_support(self, use_auto):
        shift = 1
        ocl = 2
        m1 = LinearRegressionModel(
            lags=5, output_chunk_length=ocl, output_chunk_shift=shift
        )
        m2 = LinearRegressionModel(
            lags=5, output_chunk_length=ocl, output_chunk_shift=shift
        )

        if use_auto:
            regression_model = None
        else:
            regression_model = LinearRegressionModel(
                output_chunk_length=ocl,
                output_chunk_shift=shift,
                lags_future_covariates=(0, ocl),
            )

        ensemble = RegressionEnsembleModel(
            forecasting_models=[m1, m2],
            regression_train_n_points=10,
            train_using_historical_forecasts=True,
            regression_model=regression_model,
        )

        assert ensemble.ensemble_model.output_chunk_shift == shift
        # lags are `[i + shift for i in range(ocl)]`
        assert ensemble.ensemble_model.tabularizer.lags_for("future").shared == (1, 2)

        ensemble.fit(self.sine_series)

        preds = ensemble.predict(n=1)
        assert (
            preds.start_time()
            == self.sine_series.end_time() + 2 * self.sine_series.freq
        )

        preds = ensemble.predict(n=ocl)
        assert (
            preds.start_time()
            == self.sine_series.end_time() + 2 * self.sine_series.freq
        )

        with pytest.raises(ValueError, match="Cannot perform auto-regression"):
            _ = ensemble.predict(n=ocl + 1)

    def test_shift_mismatch_ensemble_validation(self):
        m1 = LinearRegressionModel(lags=2, output_chunk_shift=1)
        custom_regr = SKLearnModel(lags_future_covariates=[0], output_chunk_shift=0)

        with pytest.raises(
            ValueError,
            match="`regression_model` must use the same `output_chunk_shift`",
        ):
            RegressionEnsembleModel(
                forecasting_models=[m1],
                regression_train_n_points=5,
                regression_model=custom_regr,
                train_using_historical_forecasts=True,
            )

    def test_shift_mismatch_base_models_validation(self):
        m1 = LinearRegressionModel(lags=2, output_chunk_shift=1)
        m2 = LinearRegressionModel(lags=2, output_chunk_shift=2)

        with pytest.raises(
            ValueError,
            match="All base forecasting models must have the same `output_chunk_shift`",
        ):
            RegressionEnsembleModel(
                forecasting_models=[m1, m2],
                regression_train_n_points=5,
            )

    def test_shift_minimum_output_length(self):
        m1 = LinearRegressionModel(lags=2, output_chunk_shift=1, output_chunk_length=2)
        m2 = LinearRegressionModel(lags=2, output_chunk_shift=1, output_chunk_length=3)
        kwargs = dict(
            forecasting_models=[m1, m2],
            train_using_historical_forecasts=True,
            regression_train_n_points=5,
        )

        with pytest.raises(
            ValueError,
            match="With `output_chunk_shift>0`, `regression_model` must use the minimum `output_chunk_length`",
        ):
            RegressionEnsembleModel(
                regression_model=LinearRegressionModel(
                    lags_future_covariates=(0, 2),
                    output_chunk_shift=1,
                    output_chunk_length=3,
                ),
                **kwargs,
            )
        # ocl is the smallest
        model = RegressionEnsembleModel(
            regression_model=LinearRegressionModel(
                lags_future_covariates=(0, 2),
                output_chunk_shift=1,
                output_chunk_length=2,
            ),
            **kwargs,
        )
        pred = model.fit(self.sine_series).predict(n=1)
        assert (
            pred.start_time() == self.sine_series.end_time() + 2 * self.sine_series.freq
        )

    def test_shift_only_supported_for_training_on_historical_forecasts(self):
        train_n_points = 5
        m1 = LinearRegressionModel(
            lags=2, output_chunk_shift=1, output_chunk_length=train_n_points
        )

        with pytest.raises(
            ValueError,
            match="`train_using_historical_forecasts` must be `True` when base models use `output_chunk_shift>0`",
        ):
            _ = RegressionEnsembleModel(
                forecasting_models=[m1],
                regression_train_n_points=train_n_points,
                train_using_historical_forecasts=False,
            )

    def test_train_n_points_too_short(self):
        kwargs = dict(
            forecasting_models=[LinearRegressionModel(lags=2, output_chunk_length=1)],
            regression_model=LinearRegressionModel(
                lags_future_covariates=(0, 4), output_chunk_length=4
            ),
        )
        # train n points just too small
        with pytest.raises(
            ValueError,
            match=r"`regression_train_n_points` \(4\) must be `>=5`",
        ):
            RegressionEnsembleModel(regression_train_n_points=4, **kwargs)

        # train n points large enough
        model = RegressionEnsembleModel(regression_train_n_points=5, **kwargs)
        pred = model.fit(self.sine_series).predict(n=4)
        assert pred.start_time() == self.sine_series.end_time() + self.sine_series.freq

    @pytest.mark.parametrize(
        "config", param_product([True, False], [True, False], [True, False])
    )
    def test_train_n_points_scenarios(self, config):
        multi_series, use_hfc, use_auto_calc = config
        series = (
            [self.sine_series, self.sine_series[:-1]]
            if multi_series
            else self.sine_series
        )
        if multi_series:
            regression_train_n_points = 47
        else:
            regression_train_n_points = 48
        regression_train_n_points = -1 if use_hfc else regression_train_n_points

        m1 = LinearRegressionModel(lags=2)

        m1.fit(series)

        ensemble = RegressionEnsembleModel(
            forecasting_models=[m1],
            regression_train_n_points=regression_train_n_points,
            train_forecasting_models=False,
            train_using_historical_forecasts=use_hfc,
        )

        ensemble.fit(series)
        # train_n_points is the maximum points that can be achieved for all series
        assert ensemble.train_n_points == 48 if not multi_series else 47

        pred = ensemble.predict(n=1, series=series)
        if not multi_series:
            pred = [pred]
            series = [series]

        for pred_, series_ in zip(pred, series):
            assert pred_.start_time() == series_.end_time() + series_.freq

    @pytest.mark.parametrize(
        "config",
        param_product([1, 2], [0, 1]),
    )
    def test_coverage_expected_lags(self, config):
        ocl, ocs = config
        m1 = LinearRegressionModel(
            lags=2,
            output_chunk_length=ocl,
            output_chunk_shift=ocs,
        )
        lags_valid = [i for i in range(ocl)]
        train_using_historical_forecasts = ocs > 0

        ensemble = RegressionEnsembleModel(
            forecasting_models=[m1],
            regression_train_n_points=5,
            train_using_historical_forecasts=train_using_historical_forecasts,
            regression_model=LinearRegressionModel(
                lags_future_covariates=lags_valid,
                output_chunk_length=ocl,
                output_chunk_shift=ocs,
            ),
        )
        assert ensemble.ensemble_model.tabularizer.lags_for("future").shared == tuple(
            lag + ocs for lag in lags_valid
        )

        ensemble.fit(self.sine_series)
        pred = ensemble.predict(n=1, series=self.sine_series)
        assert (
            pred.start_time()
            == self.sine_series.end_time() + (1 + ocs) * self.sine_series.freq
        )

        with pytest.raises(
            ValueError,
            match=f"All lags in `lags_future_covariates` must be `0<=lag<={ocl - 1}",
        ):
            _ = RegressionEnsembleModel(
                forecasting_models=[m1],
                regression_train_n_points=5,
                train_using_historical_forecasts=train_using_historical_forecasts,
                regression_model=LinearRegressionModel(
                    lags_future_covariates=lags_valid + [lags_valid[-1] + 1],
                    output_chunk_length=ocl,
                    output_chunk_shift=ocs,
                ),
            )

    @staticmethod
    def _make_base_models(base_type, fc_lag_type, series, future_covariates, train_fcm):
        """Build base models for combination tests.

        Returns a list of forecasting models, optionally pre-fitted when
        ``train_fcm=False``.
        """
        ocl = 4

        fc_lags_map = {
            None: None,
            "above_ocl": [0, 5],
            "at_ocl": [0, 3],
            "below_ocl": [0, 1],
        }
        fc_lags = fc_lags_map[fc_lag_type]

        def _make_global():
            kwargs = dict(lags=4, output_chunk_length=ocl)
            if fc_lags is not None:
                kwargs["lags_future_covariates"] = fc_lags
            return LinearRegressionModel(**kwargs)

        if base_type == "local":
            models = [NaiveSeasonal(K=5), NaiveFutureCovariatesModel(K=6)]
        elif base_type == "global":
            models = [_make_global(), _make_global()]
        else:
            models = [NaiveFutureCovariatesModel(K=5), _make_global()]

        if not train_fcm:
            fc = future_covariates if fc_lags is not None else None
            for m in models:
                m.fit(series, future_covariates=fc)

        return models

    @pytest.mark.parametrize(
        "regr_type",
        [
            pytest.param("larger", id="regr-larger"),
            pytest.param("equal", id="regr-equal"),
            pytest.param("lower", id="regr-lower"),
        ],
    )
    @pytest.mark.parametrize(
        "base_type,fc_lag_type,train_fcm,train_hfc",
        [
            # local-only (1)
            pytest.param("local", None, True, False, id="local-nofc-retrain-nohfc"),
            # global-only, no FC (4)
            pytest.param("global", None, True, False, id="global-nofc-retrain-nohfc"),
            pytest.param("global", None, True, True, id="global-nofc-retrain-hfc"),
            pytest.param(
                "global", None, False, False, id="global-nofc-pretrained-nohfc"
            ),
            pytest.param("global", None, False, True, id="global-nofc-pretrained-hfc"),
            # global-only, above_ocl (4)
            pytest.param(
                "global", "above_ocl", True, False, id="global-above-retrain-nohfc"
            ),
            pytest.param(
                "global", "above_ocl", True, True, id="global-above-retrain-hfc"
            ),
            pytest.param(
                "global", "above_ocl", False, False, id="global-above-pretrained-nohfc"
            ),
            pytest.param(
                "global", "above_ocl", False, True, id="global-above-pretrained-hfc"
            ),
            # global-only, at_ocl (4)
            pytest.param("global", "at_ocl", True, False, id="global-at-retrain-nohfc"),
            pytest.param("global", "at_ocl", True, True, id="global-at-retrain-hfc"),
            pytest.param(
                "global", "at_ocl", False, False, id="global-at-pretrained-nohfc"
            ),
            pytest.param(
                "global", "at_ocl", False, True, id="global-at-pretrained-hfc"
            ),
            # global-only, below_ocl (4)
            pytest.param(
                "global", "below_ocl", True, False, id="global-below-retrain-nohfc"
            ),
            pytest.param(
                "global", "below_ocl", True, True, id="global-below-retrain-hfc"
            ),
            pytest.param(
                "global", "below_ocl", False, False, id="global-below-pretrained-nohfc"
            ),
            pytest.param(
                "global", "below_ocl", False, True, id="global-below-pretrained-hfc"
            ),
            # mix (4)
            pytest.param("mix", None, True, False, id="mix-nofc-retrain-nohfc"),
            pytest.param("mix", "above_ocl", True, False, id="mix-above-retrain-nohfc"),
            pytest.param("mix", "at_ocl", True, False, id="mix-at-retrain-nohfc"),
            pytest.param("mix", "below_ocl", True, False, id="mix-below-retrain-nohfc"),
        ],
    )
    def test_fit_predict_hfc_combinations(
        self, base_type, fc_lag_type, train_fcm, train_hfc, regr_type
    ):
        """End-to-end test of fit / predict / historical_forecasts across all
        valid combinations of base model types, future covariate lag structures,
        training flags, and regression model OCL relative to base model OCL."""
        series = self.sine_series
        future_covariates = (
            tg.linear_timeseries(start=series.start_time(), length=len(series) + 20)
            if fc_lag_type is not None
            else None
        )

        models = self._make_base_models(
            base_type, fc_lag_type, series, future_covariates, train_fcm
        )

        # regression model OCL relative to base model OCL (4):
        #   larger  -> OCL=6 (> 4)
        #   equal   -> OCL=4 (= 4)
        #   lower   -> OCL=2 (< 4)
        regr_ocl_map = {"larger": 6, "equal": 4, "lower": 2}
        regr_ocl = regr_ocl_map[regr_type]
        regression_model = SKLearnModel(
            lags_future_covariates=list(range(regr_ocl)),
            output_chunk_length=regr_ocl,
        )

        ensemble = RegressionEnsembleModel(
            forecasting_models=models,
            regression_train_n_points=10,
            regression_model=regression_model,
            train_forecasting_models=train_fcm,
            train_using_historical_forecasts=train_hfc,
        )

        # fit
        ensemble.fit(series, future_covariates=future_covariates)

        # predict (n <= ocl)
        n = 1
        pred = ensemble.predict(n=n, future_covariates=future_covariates)
        assert len(pred) == n
        assert pred.start_time() == series.end_time() + series.freq

        # predict (n == ocl)
        n = regr_ocl
        pred = ensemble.predict(n=n, future_covariates=future_covariates)
        assert len(pred) == n
        assert pred.start_time() == series.end_time() + series.freq

        # predict (n > ocl)
        n = regr_ocl + 1
        pred = ensemble.predict(n=n, future_covariates=future_covariates)
        assert len(pred) == n
        assert pred.start_time() == series.end_time() + series.freq

        # historical_forecasts: first forecast must start at the minimum
        hfc = ensemble.historical_forecasts(
            series=series,
            future_covariates=future_covariates,
            retrain=True,
            overlap_end=True,
            last_points_only=False,
        )
        assert len(hfc) >= 1
        expected_start = (
            series.start_time() + ensemble.min_train_series_length * series.freq
        )
        assert hfc[0].start_time() == expected_start

    def test_hfc_short_future_covariates_detected(self):
        """Verify that historical_forecasts correctly detects future covariates
        that are too short when local base models use them, rather than failing
        later inside predict()."""
        series = self.sine_series
        ensemble = RegressionEnsembleModel(
            forecasting_models=[
                NaiveSeasonal(K=5),
                NaiveFutureCovariatesModel(K=5),
            ],
            regression_train_n_points=10,
        )
        forecast_horizon = 12

        # covariates must reach min_train_series_length + max_future_cov_lag
        # + forecast_horizon positions from the series start; one less is too short
        max_fc_lag = max(
            el
            for el in [m.extreme_lags[5] for m in ensemble.forecasting_models]
            if el is not None
        )
        min_fc_len = ensemble.min_train_series_length + max_fc_lag + forecast_horizon

        too_short_fc = tg.linear_timeseries(
            start=series.start_time(),
            length=min_fc_len - 1,
        )
        with pytest.raises(ValueError, match="Cannot build any dataset"):
            ensemble.historical_forecasts(
                series=series,
                future_covariates=too_short_fc,
                forecast_horizon=forecast_horizon,
                overlap_end=True,
                last_points_only=False,
            )

        # exactly at the minimum should allow one forecast
        just_enough_fc = tg.linear_timeseries(
            start=series.start_time(),
            length=min_fc_len,
        )
        hfc = ensemble.historical_forecasts(
            series=series,
            future_covariates=just_enough_fc,
            forecast_horizon=forecast_horizon,
            overlap_end=True,
            last_points_only=False,
        )
        assert len(hfc) == 1

    @staticmethod
    def get_probabilistic_global_model(
        lags: int | list[int],
        output_chunk_length: int = 1,
        likelihood: str = "quantile",
        quantiles: None | list[float] = [0.05, 0.5, 0.95],
        random_state: int = 42,
    ) -> LinearRegressionModel:
        return LinearRegressionModel(
            lags=lags,
            likelihood=likelihood,
            quantiles=quantiles,
            random_state=random_state,
        )

    @staticmethod
    def get_deterministic_global_model(
        lags: int | list[int], random_state: int = 13
    ) -> LinearRegressionModel:
        return LinearRegressionModel(lags=lags, random_state=random_state)

    def test_valid_series_input(self):
        ensemble = RegressionEnsembleModel(
            forecasting_models=[
                LinearRegressionModel(lags=2, lags_past_covariates=2),
            ],
            regression_train_n_points=10,
        )
        with pytest.raises(
            ValueError, match="be either single TimeSeries or sequences of TimeSeries."
        ):
            ensemble.fit(series=self.sine_series, past_covariates=[self.sine_series])

        with pytest.raises(
            ValueError, match="`future_covariates` were provided to an `EnsembleModel`"
        ):
            ensemble.fit(
                series=self.sine_series,
                past_covariates=self.sine_series,
                future_covariates=self.sine_series,
            )
