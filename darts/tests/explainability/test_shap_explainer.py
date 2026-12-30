import copy
import logging
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import shap
import sklearn
from dateutil.relativedelta import relativedelta
from numpy.testing import assert_array_equal
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import MinMaxScaler

from darts import TimeSeries, concatenate
from darts.dataprocessing.transformers import Scaler
from darts.explainability.explainability_result import ShapExplainabilityResult
from darts.explainability.shap_adapters.shap_adapter import MIN_BACKGROUND_SAMPLE
from darts.explainability.shap_explainer import ShapExplainer
from darts.explainability.utils import _check_valid_input, process_input
from darts.models import (
    CatBoostModel,
    ExponentialSmoothing,
    LightGBMModel,
    LinearRegressionModel,
    NaiveSeasonal,
    SKLearnModel,
    XGBModel,
)
from darts.tests.conftest import (
    GBM_AVAILABLE,
    LGBM_AVAILABLE,
)
from darts.tests.parametrize_helpers import param_product
from darts.utils.timeseries_generation import linear_timeseries, sine_timeseries
from darts.utils.utils import generate_index

xgb_test_params = {
    "n_estimators": 1,
    "max_depth": 1,
    "max_leaves": 1,
}
lgbm_test_params = {
    "n_estimators": 1,
    "max_depth": 1,
    "num_leaves": 2,
    "verbosity": -1,
}
cb_test_params = {
    "iterations": 1,
    "depth": 1,
    "verbose": -1,
}


def extract_year(index):
    """Return year of time index entry, normalized"""
    return (index.year - 1950) / 50


class CallableAdditiveRegressor(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        self.bias_ = float(np.mean(y))
        return self

    def predict(self, X):
        X = np.asarray(X)
        return self.bias_ + X.sum(axis=1)

    def __call__(self, X):
        return self.predict(X)


class TestShapExplainer:
    np.random.seed(42)

    scaler = MinMaxScaler(feature_range=(-1, 1))
    add_encoders = {
        "cyclic": {"past": ["month", "day"]},
        "datetime_attribute": {"future": ["hour", "dayofweek"]},
        "position": {"past": ["relative"], "future": ["relative"]},
        "custom": {"past": [extract_year]},
        "transformer": Scaler(scaler),
    }

    date_start = date(2012, 12, 12)
    date_end = date(2014, 6, 5)
    days = pd.date_range(date_start, date_end, freq="D")
    N = len(days)
    eps_1 = np.random.normal(0, 1, N).astype("float32")
    eps_2 = np.random.normal(0, 1, N).astype("float32")

    x_1 = np.zeros(N).astype("float32")
    x_2 = np.zeros(N).astype("float32")
    x_3 = np.zeros(N).astype("float32")

    days_past_cov = pd.date_range(
        date_start, date_start + timedelta(days=N - 2), freq="D"
    )

    past_cov_1 = np.random.normal(0, 1, N - 1).astype("float32")
    past_cov_2 = np.random.normal(0, 1, N - 1).astype("float32")
    past_cov_3 = np.random.normal(0, 1, N - 1).astype("float32")

    fut_cov_1 = np.random.normal(0, 1, N).astype("float32")
    fut_cov_2 = np.random.normal(0, 1, N).astype("float32")

    x_1[0] = eps_1[0]
    x_1[1] = eps_1[1]
    x_2[2] = eps_1[2]

    x_2[0] = eps_2[0]
    x_2[1] = eps_2[1]

    K_1 = 0.5
    K_2 = -0.25
    K_3 = 0.5
    K_4 = 0.9
    K_5 = -0.75
    K_6 = 0.75
    K_7 = 0.9

    # Multivariates Ex.2 independants
    for i in range(2, len(x_1)):
        x_1[i] = (
            K_1 * x_1[i - 1] + K_2 * past_cov_1[i - 2] + K_3 * fut_cov_1[i] + eps_1[i]
        )

    for i in range(1, len(x_2)):
        x_2[i] = (
            +K_4 * x_2[i - 1] + K_5 * past_cov_2[i - 1] + K_6 * fut_cov_2[i] + eps_2[i]
        )

    for i in range(2, len(x_3)):
        x_3[i] = K_7 * x_1[i - 1] + x_2[i - 2]

    target_ts = TimeSeries.from_times_and_values(
        days, np.concatenate([x_1.reshape(-1, 1), x_2.reshape(-1, 1)], axis=1)
    ).with_columns_renamed(["0", "1"], ["price", "power"])

    target_ts_with_static_covs = TimeSeries.from_times_and_values(
        days,
        x_1.reshape(-1, 1),
        static_covariates=pd.DataFrame({"type": [0], "state": [1]}),
    ).with_columns_renamed(["0"], ["price"])
    target_ts_with_multi_component_static_covs = TimeSeries.from_times_and_values(
        days,
        np.concatenate([x_1.reshape(-1, 1), x_2.reshape(-1, 1)], axis=1),
        static_covariates=pd.DataFrame({"type": [0, 1], "state": [2, 3]}),
    ).with_columns_renamed(["0", "1"], ["price", "power"])
    target_ts_multiple_series_with_different_static_covs = [
        TimeSeries.from_times_and_values(
            days, x_1.reshape(-1, 1), static_covariates=pd.DataFrame({"type": [0]})
        ).with_columns_renamed(["0"], ["price"]),
        TimeSeries.from_times_and_values(
            days, x_2.reshape(-1, 1), static_covariates=pd.DataFrame({"state": [1]})
        ).with_columns_renamed(["0"], ["price"]),
    ]

    past_cov_ts = TimeSeries.from_times_and_values(
        days_past_cov,
        np.concatenate(
            [
                past_cov_1.reshape(-1, 1),
                past_cov_2.reshape(-1, 1),
                past_cov_3.reshape(-1, 1),
            ],
            axis=1,
        ),
    )

    fut_cov_ts = TimeSeries.from_times_and_values(
        days,
        np.concatenate([fut_cov_1.reshape(-1, 1), fut_cov_2.reshape(-1, 1)], axis=1),
    )

    model_cls = LightGBMModel if LGBM_AVAILABLE else LinearRegressionModel
    model_kwargs = lgbm_test_params if LGBM_AVAILABLE else {}

    @pytest.mark.skipif(not GBM_AVAILABLE, reason="requires gradient boosting models")
    @pytest.mark.parametrize(
        "model",
        [
            {
                "model_cls": LightGBMModel,
                "config": {
                    "lags": 4,
                    "lags_past_covariates": [-1, -2, -3],
                    "lags_future_covariates": [0],
                    "output_chunk_length": 4,
                    "add_encoders": add_encoders,
                    **model_kwargs,
                },
            },
            {
                "model_cls": CatBoostModel,
                "config": {
                    "lags": 4,
                    "lags_past_covariates": [-1, -2, -6],
                    "lags_future_covariates": [0],
                    "output_chunk_length": 4,
                    **cb_test_params,
                },
            },
            {
                "model_cls": XGBModel,
                "config": {
                    "lags": 4,
                    "lags_past_covariates": [-1, -2, -3],
                    "lags_future_covariates": [0],
                    "output_chunk_length": 4,
                    "add_encoders": add_encoders,
                },
            },
        ],
    )
    def test_gbm_creation(self, model):
        model_cls = model["model_cls"]
        config = model["config"]
        # Model should be fitted first
        m = model_cls(**config)

        with pytest.raises(ValueError):
            ShapExplainer(m, self.target_ts, self.past_cov_ts, self.fut_cov_ts)

        m.fit(
            series=self.target_ts,
            past_covariates=self.past_cov_ts,
            future_covariates=self.fut_cov_ts,
        )

        # Should have the same number of target, past and futures in the respective lists
        with pytest.raises(ValueError):
            ShapExplainer(
                m,
                [self.target_ts, self.target_ts],
                self.past_cov_ts,
                self.fut_cov_ts,
            )

        # Missing a future covariate if you choose to use a new background
        with pytest.raises(ValueError):
            ShapExplainer(
                m, self.target_ts, background_past_covariates=self.past_cov_ts
            )

        # Missing a past covariate if you choose to use a new background
        with pytest.raises(ValueError):
            ShapExplainer(
                m, self.target_ts, background_future_covariates=self.fut_cov_ts
            )

        # Good type of explainers
        shap_explain = ShapExplainer(m)
        if m._supports_native_multioutput:
            # since xgboost > 2.1.0, model supports native multi-output regression
            # CatBoostModel supports multi-output for certain loss functions
            assert isinstance(shap_explain.explainer.explainer, shap.explainers.Tree)
        else:
            assert isinstance(
                shap_explain.explainer.explainer[0][0], shap.explainers.Tree
            )

        # Bad choice of shap explainer
        with pytest.raises(ValueError):
            ShapExplainer(m, shap_method="bad_choice")

    def test_creation(self):
        # Model should be a SKLearnModel
        m = ExponentialSmoothing()
        m.fit(self.target_ts["price"])
        with pytest.raises(
            ValueError,
            match="Only models of type `SKLearnModel` or `TorchForecastingModel` are supported.",
        ):
            ShapExplainer(m)

        # Linear model - also not a MultiOutputRegressor
        m = LinearRegressionModel(
            lags=1,
            lags_past_covariates=[-1, -2, -3],
            lags_future_covariates=[0],
            output_chunk_length=2,
        )
        m.fit(
            series=self.target_ts,
            past_covariates=self.past_cov_ts,
            future_covariates=self.fut_cov_ts,
        )
        shap_explain = ShapExplainer(m)
        assert isinstance(shap_explain.explainer.explainer, shap.explainers.Linear)

        # ExtraTreesRegressor - also not a MultiOutputRegressor
        m = SKLearnModel(
            lags=4,
            lags_past_covariates=[-1, -2, -3],
            lags_future_covariates=[0],
            output_chunk_length=2,
            model=sklearn.tree.ExtraTreeRegressor(),
        )
        m.fit(
            series=self.target_ts,
            past_covariates=self.past_cov_ts,
            future_covariates=self.fut_cov_ts,
        )
        shap_explain = ShapExplainer(m)
        assert isinstance(shap_explain.explainer.explainer, shap.explainers.Tree)

        # No past or future covariates
        m = LinearRegressionModel(
            lags=1,
            output_chunk_length=2,
        )
        m.fit(
            series=self.target_ts,
        )

        shap_explain = ShapExplainer(m)
        assert isinstance(shap_explain.explainer.explainer, shap.explainers.Linear)

    def test_explain(self):
        m = self.model_cls(
            lags=4,
            lags_past_covariates=[-1, -2, -3],
            lags_future_covariates=[0],
            output_chunk_length=4,
            add_encoders=self.add_encoders,
            **self.model_kwargs,
        )
        m.fit(
            series=self.target_ts,
            past_covariates=self.past_cov_ts,
            future_covariates=self.fut_cov_ts,
        )

        shap_explain = ShapExplainer(m)
        with pytest.raises(ValueError):
            _ = shap_explain.explain(horizons=[1, 5])  # horizon > output_chunk_length
        with pytest.raises(ValueError):
            _ = shap_explain.explain(
                horizons=[1, 2], target_components=["test"]
            )  # wrong name

        results = shap_explain.explain()
        with pytest.raises(ValueError):
            results.get_explanation(horizon=5, component="price")
        with pytest.raises(ValueError):
            results.get_feature_values(horizon=5, component="price")
        with pytest.raises(ValueError):
            results.get_shap_explanation_object(horizon=5, component="price")
        with pytest.raises(ValueError):
            results.get_explanation(horizon=1, component="test")
        with pytest.raises(ValueError):
            results.get_feature_values(horizon=1, component="test")
        with pytest.raises(ValueError):
            results.get_shap_explanation_object(horizon=1, component="test")

        results = shap_explain.explain(horizons=[1, 3], target_components=["power"])
        with pytest.raises(ValueError):
            results.get_explanation(horizon=2, component="power")
        with pytest.raises(ValueError):
            results.get_feature_values(horizon=2, component="power")
        with pytest.raises(ValueError):
            results.get_shap_explanation_object(horizon=2, component="power")
        with pytest.raises(ValueError):
            results.get_explanation(horizon=1, component="test")
        with pytest.raises(ValueError):
            results.get_feature_values(horizon=1, component="test")
        with pytest.raises(ValueError):
            results.get_shap_explanation_object(horizon=1, component="test")

        explanation = results.get_explanation(horizon=1, component="power")
        assert len(explanation) == 537
        feature_vals = results.get_feature_values(horizon=1, component="power")
        assert len(feature_vals) == 537

        # list of foregrounds: encoders have to be corrected first.
        results = shap_explain.explain(
            foreground_series=[self.target_ts, self.target_ts[:100]],
            foreground_past_covariates=[self.past_cov_ts, self.past_cov_ts[:40]],
            foreground_future_covariates=[self.fut_cov_ts, self.fut_cov_ts[:40]],
        )
        ts_res = results.get_explanation(horizon=2, component="power")
        assert len(ts_res) == 2
        feature_vals = results.get_feature_values(horizon=2, component="power")
        assert len(feature_vals) == 2

        # explain with a new foreground, minimum required. We should obtain one
        # timeseries with only one time element
        results = shap_explain.explain(
            foreground_series=self.target_ts[-5:],
            foreground_past_covariates=self.past_cov_ts[-4:],
            foreground_future_covariates=self.fut_cov_ts[-1],
        )

        ts_res = results.get_explanation(horizon=2, component="power")
        assert len(ts_res) == 1
        assert ts_res.time_index[-1] == pd.Timestamp(2014, 6, 5)
        feature_vals = results.get_feature_values(horizon=2, component="power")
        assert len(feature_vals) == 1
        assert feature_vals.time_index[-1] == pd.Timestamp(2014, 6, 5)

        with pytest.raises(ValueError):
            results.get_explanation(horizon=5, component="price")
        with pytest.raises(ValueError):
            results.get_feature_values(horizon=5, component="price")
        with pytest.raises(ValueError):
            results.get_explanation(horizon=1, component="test")
        with pytest.raises(ValueError):
            results.get_feature_values(horizon=1, component="test")

        # right instance
        assert isinstance(results, ShapExplainabilityResult)

        components_list = [
            "price_target_lag-4",
            "power_target_lag-4",
            "price_target_lag-3",
            "power_target_lag-3",
            "price_target_lag-2",
            "power_target_lag-2",
            "price_target_lag-1",
            "power_target_lag-1",
            "0_pastcov_lag-3",
            "1_pastcov_lag-3",
            "2_pastcov_lag-3",
            "darts_enc_pc_cyc_month_sin_pastcov_lag-3",
            "darts_enc_pc_cyc_month_cos_pastcov_lag-3",
            "darts_enc_pc_cyc_day_sin_pastcov_lag-3",
            "darts_enc_pc_cyc_day_cos_pastcov_lag-3",
            "darts_enc_pc_pos_relative_pastcov_lag-3",
            "darts_enc_pc_cus_custom_pastcov_lag-3",
            "0_pastcov_lag-2",
            "1_pastcov_lag-2",
            "2_pastcov_lag-2",
            "darts_enc_pc_cyc_month_sin_pastcov_lag-2",
            "darts_enc_pc_cyc_month_cos_pastcov_lag-2",
            "darts_enc_pc_cyc_day_sin_pastcov_lag-2",
            "darts_enc_pc_cyc_day_cos_pastcov_lag-2",
            "darts_enc_pc_pos_relative_pastcov_lag-2",
            "darts_enc_pc_cus_custom_pastcov_lag-2",
            "0_pastcov_lag-1",
            "1_pastcov_lag-1",
            "2_pastcov_lag-1",
            "darts_enc_pc_cyc_month_sin_pastcov_lag-1",
            "darts_enc_pc_cyc_month_cos_pastcov_lag-1",
            "darts_enc_pc_cyc_day_sin_pastcov_lag-1",
            "darts_enc_pc_cyc_day_cos_pastcov_lag-1",
            "darts_enc_pc_pos_relative_pastcov_lag-1",
            "darts_enc_pc_cus_custom_pastcov_lag-1",
            "0_futcov_lag0",
            "1_futcov_lag0",
            "darts_enc_fc_dta_hour_futcov_lag0",
            "darts_enc_fc_dta_dayofweek_futcov_lag0",
            "darts_enc_fc_pos_relative_futcov_lag0",
        ]

        results = shap_explain.explain()

        # all the features explained are here, in the right order
        for i in range(1, 5):
            assert (
                results.get_explanation(i, "price").components.to_list()
                == components_list
            )

        # No past or future covariates
        m = LinearRegressionModel(
            lags=1,
            output_chunk_length=2,
        )
        m.fit(
            series=self.target_ts,
        )
        shap_explain = ShapExplainer(m)

        assert isinstance(shap_explain.explain(), ShapExplainabilityResult)

    def test_explain_with_lags_future_covariates_series_of_same_length_as_target(self):
        model = self.model_cls(
            lags=4,
            lags_past_covariates=[-1, -2, -3],
            lags_future_covariates=[2],
            output_chunk_length=1,
            **self.model_kwargs,
        )

        model.fit(
            series=self.target_ts,
            past_covariates=self.past_cov_ts,
            future_covariates=self.fut_cov_ts,
        )

        shap_explain = ShapExplainer(model)
        explanation_results = shap_explain.explain()
        for component in ["power", "price"]:
            explanation = explanation_results.get_explanation(
                horizon=1, component=component
            )

            # The fut_cov_ts have the same length as the target_ts. Hence, if we pass lags_future_covariates this means
            # that the last prediction can be made max(lags_future_covariates) time periods before the end of the
            # series (in this case 2 time periods).
            assert explanation.end_time() == self.target_ts.end_time() - relativedelta(
                days=2
            )

    def test_explain_with_lags_future_covariates_series_extending_into_future(self):
        # Constructing future covariates TimeSeries that extends further into the future than the target series
        date_start = date(2012, 12, 12)
        date_end = date(2014, 6, 7)
        days = pd.date_range(date_start, date_end, freq="D")
        fut_cov = np.random.normal(0, 1, len(days)).astype("float32")
        fut_cov_ts = TimeSeries.from_times_and_values(days, fut_cov.reshape(-1, 1))

        model = self.model_cls(
            lags=4,
            lags_past_covariates=[-1, -2, -3],
            lags_future_covariates=[2],
            output_chunk_length=1,
            **self.model_kwargs,
        )

        model.fit(
            series=self.target_ts,
            past_covariates=self.past_cov_ts,
            future_covariates=fut_cov_ts,
        )

        shap_explain = ShapExplainer(model)
        explanation_results = shap_explain.explain()
        for component in ["power", "price"]:
            explanation = explanation_results.get_explanation(
                horizon=1, component=component
            )

            # The fut_cov_ts extends further into the future than the target_ts. Hence, at prediction time we know the
            # values of lagged future covariates and we thus no longer expect the end_time() of the explanation
            # TimeSeries to differ from the end_time() of the target TimeSeries
            assert explanation.end_time() == self.target_ts.end_time()

    def test_explain_with_lags_covariates_series_older_timestamps_than_target(self):
        # Constructing covariates TimeSeries with older timestamps than target
        date_start = date(2012, 12, 10)
        date_end = date(2014, 6, 5)
        days = pd.date_range(date_start, date_end, freq="D")
        fut_cov = np.random.normal(0, 1, len(days)).astype("float32")
        fut_cov_ts = TimeSeries.from_times_and_values(days, fut_cov.reshape(-1, 1))
        past_cov = np.random.normal(0, 1, len(days)).astype("float32")
        past_cov_ts = TimeSeries.from_times_and_values(days, past_cov.reshape(-1, 1))

        model = self.model_cls(
            lags=None,
            lags_past_covariates=[-1, -2],
            lags_future_covariates=[-1, -2],
            output_chunk_length=1,
            **self.model_kwargs,
        )

        model.fit(
            series=self.target_ts,
            past_covariates=past_cov_ts,
            future_covariates=fut_cov_ts,
        )

        shap_explain = ShapExplainer(model)
        explanation_results = shap_explain.explain()
        for component in ["power", "price"]:
            explanation = explanation_results.get_explanation(
                horizon=1, component=component
            )

            # The covariates series (past and future) start two time periods earlier than the target series. This in
            # combination with the LightGBM configuration (lags=None and 'largest' covariates lags equal to -2) means
            # that at the start of the target series we have sufficient information to explain the prediction.
            assert explanation.start_time() == self.target_ts.start_time()

    def test_stationarity_warning(self, caplog):
        m = self.model_cls(
            lags=4,
            **self.model_kwargs,
        )
        m.fit(series=self.target_ts)

        expected_msg = (
            "At least component 'foo' of target series at index 0 is not stationary."
        )
        # stationary series does not warn
        with caplog.at_level(logging.WARNING):
            ShapExplainer(
                m,
                background_series=concatenate(
                    [sine_timeseries(length=20, column_name="foo")]
                    * self.target_ts.n_components,
                    axis=1,
                ),
            )
        assert expected_msg not in caplog.text
        caplog.clear()

        # non-stationary series (with trend) warns
        with caplog.at_level(logging.WARNING):
            ShapExplainer(
                m,
                background_series=concatenate(
                    [linear_timeseries(length=20, column_name="foo")]
                    * self.target_ts.n_components,
                    axis=1,
                ),
            )
        assert expected_msg in caplog.text
        caplog.clear()

    def test_plot(self, mpl_safe_plotting):
        m_0 = self.model_cls(
            lags=4,
            lags_past_covariates=[-1, -2, -3],
            lags_future_covariates=[0],
            output_chunk_length=4,
            add_encoders=self.add_encoders,
            **self.model_kwargs,
        )
        m_0.fit(
            series=self.target_ts,
            past_covariates=self.past_cov_ts,
            future_covariates=self.fut_cov_ts,
        )

        shap_explain = ShapExplainer(m_0)

        # We need at least 5 points for force_plot
        with pytest.raises(ValueError):
            shap_explain.force_plot(
                self.target_ts[100:104],
                self.past_cov_ts[100:104],
                self.fut_cov_ts[100:104],
                2,
                "power",
            )

        fplot = shap_explain.force_plot(
            self.target_ts[100:105],
            self.past_cov_ts[100:105],
            self.fut_cov_ts[100:105],
            2,
            "power",
        )
        assert isinstance(fplot, shap.plots._force.BaseVisualizer)

        # no component name -> multivariate error
        with pytest.raises(ValueError):
            shap_explain.force_plot(
                self.target_ts[100:108],
                self.past_cov_ts[100:108],
                self.fut_cov_ts[100:108],
                1,
            )

        # fake component
        with pytest.raises(ValueError):
            shap_explain.force_plot(
                self.target_ts[100:108],
                self.past_cov_ts[100:108],
                self.fut_cov_ts[100:108],
                2,
                "fake",
            )

        # horizon 0
        with pytest.raises(ValueError):
            shap_explain.force_plot(
                self.target_ts[100:108],
                self.past_cov_ts[100:108],
                self.fut_cov_ts[100:108],
                0,
                "power",
            )

        # Check the dimensions of returned values
        dict_shap_values = shap_explain.summary_plot(plot_kwargs={"show": False})
        # One nested dict per horizon
        assert len(dict_shap_values) == m_0.output_chunk_length
        # Size of nested dict match number of component
        for i in range(1, m_0.output_chunk_length + 1):
            assert len(dict_shap_values[i]) == self.target_ts.width

        # Wrong component name
        with pytest.raises(ValueError):
            shap_explain.summary_plot(horizons=[1], target_components=["test"])

        # Wrong horizon
        with pytest.raises(ValueError):
            shap_explain.summary_plot(horizons=[0], target_components=["test"])
        with pytest.raises(ValueError):
            shap_explain.summary_plot(horizons=[10], target_components=["test"])

        # No past or future covariates
        m = LinearRegressionModel(
            lags=1,
            output_chunk_length=2,
        )
        m.fit(
            series=self.target_ts,
        )

        shap_explain = ShapExplainer(m)
        fplot = shap_explain.force_plot(
            foreground_series=self.target_ts[100:105],
            horizon=1,
            target_component="power",
        )
        assert isinstance(fplot, shap.plots._force.BaseVisualizer)

    def test_feature_values_align_with_input(self):
        model = self.model_cls(
            lags=4,
            output_chunk_length=1,
            **self.model_kwargs,
        )
        model.fit(
            series=self.target_ts,
        )
        shap_explain = ShapExplainer(model)
        explanation_results = shap_explain.explain()
        df = pd.merge(
            self.target_ts.to_dataframe(),
            explanation_results.get_feature_values(
                horizon=1, component="price"
            ).to_dataframe(),
            how="left",
            left_index=True,
            right_index=True,
        )
        df[["price_shift_4", "power_shift_4"]] = df[["price", "power"]].shift(4)

        assert_array_equal(
            df[["price_shift_4", "power_shift_4"]].values,
            df[["price_target_lag-4", "power_target_lag-4"]].values,
        )

    def test_feature_values_align_with_raw_output_shap(self):
        model = self.model_cls(
            lags=4,
            output_chunk_length=1,
            **self.model_kwargs,
        )
        model.fit(
            series=self.target_ts,
        )
        shap_explain = ShapExplainer(model)
        explanation_results = shap_explain.explain()

        feature_values = explanation_results.get_feature_values(
            horizon=1, component="price"
        )
        comparison = explanation_results.get_shap_explanation_object(
            horizon=1, component="price"
        ).data

        assert_array_equal(feature_values.values(), comparison)
        assert (
            feature_values.values().shape
            == explanation_results.get_explanation(horizon=1, component="price")
            .values()
            .shape
        ), "The shape of the feature values should be the same as the shap values"

    def test_shap_explanation_object_validity(self):
        model = self.model_cls(
            lags=4,
            lags_past_covariates=2,
            lags_future_covariates=[1],
            output_chunk_length=1,
            **self.model_kwargs,
        )
        model.fit(
            series=self.target_ts,
            past_covariates=self.past_cov_ts,
            future_covariates=self.fut_cov_ts,
        )
        shap_explain = ShapExplainer(model)
        explanation_results = shap_explain.explain()

        assert isinstance(
            explanation_results.get_shap_explanation_object(
                horizon=1, component="power"
            ),
            shap.Explanation,
        )

    @pytest.mark.parametrize(
        "config",
        [(LinearRegressionModel, {})]
        + (
            [
                (XGBModel, {**xgb_test_params}),
                (
                    LightGBMModel,
                    {"likelihood": "quantile", "quantiles": [0.5], **lgbm_test_params},
                ),
            ]
            if GBM_AVAILABLE
            else []
        ),
    )
    def test_shap_selected_components(self, config):
        """Test selected components with and without Darts' MultiOutputRegressor"""
        model_cls, model_kwargs = config
        model = model_cls(
            lags=4,
            lags_past_covariates=2,
            lags_future_covariates=[1],
            output_chunk_length=1,
            **model_kwargs,
        )
        model.fit(
            series=self.target_ts,
            past_covariates=self.past_cov_ts,
            future_covariates=self.fut_cov_ts,
        )
        shap_explain = ShapExplainer(model)
        explanation_results = shap_explain.explain()

        lkl = model.likelihood
        if lkl is not None:
            target_components_lkl = lkl.component_names(
                components=self.target_ts.components
            )
        else:
            target_components_lkl = self.target_ts.components

        # check that explain() with selected components gives identical results
        for comp in target_components_lkl:
            explanation_comp = shap_explain.explain(target_components=[comp])
            assert explanation_comp.available_components == [comp]
            assert explanation_comp.available_horizons == [1]
            # explained forecasts
            fc_res_tmp = copy.deepcopy(explanation_results.explained_forecasts)
            fc_res_tmp[1] = {str(comp): fc_res_tmp[1][comp]}
            assert explanation_comp.explained_forecasts == fc_res_tmp

            # feature values
            fv_res_tmp = copy.deepcopy(explanation_results.feature_values)
            fv_res_tmp[1] = {str(comp): fv_res_tmp[1][comp]}
            assert explanation_comp.explained_forecasts == fc_res_tmp

            # shap objects
            assert (
                len(explanation_comp.shap_explanation_object[1]) == 1
                and comp in explanation_comp.shap_explanation_object[1]
            )

        # with likelihood, users must give the likelihood parameter name
        if lkl is not None:
            with pytest.raises(
                ValueError,
                match=r"Provide some valid components from: \['price_q0.500', 'power_q0.500'\]",
            ):
                _ = shap_explain.explain(
                    target_components=[self.target_ts.components[0]]
                )

    def test_shapley_with_static_cov(self):
        ts = self.target_ts_with_static_covs
        model = self.model_cls(lags=4, output_chunk_length=1, **self.model_kwargs)
        model.fit(
            series=ts,
        )
        shap_explain = ShapExplainer(model)

        # different static covariates dimensions should raise an error
        with pytest.raises(ValueError):
            shap_explain.explain(
                ts.with_static_covariates(ts.static_covariates["state"])
            )

        # without static covariates should raise an error
        with pytest.raises(ValueError):
            shap_explain.explain(ts.with_static_covariates(None))

        explanation_results = shap_explain.explain(ts)
        assert len(explanation_results.explained_forecasts[1]["price"].columns) == (
            -(min(model.tabularizer.extreme_lags("target")))
            + model.static_covariates.shape[1]
        )

        model.fit(
            series=self.target_ts_with_multi_component_static_covs,
        )
        shap_explain = ShapExplainer(model)
        explanation_results = shap_explain.explain()
        assert len(explanation_results.feature_values[1]) == 2
        for comp in self.target_ts_with_multi_component_static_covs.components:
            comps_out = explanation_results.explained_forecasts[1][comp].columns
            assert len(comps_out) == (
                -(min(model.tabularizer.extreme_lags("target")))
                * model.input_dim["target"]
                + model.input_dim["target"] * model.static_covariates.shape[1]
            )
            assert comps_out[-4:].tolist() == [
                "type_statcov_target_price",
                "type_statcov_target_power",
                "state_statcov_target_price",
                "state_statcov_target_power",
            ]

    def test_shapley_multiple_series_with_different_static_covs(self):
        model = self.model_cls(lags=4, output_chunk_length=1, **self.model_kwargs)
        model.fit(
            series=self.target_ts_multiple_series_with_different_static_covs,
        )
        shap_explain = ShapExplainer(
            model,
            background_series=self.target_ts_multiple_series_with_different_static_covs,
        )
        explanation_results = shap_explain.explain()

        assert len(explanation_results.feature_values) == 2

        # model trained on multiple series will take column names of first series -> even though
        # static covs have different names, the output will show the same names
        for explained_forecast in explanation_results.explained_forecasts:
            comps_out = explained_forecast[1]["price"].columns.tolist()
            assert comps_out[-1] == "type_statcov_target_price"

    def test_shap_regressor_component_specific_lags(self, mpl_safe_plotting):
        model = LinearRegressionModel(
            lags={"price": [-3, -2], "power": [-1]},
            output_chunk_length=1,
        )
        # multivariate ts as short as possible
        min_ts_length = MIN_BACKGROUND_SAMPLE * np.abs(
            min(model.tabularizer.extreme_lags("target"))
        )
        ts = linear_timeseries(
            start_value=1,
            end_value=min_ts_length,
            length=min_ts_length,
            column_name="price",
        ).stack(
            linear_timeseries(
                start_value=102,
                end_value=100 + 2 * min_ts_length,
                length=min_ts_length,
                column_name="power",
            )
        )
        model.fit(ts)
        shap_explain = ShapExplainer(model)

        # one column per lag, grouped by components
        expected_columns = [
            "price_target_lag-3",
            "price_target_lag-2",
            "power_target_lag-1",
        ]
        expected_df = pd.DataFrame(
            data=np.stack(
                [np.arange(1, 29), np.arange(3, 31), np.arange(106, 161, 2)], axis=1
            ),
            columns=expected_columns,
            index=generate_index(
                end=ts.end_time() + ts.freq,
                length=28,
                freq=ts.freq,
            ),
        )

        # check that the appropriate lags are extracted
        assert all(shap_explain.explainer.background.horizon(0) == expected_df)
        assert model.lagged_feature_names == list(expected_df.columns)

        # check that explain() can be called
        explanation_results = shap_explain.explain()
        for comp in ts.components:
            comps_out = explanation_results.explained_forecasts[1][comp].columns
            assert all(comps_out == expected_columns)

    def test_explain_does_not_modify_the_fitted_model(self):
        # explaining a series whose components are in another order must not re-resolve the
        # component-specific lags of the fitted model
        model = LinearRegressionModel(
            lags={"price": [-3, -2], "power": [-1]},
            output_chunk_length=1,
        )
        values = np.random.default_rng(0).normal(size=(60, 2))
        ts = TimeSeries.from_values(values, columns=["price", "power"])
        model.fit(ts)
        expected_lags = list(model.tabularizer.fitted_component_lags("target").items())
        expected_pred = model.predict(3, series=ts)

        ShapExplainer(model).explain(foreground_series=ts[["power", "price"]])

        assert (
            list(model.tabularizer.fitted_component_lags("target").items())
            == expected_lags
        )
        assert_array_equal(model.predict(3, series=ts).values(), expected_pred.values())

    def test_explain_single(self):
        model = LinearRegressionModel(
            lags=4,
            output_chunk_length=3,
        )
        model.fit(series=self.target_ts)

        explainer = ShapExplainer(model)
        foreground_series = self.target_ts[-10:]
        results = explainer.explain_single(
            foreground_series=foreground_series,
            target_components=["price", "power"],
        )

        components = {
            f"{name}_target_lag-{lag + 1}"
            for name in foreground_series.columns
            for lag in range(abs(min(model.tabularizer.extreme_lags("target"))))
        }

        with pytest.raises(ValueError, match="component parameter is required"):
            results.get_explanation(component=None)
        with pytest.raises(ValueError, match='Component "test" is not available'):
            results.get_explanation(component="test")

        explanation = results.get_explanation(component="price")
        assert isinstance(explanation, TimeSeries)
        assert explanation.n_timesteps == model.output_chunk_length
        assert set(explanation.components) == components
        assert np.isfinite(explanation.values()).all()

        prediction = model.predict(
            n=model.output_chunk_length, series=foreground_series
        )
        assert isinstance(prediction, TimeSeries)
        assert prediction.n_timesteps == explanation.n_timesteps

        with pytest.raises(ValueError, match="component parameter is required"):
            results.get_feature_values(component=None)
        with pytest.raises(ValueError, match='Component "test" is not available'):
            results.get_feature_values(component="test")

        results = explainer.explain_single(
            foreground_series=foreground_series,
            target_components=["power"],
        )

        feature_values = results.get_feature_values(component="power")
        assert isinstance(feature_values, TimeSeries)
        assert feature_values.n_timesteps == 1
        assert set(feature_values.components) == components
        assert np.isfinite(feature_values.values()).all()

        with pytest.raises(ValueError, match='Component "test" is not available'):
            results.get_shap_explanation_object(component="test")

        shap_explanation_object = results.get_shap_explanation_object(component="power")
        explanation = results.get_explanation(component="power")
        assert isinstance(shap_explanation_object, shap.Explanation)
        assert_array_equal(shap_explanation_object.values, explanation.values())
        assert_array_equal(shap_explanation_object.data[:1], feature_values.values())

        shap_values_sum = explanation.values().sum(axis=1)
        base_values = prediction["power"].values().ravel() - shap_values_sum
        np.testing.assert_allclose(
            shap_explanation_object.base_values,
            base_values,
            rtol=1e-5,
            atol=1e-8,
        )

    def test_explain_single_univariate_target(self):
        model = LinearRegressionModel(
            lags=4,
            output_chunk_length=3,
        )
        series = self.target_ts["price"]
        foreground_series = series[-10:]

        model.fit(series=series)
        explainer = ShapExplainer(model)
        results = explainer.explain_single(foreground_series=foreground_series)

        explanation = results.get_explanation()
        feature_values = results.get_feature_values()
        shap_explanation_object = results.get_shap_explanation_object()

        expected_components = {
            f"price_target_lag-{lag + 1}"
            for lag in range(abs(min(model.tabularizer.extreme_lags("target"))))
        }

        assert isinstance(explanation, TimeSeries)
        assert explanation.n_timesteps == model.output_chunk_length
        assert set(explanation.components) == expected_components
        assert np.isfinite(explanation.values()).all()

        assert isinstance(feature_values, TimeSeries)
        assert feature_values.n_timesteps == 1
        assert set(feature_values.components) == expected_components
        assert np.isfinite(feature_values.values()).all()

        assert isinstance(shap_explanation_object, shap.Explanation)
        assert_array_equal(shap_explanation_object.values, explanation.values())
        assert_array_equal(
            shap_explanation_object.data,
            np.repeat(feature_values.values(), model.output_chunk_length, axis=0),
        )

        prediction = model.predict(
            n=model.output_chunk_length, series=foreground_series
        )
        shap_values_sum = explanation.values().sum(axis=1)
        base_values = prediction.values().ravel() - shap_values_sum
        np.testing.assert_allclose(
            shap_explanation_object.base_values,
            base_values,
            rtol=1e-5,
            atol=1e-8,
        )

    def test_explain_single_univariate_single_output(self):
        model = LinearRegressionModel(
            lags=4,
            output_chunk_length=1,
        )
        series = self.target_ts["price"]
        foreground_series = series[-10:]

        model.fit(series=series)
        explainer = ShapExplainer(model)
        results = explainer.explain_single(foreground_series=foreground_series)

        explanation = results.get_explanation()
        feature_values = results.get_feature_values()
        shap_explanation_object = results.get_shap_explanation_object()

        assert explanation.n_timesteps == 1
        assert feature_values.n_timesteps == 1
        assert isinstance(shap_explanation_object, shap.Explanation)
        assert_array_equal(shap_explanation_object.values, explanation.values())
        assert_array_equal(shap_explanation_object.data, feature_values.values())

    def test_explain_single_multioutput_regressor(self):
        series = linear_timeseries(length=40, column_name="price").stack(
            linear_timeseries(length=40, start_value=50, column_name="power")
        )
        model = SKLearnModel(
            lags=2,
            output_chunk_length=2,
            model=sklearn.svm.LinearSVR(),
        )
        model.fit(series=series)

        explainer = ShapExplainer(
            model,
            background_series=series[-20:],
            shap_method="permutation",
        )
        results = explainer.explain_single(
            foreground_series=series[-10:],
            target_components=["price"],
        )

        explanation = results.get_explanation()
        feature_values = results.get_feature_values()
        shap_explanation_object = results.get_shap_explanation_object()

        assert results.available_components == ["price"]
        assert explanation.n_timesteps == model.output_chunk_length
        assert feature_values.n_timesteps == 1
        assert isinstance(shap_explanation_object, shap.Explanation)
        assert_array_equal(shap_explanation_object.values, explanation.values())
        assert_array_equal(shap_explanation_object.data[:1], feature_values.values())
        assert shap_explanation_object.base_values.shape == (model.output_chunk_length,)

    @pytest.mark.parametrize(
        ("model", "shap_method", "kwargs", "expected_explainer"),
        [
            (
                LinearRegressionModel(lags=2, output_chunk_length=1),
                "linear",
                {},
                shap.explainers.Linear,
            ),
            (
                LinearRegressionModel(lags=2, output_chunk_length=1),
                "permutation",
                {},
                shap.explainers.Permutation,
            ),
            (
                LinearRegressionModel(lags=2, output_chunk_length=1),
                "partition",
                {},
                shap.explainers.Partition,
            ),
            (
                SKLearnModel(
                    lags=2,
                    output_chunk_length=1,
                    model=sklearn.tree.DecisionTreeRegressor(),
                ),
                "tree",
                {"feature_perturbation": "interventional"},
                shap.explainers.Tree,
            ),
            (
                SKLearnModel(
                    lags=2,
                    output_chunk_length=1,
                    model=CallableAdditiveRegressor(),
                ),
                "additive",
                {},
                shap.explainers.Additive,
            ),
        ],
    )
    def test_explicit_shap_methods(
        self, model, shap_method, kwargs, expected_explainer
    ):
        series = linear_timeseries(length=40, column_name="price")
        model.fit(series=series)

        explainer = ShapExplainer(
            model,
            background_series=series[-20:],
            shap_method=shap_method,
            **kwargs,
        )

        assert isinstance(explainer.explainer.explainer, expected_explainer)

    def test_gradient_shap_method_raises_builder_error(self):
        series = linear_timeseries(length=40, column_name="price")
        model = SKLearnModel(
            lags=2,
            output_chunk_length=1,
            model=sklearn.dummy.DummyRegressor(),
        )
        model.fit(series=series)

        with pytest.raises(ValueError, match="Invalid `shap_method='gradient'`"):
            ShapExplainer(
                model,
                background_series=series[-20:],
                shap_method="gradient",
            )

    def test_force_plot_defaults_to_single_component(self):
        series = self.target_ts["price"]
        model = LinearRegressionModel(
            lags=4,
            output_chunk_length=1,
        )
        model.fit(series=series)

        shap_explain = ShapExplainer(model)
        fplot = shap_explain.force_plot(
            foreground_series=series[100:105],
            horizon=1,
        )

        assert isinstance(fplot, shap.plots._force.BaseVisualizer)

    def test_regression_shap_explainer_builder_and_background_sampling(self):
        series = self.target_ts["price"]

        linear_model = LinearRegressionModel(lags=1, output_chunk_length=1)
        linear_model.fit(series=series)

        too_small_background = linear_timeseries(
            start_value=1,
            end_value=MIN_BACKGROUND_SAMPLE,
            length=MIN_BACKGROUND_SAMPLE,
            column_name="price",
        )
        with pytest.raises(ValueError, match="background dataset is too small"):
            ShapExplainer(
                linear_model,
                background_series=too_small_background,
                shap_method="linear",
            )

        linear_explainer = ShapExplainer(
            linear_model,
            background_series=series[-20:],
            background_num_samples=1,
            shap_method="linear",
        )
        assert isinstance(linear_explainer.explainer.explainer, shap.explainers.Linear)
        assert len(linear_explainer.explainer.background) == 1

        kernel_model = SKLearnModel(
            lags=1,
            output_chunk_length=1,
            model=sklearn.dummy.DummyRegressor(),
        )
        kernel_model.fit(series=series)
        kernel_explainer = ShapExplainer(
            kernel_model,
            background_series=series[-20:],
            background_num_samples=1,
        )
        assert isinstance(kernel_explainer.explainer.explainer, shap.explainers.Kernel)
        assert len(kernel_explainer.explainer.background) == 1

    @pytest.mark.parametrize(
        "config",
        param_product(
            [[0.1, 0.5, 0.9], [0.5]],
            [(LinearRegressionModel, {})]
            + (
                [
                    (LightGBMModel, lgbm_test_params),
                    (XGBModel, xgb_test_params),
                    (CatBoostModel, cb_test_params),
                ]
                if GBM_AVAILABLE
                else []
            ),
        ),
    )
    def test_explain_probabilistic_model(self, config):
        quantiles, (model_cls, model_kwargs) = config
        series = self.target_ts
        foreground_series = series[-20:]

        model = model_cls(
            lags=4,
            output_chunk_length=2,
            likelihood="quantile",
            quantiles=quantiles,
            **model_kwargs,
        )
        model.fit(series=series)

        explainer = ShapExplainer(model)
        results = explainer.explain(foreground_series=foreground_series)

        assert model.likelihood is not None
        likelihood_components = model.likelihood.component_names(series)
        assert set(explainer.explainer.target_components_likelihood) == set(
            likelihood_components
        )

        # pre-likelihood component names should not be available
        with pytest.raises(ValueError, match='Component "price" is not available'):
            results.get_explanation(horizon=1, component="price")

        components = {
            f"{name}_target_lag-{lag + 1}"
            for name in series.columns
            for lag in range(abs(min(model.tabularizer.extreme_lags("target"))))
        }

        valid_horizon = 2

        # check explanation is returned for valid horizon, component, and input features
        explanation = results.get_explanation(
            horizon=valid_horizon, component=likelihood_components[0]
        )
        assert isinstance(explanation, TimeSeries)
        assert set(explanation.components) == components
        assert np.isfinite(explanation.values()).all()

        # verify SHAP additivity: shap_values_sum + base_value ≈ prediction
        pred = model.historical_forecasts(
            series=foreground_series,
            forecast_horizon=valid_horizon,
            last_points_only=True,
            overlap_end=True,
            retrain=False,
            predict_likelihood_parameters=True,
        )
        assert isinstance(pred, TimeSeries)
        shap_values_sum = explanation.values().sum(axis=1)
        base_values = pred[likelihood_components[0]].values().ravel() - shap_values_sum
        np.testing.assert_allclose(base_values, base_values[0], rtol=1e-3, atol=1e-5)

        # check feature values for valid horizon and component
        feature_values = results.get_feature_values(
            horizon=valid_horizon,
            component=likelihood_components[0],
        )
        assert isinstance(feature_values, TimeSeries)
        assert feature_values.n_timesteps == explanation.n_timesteps
        assert set(feature_values.components) == components
        assert np.isfinite(feature_values.values()).all()

        # check shap explanation object for valid horizon and component
        shap_explanation_object = results.get_shap_explanation_object(
            horizon=valid_horizon,
            component=likelihood_components[-1],
        )
        explanation = results.get_explanation(
            horizon=valid_horizon, component=likelihood_components[-1]
        )
        assert isinstance(shap_explanation_object, shap.Explanation)
        np.testing.assert_array_equal(
            shap_explanation_object.values,
            explanation.values(),
        )
        np.testing.assert_array_equal(
            shap_explanation_object.data,
            feature_values.values(),
        )
        shap_values_sum = explanation.values().sum(axis=1)
        base_values = pred[likelihood_components[-1]].values().ravel() - shap_values_sum
        np.testing.assert_allclose(
            shap_explanation_object.base_values,
            base_values,
            rtol=1e-3,
            atol=1e-5,
        )

    @pytest.mark.parametrize(
        "config",
        param_product(
            [[0.1, 0.5, 0.9], [0.5]],
            [(LinearRegressionModel, {})]
            + (
                [
                    (LightGBMModel, lgbm_test_params),
                    (XGBModel, xgb_test_params),
                    (CatBoostModel, cb_test_params),
                ]
                if GBM_AVAILABLE
                else []
            ),
        ),
    )
    def test_explain_single_probabilistic_model(self, config):
        quantiles, (model_cls, model_kwargs) = config
        series = self.target_ts
        foreground_series = series[-10:]

        model = model_cls(
            lags=4,
            output_chunk_length=2,
            likelihood="quantile",
            quantiles=quantiles,
            **model_kwargs,
        )
        model.fit(series=series)

        explainer = ShapExplainer(model)
        results = explainer.explain_single(
            foreground_series=foreground_series,
        )

        assert model.likelihood is not None
        likelihood_components = model.likelihood.component_names(series)
        assert set(explainer.explainer.target_components_likelihood) == set(
            likelihood_components
        )

        # pre-likelihood component names should not be available
        with pytest.raises(ValueError, match='Component "price" is not available'):
            results.get_explanation(component="price")

        components = {
            f"{name}_target_lag-{lag + 1}"
            for name in series.columns
            for lag in range(abs(min(model.tabularizer.extreme_lags("target"))))
        }

        explanation = results.get_explanation(component=likelihood_components[0])
        assert isinstance(explanation, TimeSeries)
        assert explanation.n_timesteps == model.output_chunk_length
        assert set(explanation.components) == components
        assert np.isfinite(explanation.values()).all()

        prediction = model.predict(
            n=model.output_chunk_length,
            series=foreground_series,
            predict_likelihood_parameters=True,
        )
        assert isinstance(prediction, TimeSeries)
        assert prediction.n_timesteps == explanation.n_timesteps

        with pytest.raises(ValueError, match="component parameter is required"):
            results.get_feature_values(component=None)

        feature_values = results.get_feature_values(component=likelihood_components[0])
        assert isinstance(feature_values, TimeSeries)
        assert feature_values.n_timesteps == 1
        assert set(feature_values.components) == components
        assert np.isfinite(feature_values.values()).all()

        shap_explanation_object = results.get_shap_explanation_object(
            component=likelihood_components[-1]
        )
        explanation = results.get_explanation(component=likelihood_components[-1])
        assert isinstance(explanation, TimeSeries)
        assert isinstance(shap_explanation_object, shap.Explanation)
        np.testing.assert_array_equal(
            shap_explanation_object.values,
            explanation.values(),
        )
        np.testing.assert_array_equal(
            shap_explanation_object.data[:1],
            feature_values.values(),
        )
        shap_values_sum = explanation.values().sum(axis=1)
        base_values = (
            prediction[likelihood_components[-1]].values().ravel() - shap_values_sum
        )
        np.testing.assert_allclose(
            shap_explanation_object.base_values,
            base_values,
            rtol=1e-3,
            atol=1e-8,
        )

    def test_invalid_model_or_shap_method(self):
        with pytest.raises(
            ValueError,
            match="`model` must be a Darts `ForecastingModel` object.",
        ):
            ShapExplainer(model=None)

        model = LinearRegressionModel(lags=4)
        model.fit(series=self.target_ts)
        explainer = ShapExplainer(model)

        with pytest.raises(
            ValueError,
            match="Only models of type `SKLearnModel` are supported.",
        ):
            explainer.explainer._validate_model(model=NaiveSeasonal(K=1))

        with pytest.raises(ValueError, match="Unknown SHAP method `'invalid'`."):
            explainer.explainer._build_explainer(
                model=model,
                background=explainer.explainer.background,
                shap_method="invalid",
            )

    @pytest.mark.skipif(
        not GBM_AVAILABLE, reason="requires gradient boosting libraries"
    )
    def test_explain_multiquantile_multivariate(self):
        """Estimators that natively output all quantiles are explained once per target component, and the
        SHAP values are sliced per likelihood parameter."""
        series = sine_timeseries(length=100, value_frequency=0.05).stack(
            linear_timeseries(length=100)
        )
        quantiles = [0.1, 0.5, 0.9]
        ocl = 2
        model = CatBoostModel(
            lags=3,
            output_chunk_length=ocl,
            likelihood="multiquantile",
            quantiles=quantiles,
            iterations=10,
            depth=2,
            verbose=-1,
        )
        model.fit(series)

        explainer = ShapExplainer(model)
        results = explainer.explain()

        likelihood_components = model.likelihood.component_names(series)
        assert len(likelihood_components) == series.n_components * len(quantiles)
        assert explainer.explainer.target_components_likelihood == likelihood_components

        feature_names = {
            f"{name}_target_lag-{lag + 1}"
            for name in series.columns
            for lag in range(3)
        }
        foreground_arr = explainer.explainer.background.horizon(0)
        for h in range(1, ocl + 1):
            for t_idx in range(series.n_components):
                # SHAP values from running the explainer directly on the estimator
                estimator = model.get_estimator(horizon=h - 1, target_dim=t_idx)
                expected = shap.TreeExplainer(estimator)(foreground_arr).values
                assert expected.shape[-1] == len(quantiles)
                for q_idx in range(len(quantiles)):
                    component = likelihood_components[t_idx * len(quantiles) + q_idx]
                    explanation = results.get_explanation(
                        horizon=h, component=component
                    )
                    assert set(explanation.components) == feature_names
                    np.testing.assert_allclose(
                        explanation.values(),
                        expected[:, :, q_idx],
                        rtol=1e-5,
                        atol=1e-8,
                    )

        # requesting a subset of the likelihood components gives identical values
        subset = [likelihood_components[4]]
        results_subset = explainer.explain(target_components=subset)
        np.testing.assert_allclose(
            results_subset.get_explanation(horizon=2, component=subset[0]).values(),
            results.get_explanation(horizon=2, component=subset[0]).values(),
        )

    @pytest.mark.skipif(
        not GBM_AVAILABLE, reason="requires gradient boosting libraries"
    )
    def test_explain_gaussian_likelihood_multivariate(self):
        series = sine_timeseries(length=100, value_frequency=0.05).stack(
            linear_timeseries(length=100)
        )
        model = CatBoostModel(
            lags=3, output_chunk_length=2, likelihood="gaussian", **cb_test_params
        )
        model.fit(series)
        likelihood_components = model.likelihood.component_names(series)
        assert likelihood_components == [
            "sine_mu",
            "sine_sigma",
            "linear_mu",
            "linear_sigma",
        ]

        # the tree explainer does not return values for all likelihood parameters
        explainer = ShapExplainer(model)
        with pytest.raises(ValueError, match="did not return one set of values"):
            explainer.explain()
        with pytest.raises(ValueError, match="did not return one set of values"):
            explainer.explain(target_components=["sine_mu"])

        # model-agnostic methods explain all likelihood parameters
        explainer = ShapExplainer(model, shap_method="permutation")
        results = explainer.explain(foreground_series=series[-20:])
        for h in [1, 2]:
            for component in likelihood_components:
                explanation = results.get_explanation(horizon=h, component=component)
                assert explanation.n_components == 6
                assert np.isfinite(explanation.values()).all()

    @pytest.mark.skipif(
        not GBM_AVAILABLE, reason="requires gradient boosting libraries"
    )
    def test_explain_single_multiquantile_multivariate(self):
        series = sine_timeseries(length=100, value_frequency=0.05).stack(
            linear_timeseries(length=100)
        )
        model = CatBoostModel(
            lags=3,
            output_chunk_length=2,
            likelihood="multiquantile",
            quantiles=[0.1, 0.5, 0.9],
            **cb_test_params,
        )
        model.fit(series)

        explainer = ShapExplainer(model)
        result = explainer.explain_single()
        for comp in model.likelihood.component_names(series):
            explanation = result.get_explanation(component=comp)
            # one row per explained horizon, one column per lagged feature
            assert explanation.values().shape == (2, 6)
            assert np.isfinite(explanation.values()).all()


class TestShapExplainerHorizonDependentFeatures:
    """Tests models where the features depend on the forecast horizon: with step-wise future covariates lags and / or
    `multi_models=False`."""

    ocl = 3
    n = 60
    rng = np.random.default_rng(42)
    series = TimeSeries.from_times_and_values(
        pd.date_range("2020-01-01", periods=n, freq="D"),
        rng.normal(size=(n, 2)),
        columns=["y0", "y1"],
    )
    future_covariates = TimeSeries.from_times_and_values(
        pd.date_range("2019-12-22", periods=n + 30, freq="D"),
        rng.normal(size=(n + 30, 2)),
        columns=["a", "b"],
    )

    def _fit(self, model_cls=LinearRegressionModel, series=None, **kwargs):
        kwargs = {
            "lags": [-3, -1],
            "lags_future_covariates": [-1, 0],
            "output_chunk_length": self.ocl,
            **kwargs,
        }
        series = self.series if series is None else series
        return model_cls(**kwargs).fit(series, future_covariates=self.future_covariates)

    @staticmethod
    def _reconstruct(explanation: shap.Explanation) -> np.ndarray:
        """The model output explained by the SHAP values."""
        return explanation.base_values + explanation.values.sum(axis=1)

    @pytest.mark.parametrize(
        "config",
        param_product(
            [True, False],  # multi_models
            [False, True, {"a": True}],  # step-wise lags
            [1, 2],  # n components
            [0, 2],  # output chunk shift
        ),
    )
    def test_explanations_match_forecasts(self, config):
        """SHAP values and base values sum up to the forecasts for all horizons and components."""
        multi_models, stepwise, n_components, shift = config
        series = self.series[self.series.columns[:n_components].tolist()]
        model = self._fit(
            series=series,
            multi_models=multi_models,
            lags_future_covariates_stepwise=stepwise,
            output_chunk_shift=shift,
        )
        explainer = ShapExplainer(model, test_stationarity=False)

        # all forecasts
        result = explainer.explain()
        hfc = model.historical_forecasts(
            series,
            future_covariates=self.future_covariates,
            forecast_horizon=self.ocl,
            retrain=False,
            overlap_end=True,
            last_points_only=False,
        )
        # (n forecasts, horizon, n components)
        expected = np.stack([fc.values() for fc in hfc])
        starts = [fc.start_time() - shift * series.freq for fc in hfc]
        for h in range(1, self.ocl + 1):
            for c_idx, comp in enumerate(series.columns):
                explanation = result.get_explanation(h, comp)
                assert list(explanation.time_index) == starts
                assert list(explanation.columns) == model.lagged_feature_names
                actual = self._reconstruct(result.get_shap_explanation_object(h, comp))
                np.testing.assert_allclose(actual, expected[:, h - 1, c_idx])

        # last forecast
        result = explainer.explain_single()
        pred = model.predict(self.ocl, future_covariates=self.future_covariates)
        is_horizon_dependent = not multi_models or stepwise is not False
        for comp in series.columns:
            shap_object = result.get_shap_explanation_object(comp)
            np.testing.assert_allclose(
                self._reconstruct(shap_object), pred[comp].values()[:, 0]
            )
            feature_values = result.get_feature_values(comp)
            assert len(feature_values) == (self.ocl if is_horizon_dependent else 1)
            assert_array_equal(
                feature_values.values(), shap_object.data[: len(feature_values)]
            )

    @pytest.mark.parametrize("multi_models", [True, False])
    def test_feature_values(self, multi_models):
        """The feature values are the values that the model reads for each horizon."""
        model = self._fit(
            series=self.series["y0"],
            multi_models=multi_models,
            lags_future_covariates_stepwise={"a": True},
        )
        result = ShapExplainer(model, test_stationarity=False).explain()
        target = self.series["y0"].to_series()
        covs = self.future_covariates.to_dataframe()
        day = self.series.freq
        for h in range(self.ocl):
            values = result.get_feature_values(horizon=h + 1).to_dataframe()
            # with `multi_models=False`, all lags are shifted into the past, except for the step-wise ones, which are
            # always relative to the horizon
            shift = 0 if multi_models else h - (self.ocl - 1)
            a_lag = "a_futcov_lag0" if multi_models else "a_futcov_lag2"
            assert_array_equal(
                values["y0_target_lag-1"], target[values.index + (shift - 1) * day]
            )
            assert_array_equal(
                values["b_futcov_lag0"], covs["b"][values.index + shift * day]
            )
            assert_array_equal(values[a_lag], covs["a"][values.index + h * day])

    @pytest.mark.parametrize("multi_models", [True, False])
    def test_multiple_series(self, multi_models):
        """Horizons never read the features of another series."""
        model = self._fit(
            multi_models=multi_models, lags_future_covariates_stepwise=True
        )
        series = [self.series, self.series[10:30], self.series[-15:]]
        covs = [self.future_covariates] * len(series)
        explainer = ShapExplainer(model, series, None, covs, test_stationarity=False)

        results = explainer.explain()
        plotted = explainer.explainer.shap_explanations(
            explainer.explainer.create_shap_input(series, None, covs),
            horizons=[1, 2, 3],
            target_components=["y0"],
        )
        for h in range(1, self.ocl + 1):
            expected = results.get_explanation(h, "y0")
            for ts, explanation in zip(series, expected):
                assert explanation.end_time() == ts.end_time() + ts.freq
            np.testing.assert_allclose(
                plotted[h]["y0"].values,
                np.concatenate([explanation.values() for explanation in expected]),
            )

    def test_too_short_series(self):
        model = self._fit(multi_models=False)
        explainer = ShapExplainer(model, test_stationarity=False)
        # enough to create feature rows, but not to predict all horizons
        short = self.series[:4]
        with pytest.raises(ValueError, match="foreground series are too short"):
            explainer.explain(short, None, self.future_covariates)

        # ignored if there are other series
        covs = [self.future_covariates] * 2
        adapter = explainer.explainer
        shap_input = adapter.create_shap_input([short, self.series], None, covs)
        expected = adapter.create_shap_input(self.series, None, covs[:1])
        assert shap_input.times.equals(expected.times)
        for h in range(self.ocl):
            assert_array_equal(shap_input.horizon(h), expected.horizon(h))

    @pytest.mark.parametrize("n_components", [1, 2])
    def test_last_step_explainer_runs_once(self, n_components):
        """With `multi_models=False`, all horizons are explained with a single run on only the required rows."""
        series = self.series[self.series.columns[:n_components].tolist()]
        model = self._fit(series=series, multi_models=False)
        explainer = ShapExplainer(model, test_stationarity=False)
        n_forecasts = len(explainer.explainer.background)
        full = explainer.explain()

        shap_cls = type(explainer.explainer.explainer)
        with patch.object(
            shap_cls, "__call__", autospec=True, side_effect=shap_cls.__call__
        ) as mock:
            explainer.explain()
            assert mock.call_count == 1
            assert len(mock.call_args.args[1]) == n_forecasts + self.ocl - 1
            explainer.explain_single()
            assert mock.call_count == 2
            assert len(mock.call_args.args[1]) == self.ocl
            subset = explainer.explain(horizons=2)
            assert mock.call_count == 3
            assert len(mock.call_args.args[1]) == n_forecasts

        for comp in series.columns:
            np.testing.assert_allclose(
                subset.get_explanation(2, comp).values(),
                full.get_explanation(2, comp).values(),
            )

    @pytest.mark.skipif(
        not GBM_AVAILABLE, reason="requires gradient boosting libraries"
    )
    @pytest.mark.parametrize(
        "config",
        param_product(
            [
                (LightGBMModel, {"n_estimators": 5, "verbosity": -1}, "quantile"),
                (
                    CatBoostModel,
                    {"iterations": 5, "depth": 2, "verbose": -1},
                    "multiquantile",
                ),
            ],
            [True, False],  # multi_models
            [1, 2],  # n components
        ),
    )
    def test_quantile_models(self, config):
        (model_cls, kwargs, likelihood), multi_models, n_components = config
        series = self.series[self.series.columns[:n_components].tolist()]
        model = self._fit(
            model_cls,
            series=series,
            multi_models=multi_models,
            lags_future_covariates_stepwise=True,
            likelihood=likelihood,
            quantiles=[0.1, 0.5, 0.9],
            **kwargs,
        )
        result = ShapExplainer(model, test_stationarity=False).explain_single()
        pred = model.predict(
            self.ocl,
            future_covariates=self.future_covariates,
            predict_likelihood_parameters=True,
        )
        # predictions sort the quantiles
        for comp in series.columns:
            names = [name for name in pred.columns if name.startswith(comp)]
            actual = [
                self._reconstruct(result.get_shap_explanation_object(name))
                for name in names
            ]
            np.testing.assert_allclose(
                np.sort(actual, axis=0), pred[names].values().T, rtol=1e-4, atol=1e-5
            )

    @pytest.mark.parametrize("multi_models", [True, False])
    def test_encoders_and_static_covariates(self, multi_models):
        series = self.series.with_static_covariates(
            pd.DataFrame({"st0": [0.0, 1.0], "st1": [2.0, 3.0]})
        )
        model = LinearRegressionModel(
            lags=2,
            lags_future_covariates=[0, 1],
            lags_future_covariates_stepwise=True,
            output_chunk_length=self.ocl,
            multi_models=multi_models,
            add_encoders={"datetime_attribute": {"future": ["dayofweek", "day"]}},
        ).fit(series)
        explainer = ShapExplainer(model, test_stationarity=False)
        for foreground in [None, series[-20:]]:
            result = explainer.explain_single(foreground)
            # without foreground, the encodings from training limit the last forecast that can be explained
            start = result.get_explanation("y0").start_time()
            assert foreground is None or start == series.end_time() + series.freq
            pred = model.predict(
                self.ocl, series=series.slice(series.start_time(), start - series.freq)
            )
            for comp in series.columns:
                np.testing.assert_allclose(
                    self._reconstruct(result.get_shap_explanation_object(comp)),
                    pred[comp].values()[:, 0],
                )

    @pytest.mark.parametrize("multi_models", [True, False])
    def test_plots(self, multi_models, mpl_safe_plotting):
        """The plots use the feature values of the plotted horizon."""
        model = self._fit(
            multi_models=multi_models, lags_future_covariates_stepwise=True
        )
        explainer = ShapExplainer(model, test_stationarity=False)
        with patch(
            "darts.explainability.shap_explainer.shap.summary_plot"
        ) as summary_plot:
            shaps = explainer.summary_plot(num_samples=7, target_components="y0")
        assert summary_plot.call_count == self.ocl
        for h, call in enumerate(summary_plot.call_args_list, start=1):
            assert call.kwargs["features"].shape == (7, len(model.lagged_feature_names))
            assert_array_equal(call.kwargs["features"], shaps[h]["y0"].data)
        assert not np.array_equal(shaps[1]["y0"].data, shaps[3]["y0"].data)

        explainer.summary_plot(num_samples=7, horizons=3)
        fplot = explainer.force_plot(horizon=3, target_component="y1")
        assert isinstance(fplot, shap.plots._force.BaseVisualizer)


class TestExplainabilityUtilsInputValidation:
    def test_process_input_covariates_without_series(self):
        model = LinearRegressionModel(lags=3, lags_past_covariates=3)
        ts = TimeSeries.from_values(np.random.rand(50))
        cov = TimeSeries.from_values(np.random.rand(50))
        model.fit(ts, past_covariates=cov)
        with pytest.raises(ValueError, match="covariates but no.*series"):
            process_input(
                n=1,
                model=model,
                input_type="background",
                series=None,
                past_covariates=cov,
            )

    def test_check_valid_input_future_covariates_length_mismatch(self):
        model = LinearRegressionModel(lags=3)
        ts1 = TimeSeries.from_values(np.random.rand(20))
        ts2 = TimeSeries.from_values(np.random.rand(20))
        fc1 = TimeSeries.from_values(np.random.rand(20))
        model.fit(ts1)
        with pytest.raises(ValueError, match="number of.*series and future covariates"):
            _check_valid_input(
                model=model,
                input_type="background",
                series=[ts1, ts2],
                past_covariates=None,
                future_covariates=[fc1],
                target_components=ts1.columns.to_list(),
                past_covariates_components=None,
                future_covariates_components=fc1.columns.to_list(),
            )

    def test_check_valid_input_component_names_mismatch(self):
        model = LinearRegressionModel(lags=3)
        ts1 = TimeSeries.from_values(np.random.rand(20, 1), columns=["a"])
        ts2 = TimeSeries.from_values(np.random.rand(20, 1), columns=["b"])
        model.fit(ts1)
        with pytest.raises(ValueError, match="Columns names must be identical"):
            _check_valid_input(
                model=model,
                input_type="background",
                series=[ts1, ts2],
                past_covariates=None,
                future_covariates=None,
                target_components=ts1.columns.to_list(),
                past_covariates_components=None,
                future_covariates_components=None,
                check_component_names=True,
            )
