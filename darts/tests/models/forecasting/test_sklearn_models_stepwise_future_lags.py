import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from darts import TimeSeries
from darts.models import (
    CatBoostClassifierModel,
    CatBoostModel,
    LightGBMClassifierModel,
    LightGBMModel,
    LinearRegressionModel,
    NaiveDrift,
    NaiveSeasonal,
    RegressionEnsembleModel,
    SKLearnClassifierModel,
    SKLearnModel,
    XGBClassifierModel,
    XGBModel,
)
from darts.tests.conftest import GBM_AVAILABLE
from darts.utils.data.tabularization import LaggedFeatures
from darts.utils.data.tabularization.utils import FUTURE_COV
from darts.utils.multioutput import MultiOutputRegressor

OCL = 4


def _make_data(
    n_target: int = 80,
    margin: int = 24,
    multivariate: bool = False,
    with_static: bool = False,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    total = n_target + margin
    idx = pd.date_range("2024-01-01", periods=total, freq="D")

    fc0 = np.sin(np.linspace(0, 12, total)) + 0.1 * rng.standard_normal(total)
    fc1 = np.cos(np.linspace(0, 7, total)) + 0.1 * rng.standard_normal(total)
    future = TimeSeries.from_times_and_values(
        idx, np.column_stack([fc0, fc1]), columns=["fc0", "fc1"]
    )

    t = np.arange(n_target, dtype=float)
    y0 = 0.3 * np.sin(t / 5.0) + 2.0 * fc0[:n_target] - 0.5 * fc1[:n_target]
    if multivariate:
        y1 = 0.2 * np.cos(t / 4.0) - 1.5 * fc0[:n_target] + 0.8 * fc1[:n_target]
        vals = np.column_stack([y0, y1])
        cols = ["y0", "y1"]
    else:
        vals = y0[:, None]
        cols = ["y0"]

    target = TimeSeries.from_times_and_values(idx[:n_target], vals, columns=cols)
    if with_static:
        static_df = pd.DataFrame(
            {"s0": [1.0 + i for i in range(len(cols))]},
            index=target.components,
        )
        target = target.with_static_covariates(static_df)
    return target, future


def _make_classification_data(n_target: int = 80, margin: int = 24):
    rng = np.random.default_rng(7)
    total = n_target + margin
    idx = pd.date_range("2024-01-01", periods=total, freq="D")
    fc0 = rng.integers(0, 3, size=total).astype(float)
    fc1 = rng.standard_normal(total)
    future = TimeSeries.from_times_and_values(
        idx, np.column_stack([fc0, fc1]), columns=["fc0", "fc1"]
    )
    y = ((fc0[:n_target] > 0) & (fc1[:n_target] > -0.5)).astype(int)
    target = TimeSeries.from_times_and_values(idx[:n_target], y, columns=["y0"])
    return target, future


class TestStepwiseFutureLagsModels:
    @pytest.mark.parametrize(
        "lags_fc,stepwise",
        [
            ([0], True),
            ([-1, 0], True),
            ([0], {"fc0": True}),
            ([0], {"fc0": True, "default_lags": False}),
            ({"fc0": [0], "fc1": [-1]}, {"fc0": True, "fc1": False}),
        ],
    )
    def test_horizon_oracle_equivalence_linear(self, lags_fc, stepwise):
        target, future = _make_data(multivariate=True, with_static=True)
        model_sw = LinearRegressionModel(
            lags=2,
            lags_future_covariates=lags_fc,
            lags_future_covariates_stepwise=stepwise,
            output_chunk_length=OCL,
        )
        model_sw.fit(target, future_covariates=future)
        assert isinstance(model_sw.model, MultiOutputRegressor)
        assert len(model_sw.model.estimators_) == OCL * target.width
        pred_sw = model_sw.predict(OCL, future_covariates=future)

        if isinstance(lags_fc, list):
            per_comp = {"fc0": lags_fc, "fc1": lags_fc}
        else:
            per_comp = lags_fc
        flags = (
            {"fc0": True, "fc1": True}
            if stepwise is True
            else {
                "fc0": stepwise.get("fc0", stepwise.get("default_lags", False)),
                "fc1": stepwise.get("fc1", stepwise.get("default_lags", False)),
            }
        )

        # Verify each horizon estimator predicts the exact same value as a horizon-shifted oracle
        for h in range(OCL):
            shifted_fc = {
                comp: [lag + (h if flags[comp] else 0) for lag in comp_lags]
                for comp, comp_lags in per_comp.items()
            }
            oracle = LinearRegressionModel(
                lags=2,
                lags_future_covariates=shifted_fc,
                output_chunk_length=OCL,
            )
            oracle.fit(target, future_covariates=future)
            pred_oracle = oracle.predict(OCL, future_covariates=future)
            np.testing.assert_allclose(
                pred_sw.values()[h],
                pred_oracle.values()[h],
                atol=1e-10,
            )

    @pytest.mark.parametrize(
        "lags_fc,stepwise,ref_lags_fc",
        [
            ([0], True, [OCL - 1]),
            ([0], {"fc0": True}, {"fc0": [OCL - 1], "fc1": [0]}),
            (
                [0],
                {"fc0": True, "default_lags": False},
                {"fc0": [OCL - 1], "fc1": [0]},
            ),
            (
                {"fc0": [-1, 0], "fc1": [0]},
                {"fc0": True, "fc1": False},
                {"fc0": [OCL - 2, OCL - 1], "fc1": [0]},
            ),
        ],
    )
    def test_multi_models_false_equivalence(self, lags_fc, stepwise, ref_lags_fc):
        target, future = _make_data(multivariate=True)
        model_sw = LinearRegressionModel(
            lags=2,
            lags_future_covariates=lags_fc,
            lags_future_covariates_stepwise=stepwise,
            output_chunk_length=OCL,
            multi_models=False,
        )
        model_ref = LinearRegressionModel(
            lags=2,
            lags_future_covariates=ref_lags_fc,
            output_chunk_length=OCL,
            multi_models=False,
        )
        model_sw.fit(target, future_covariates=future)
        model_ref.fit(target, future_covariates=future)

        # Finding H1A: multi_models=False collapses step-wise lags into static shifts,
        # so native multi-output estimators must NOT be wrapped in MultiOutputRegressor.
        assert not isinstance(model_sw.model, MultiOutputRegressor)
        assert not model_sw.tabularizer.has_stepwise_future_lags
        assert model_sw.lagged_feature_names == model_ref.lagged_feature_names

        for h in [OCL - 1, OCL, 2 * OCL + 1]:
            pred_sw = model_sw.predict(n=h, future_covariates=future)
            pred_ref = model_ref.predict(n=h, future_covariates=future)
            np.testing.assert_allclose(pred_sw.values(), pred_ref.values(), atol=1e-12)

    def test_multi_models_true_no_active_stepwise_stays_native(self):
        """Finding H1B: when all fitted components resolve to False, keep native multi-output."""
        target, future = _make_data(multivariate=True)
        future_fc0 = future["fc0"]
        model = LinearRegressionModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"fc0": False, "default_lags": True},
            output_chunk_length=OCL,
            multi_models=True,
        )
        model.fit(target, future_covariates=future_fc0)
        assert not model.tabularizer.has_stepwise_future_lags
        assert not isinstance(model.model, MultiOutputRegressor)
        pred = model.predict(OCL, future_covariates=future_fc0)
        assert len(pred) == OCL
        assert np.all(np.isfinite(pred.values()))

    def test_partial_dict_with_add_encoders(self):
        """Omitted components (including encoder components) default to False."""
        target, future = _make_data(multivariate=False)
        preds = []
        for stepwise in [
            {"fc0": True},
            {"fc0": True, "default_lags": False},
            {"fc0": True, "default_lags": True},
        ]:
            model = LinearRegressionModel(
                lags=2,
                lags_future_covariates=[0],
                lags_future_covariates_stepwise=stepwise,
                add_encoders={"position": {"future": ["relative"]}},
                output_chunk_length=OCL,
            )
            model.fit(target, future_covariates=future)
            preds.append(model.predict(OCL, future_covariates=future).values())

        np.testing.assert_allclose(preds[0], preds[1], atol=1e-12)
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(preds[0], preds[2], atol=1e-12)

    def test_autoregressive_and_output_chunk_shift(self):
        target, future = _make_data()
        model_ar = LinearRegressionModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=OCL,
        )
        model_ar.fit(target, future_covariates=future)
        pred_ar = model_ar.predict(OCL * 2 + 1, future_covariates=future)
        assert len(pred_ar) == OCL * 2 + 1
        assert np.all(np.isfinite(pred_ar.values()))

        # Exact minimum covariate length for autoregressive n = OCL + 2 (6 steps):
        # Last chunk shifts back to t_pred = n - OCL = 2, and horizon h = OCL - 1 reads
        # lag 0 + (OCL - 1) = +3 from t_pred, i.e., target.end_time() + n_ar * freq.
        n_ar = OCL + 2
        pred_ar_n = model_ar.predict(n_ar, future_covariates=future)
        exact_end = target.end_time() + n_ar * target.freq
        future_exact = future.slice(future.start_time(), exact_end)
        pred_exact = model_ar.predict(n_ar, future_covariates=future_exact)
        assert len(pred_exact) == n_ar
        np.testing.assert_allclose(pred_exact.values(), pred_ar_n.values(), atol=1e-12)

        # 1 step shorter must fail with the step-wise horizon offset hint (Point 10)
        future_short = future.slice(future.start_time(), exact_end - target.freq)
        with pytest.raises(
            ValueError, match=r"\(including the step-wise horizon offset\)"
        ):
            model_ar.predict(n_ar, future_covariates=future_short)

    def test_output_chunk_shift(self):
        target, future = _make_data()
        model_shift = LinearRegressionModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=OCL,
            output_chunk_shift=2,
        )
        model_shift.fit(target, future_covariates=future)
        pred_shift = model_shift.predict(OCL, future_covariates=future)
        assert len(pred_shift) == OCL
        assert pred_shift.start_time() == target.end_time() + 3 * target.freq

    @pytest.mark.parametrize(
        "lags_fc,stepwise",
        [
            ([0], True),
            ([-1, 0], {"fc0": True}),
            ({"fc0": [-1, 0], "fc1": [0]}, {"fc0": True}),
        ],
    )
    @pytest.mark.parametrize("multi_models", [True, False])
    # two full output chunks, and a last chunk that steps back to end at `n`
    @pytest.mark.parametrize("n", [2 * OCL, 2 * OCL + 1])
    def test_autoregression_equals_chunkwise_prediction(
        self, lags_fc, stepwise, multi_models, n
    ):
        target, future = _make_data(multivariate=True)
        model = LinearRegressionModel(
            lags=2,
            lags_future_covariates=lags_fc,
            lags_future_covariates_stepwise=stepwise,
            output_chunk_length=OCL,
            multi_models=multi_models,
        )
        model.fit(target, future_covariates=future)
        pred = model.predict(n, series=target, future_covariates=future)

        # reference: forecast one output chunk at a time and append it to the series; the last chunk is
        # forecasted from an earlier point, so that it ends at `n`
        series = target
        while len(series) < len(target) + n:
            n_remaining = len(target) + n - len(series)
            n_step_back = max(0, OCL - n_remaining)
            chunk = model.predict(
                OCL,
                series=series[: len(series) - n_step_back],
                future_covariates=future,
            )
            series = series.append(chunk[n_step_back:])
        expected = series[len(target) :]

        assert pred.time_index.equals(expected.time_index)
        np.testing.assert_allclose(pred.values(), expected.values(), atol=1e-10)

    def test_static_covariates_multiple_series_and_encoders(self):
        t1, f1 = _make_data(n_target=60, margin=20, with_static=True, seed=1)
        t2, f2 = _make_data(n_target=65, margin=20, with_static=True, seed=2)
        model = LinearRegressionModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            add_encoders={"cyclic": {"future": ["dayofweek"]}},
            output_chunk_length=OCL,
            use_static_covariates=True,
        )
        model.fit([t1, t2], future_covariates=[f1, f2])
        stepwise_comps = {
            "fc0",
            "fc1",
            "darts_enc_fc_cyc_dayofweek_sin",
            "darts_enc_fc_cyc_dayofweek_cos",
        }
        assert (
            model.tabularizer.lags_for(FUTURE_COV).fitted_component_stepwise.keys()
            == stepwise_comps
        )
        preds = model.predict(OCL, series=[t1, t2], future_covariates=[f1, f2])
        assert len(preds) == 2
        for pred in preds:
            assert len(pred) == OCL
            assert np.all(np.isfinite(pred.values()))

    @pytest.mark.skipif(not GBM_AVAILABLE, reason="gradient boosting model required")
    @pytest.mark.parametrize(
        "model_cls,extra_kwargs",
        [
            (LightGBMModel, {"n_estimators": 5, "verbose": -1, "random_state": 0}),
            (XGBModel, {"n_estimators": 5, "max_depth": 2, "random_state": 0}),
            (
                CatBoostModel,
                {"iterations": 5, "depth": 2, "verbose": 0, "random_state": 0},
            ),
        ],
    )
    def test_gbm_fit_and_predict(self, model_cls, extra_kwargs):
        target, future = _make_data()
        model = model_cls(
            lags=2,
            lags_future_covariates={"fc0": [0], "fc1": [-1]},
            lags_future_covariates_stepwise={"fc0": True, "fc1": False},
            output_chunk_length=OCL,
            **extra_kwargs,
        )
        model.fit(target, future_covariates=future)
        pred = model.predict(OCL + 2, future_covariates=future)
        assert len(pred) == OCL + 2
        assert np.all(np.isfinite(pred.values()))

    @pytest.mark.skipif(not GBM_AVAILABLE, reason="gradient boosting model required")
    @pytest.mark.parametrize(
        "model_cls,extra_kwargs",
        [
            (LightGBMModel, {"n_estimators": 5, "verbose": -1, "random_state": 0}),
            (XGBModel, {"n_estimators": 5, "max_depth": 2, "random_state": 0}),
            (
                CatBoostModel,
                {"iterations": 5, "depth": 2, "verbose": 0, "random_state": 0},
            ),
        ],
    )
    def test_per_quantile_with_val_series_and_parallel_lightgbm(
        self, model_cls, extra_kwargs
    ):
        """Regression test for #3393 (param_estimators) + step-wise + val_series + P2 parallel."""
        target, future = _make_data(n_target=100, margin=24, multivariate=True)
        train_y, val_y = target[:70], target[65:]
        quantiles = [0.1, 0.5, 0.9]

        preds = []
        for n_jobs in [1, 2]:
            model = model_cls(
                lags=2,
                lags_future_covariates=[0],
                lags_future_covariates_stepwise={"fc0": True, "default_lags": False},
                output_chunk_length=OCL,
                output_chunk_shift=1,
                likelihood="quantile",
                quantiles=quantiles,
                **extra_kwargs,
            )
            model.fit(
                train_y,
                future_covariates=future,
                val_series=val_y,
                val_future_covariates=future,
                n_jobs_multioutput_wrapper=n_jobs,
            )
            assert len(model.model.estimators_) == OCL * train_y.width * len(quantiles)
            est_h0 = model.get_estimator(horizon=0, target_dim=0, quantile=0.5)
            est_h1 = model.get_estimator(horizon=1, target_dim=0, quantile=0.5)
            assert est_h0 is not est_h1

            pred = model.predict(
                OCL,
                future_covariates=future,
                predict_likelihood_parameters=True,
            )
            assert pred.width == train_y.width * len(quantiles)
            assert np.all(np.isfinite(pred.values()))
            preds.append(pred)
        np.testing.assert_allclose(preds[0].values(), preds[1].values(), atol=1e-12)

    @pytest.mark.skipif(not GBM_AVAILABLE, reason="gradient boosting model required")
    def test_catboost_categorical_validation_per_horizon_and_val_series(
        self, monkeypatch
    ):
        target, future = _make_data(n_target=70, margin=20)
        int_vals = np.column_stack([
            np.arange(len(future)) % 3,
            future.values()[:, 1],
        ])
        fc_cat = TimeSeries.from_times_and_values(
            future.time_index, int_vals, columns=["fc0", "fc1"]
        )
        train_y, val_y = target[:50], target[45:]
        model = CatBoostModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"fc0": True, "default_lags": False},
            categorical_future_covariates="fc0",
            output_chunk_length=OCL,
            iterations=5,
            depth=2,
            verbose=0,
            random_state=0,
        )
        model.fit(
            train_y,
            future_covariates=fc_cat,
            val_series=val_y,
            val_future_covariates=fc_cat,
        )
        pred = model.predict(OCL, future_covariates=fc_cat)
        assert len(pred) == OCL
        assert np.all(np.isfinite(pred.values()))

        # Decimal value placed ONLY at the last future step accessed by horizon OCL - 1
        bad_vals = int_vals.copy()
        bad_vals[len(train_y) - 1, 0] = 1.5
        fc_bad = TimeSeries.from_times_and_values(
            future.time_index, bad_vals, columns=["fc0", "fc1"]
        )
        model_bad = CatBoostModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"fc0": True, "default_lags": False},
            categorical_future_covariates="fc0",
            output_chunk_length=OCL,
            iterations=5,
            depth=2,
            verbose=0,
            random_state=0,
        )

        # Verify _validate_categorical_components does NOT materialize the features of each horizon
        orig_horizon = LaggedFeatures.horizon
        horizon_calls = 0

        def _counting_horizon(self, h):
            nonlocal horizon_calls
            horizon_calls += 1
            return orig_horizon(self, h)

        monkeypatch.setattr(LaggedFeatures, "horizon", _counting_horizon)
        with pytest.raises(
            ValueError,
            match=r"^Categorical features must be integer-encoded, decimal values found instead\.$",
        ):
            model_bad.fit(train_y, future_covariates=fc_bad)
        assert horizon_calls == 0

    @pytest.mark.parametrize(
        "clf_cls,extra_kwargs",
        [
            (SKLearnClassifierModel, {}),
        ]
        + (
            [
                (
                    LightGBMClassifierModel,
                    {"n_estimators": 5, "verbose": -1, "random_state": 0},
                ),
                (
                    XGBClassifierModel,
                    {"n_estimators": 5, "max_depth": 2, "random_state": 0},
                ),
                (
                    CatBoostClassifierModel,
                    {"iterations": 5, "depth": 2, "verbose": 0, "random_state": 0},
                ),
            ]
            if GBM_AVAILABLE
            else []
        ),
    )
    def test_classifiers_predict_and_predict_proba(self, clf_cls, extra_kwargs):
        target, future = _make_classification_data()
        model = clf_cls(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"fc0": True, "default_lags": False},
            output_chunk_length=OCL,
            **extra_kwargs,
        )
        model.fit(target, future_covariates=future)
        pred = model.predict(OCL, future_covariates=future)
        pred_proba = model.predict(
            OCL,
            future_covariates=future,
            predict_likelihood_parameters=True,
        )
        assert len(pred) == OCL
        assert len(pred_proba) == OCL
        assert np.all(np.isfinite(pred_proba.values()))

    def test_n_jobs_parallel_matches_sequential(self):
        target, future = _make_data(multivariate=True)
        m1 = LinearRegressionModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=OCL,
        )
        m2 = LinearRegressionModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=OCL,
        )
        m1.fit(target, future_covariates=future, n_jobs_multioutput_wrapper=1)
        m2.fit(target, future_covariates=future, n_jobs_multioutput_wrapper=2)
        np.testing.assert_allclose(
            m1.predict(OCL, future_covariates=future).values(),
            m2.predict(OCL, future_covariates=future).values(),
            atol=1e-12,
        )

    def test_multioutput_materializes_each_horizon_once(self):
        seen_fit_ptrs: list[int] = []
        seen_pred_ptrs: list[int] = []

        class _RecordingRegressor(BaseEstimator, RegressorMixin):
            def fit(self, X, y):
                seen_fit_ptrs.append(X.__array_interface__["data"][0])
                self.mean_ = float(np.mean(y))
                return self

            def predict(self, X):
                seen_pred_ptrs.append(X.__array_interface__["data"][0])
                return np.full(len(X), self.mean_)

        target, future = _make_data(multivariate=True)
        model = SKLearnModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=OCL,
            model=_RecordingRegressor(),
        )
        model.fit(target, future_covariates=future, n_jobs_multioutput_wrapper=1)
        model.predict(OCL, future_covariates=future)

        # 2 components per horizon must receive the exact same memory pointer for each horizon
        n_targets = target.n_components
        assert len(seen_fit_ptrs) == OCL * n_targets
        assert len(seen_pred_ptrs) == OCL * n_targets
        for h in range(OCL):
            assert seen_fit_ptrs[n_targets * h] == seen_fit_ptrs[n_targets * h + 1]
            assert seen_pred_ptrs[n_targets * h] == seen_pred_ptrs[n_targets * h + 1]

    def test_save_and_safe_load(self, tmp_path):
        target, future = _make_data()
        model = LinearRegressionModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"fc0": True, "default_lags": False},
            output_chunk_length=OCL,
        )
        model.fit(target, future_covariates=future)
        pred_before = model.predict(OCL, future_covariates=future)

        path = tmp_path / "stepwise_model.pkl"
        model.save(str(path))
        loaded = LinearRegressionModel.load(str(path), trusted=False)
        pred_after = loaded.predict(OCL, future_covariates=future)
        np.testing.assert_allclose(
            pred_before.values(), pred_after.values(), atol=1e-12
        )

    def test_regression_ensemble_model_stepwise_lag_bounds(self):
        """Finding H4: RegressionEnsembleModel checks effective step-wise extreme lags."""
        target, _ = _make_data(n_target=60, margin=10)
        base_models = [NaiveDrift(), NaiveSeasonal(K=4)]

        bad_reg = LinearRegressionModel(
            lags_future_covariates=[1],
            lags_future_covariates_stepwise=True,
            output_chunk_length=OCL,
        )
        with pytest.raises(ValueError, match=r"0<=lag<=3"):
            RegressionEnsembleModel(
                forecasting_models=base_models,
                regression_train_n_points=20,
                regression_model=bad_reg,
            )

        good_reg = LinearRegressionModel(
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=OCL,
        )
        ensemble = RegressionEnsembleModel(
            forecasting_models=base_models,
            regression_train_n_points=20,
            regression_model=good_reg,
        )
        ensemble.fit(target)
        pred = ensemble.predict(OCL)
        assert len(pred) == OCL
        assert np.all(np.isfinite(pred.values()))

    @pytest.mark.parametrize(
        "forecast_horizon", [2, OCL, OCL + 1, OCL + 3, 2 * OCL + 1]
    )
    @pytest.mark.parametrize("stride", [1, 3])
    @pytest.mark.parametrize("multi_models", [True, False])
    def test_optimized_historical_forecasts_equals_loop(
        self, forecast_horizon, stride, multi_models
    ):
        target, future = _make_data(n_target=80, margin=24, multivariate=True)
        model = LinearRegressionModel(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"fc0": True},
            output_chunk_length=OCL,
            multi_models=multi_models,
        )
        model.fit(target, future_covariates=future)

        hf_opt = model.historical_forecasts(
            series=target,
            future_covariates=future,
            start=0.7,
            forecast_horizon=forecast_horizon,
            stride=stride,
            retrain=False,
            last_points_only=False,
            enable_optimization=True,
        )
        hf_loop = model.historical_forecasts(
            series=target,
            future_covariates=future,
            start=0.7,
            forecast_horizon=forecast_horizon,
            stride=stride,
            retrain=False,
            last_points_only=False,
            enable_optimization=False,
        )
        assert len(hf_opt) == len(hf_loop)
        for ts_opt, ts_loop in zip(hf_opt, hf_loop):
            assert ts_opt.time_index.equals(ts_loop.time_index)
            np.testing.assert_allclose(ts_opt.values(), ts_loop.values(), atol=1e-10)
