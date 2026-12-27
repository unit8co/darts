import numpy as np
import pandas as pd
import pytest

from darts import TimeSeries
from darts.utils.data.tabularization import (
    LaggedFeatures,
    LaggedInferenceData,
    LaggedTrainingData,
    Tabularizer,
)
from darts.utils.data.tabularization.data import _StepwiseColumns
from darts.utils.data.tabularization.tabularization import (
    _create_lagged_data_autoregression,
    _get_lagged_indices,
    _StepwiseIndices,
)
from darts.utils.data.tabularization.utils import FUTURE_COV, PAST_COV, TARGET


def _make_series(
    length: int = 30,
    n_target: int = 1,
    n_past: int = 1,
    n_future: int = 2,
    n_samples: int = 1,
    freq: str = "D",
    start: str = "2024-01-01",
    offset: float = 0.0,
    with_static: bool = False,
):
    idx = pd.date_range(start=start, periods=length, freq=freq)

    def _vals(n_comp: int, base: float) -> np.ndarray:
        t = np.arange(length, dtype=float)[:, None, None]
        c = np.arange(n_comp, dtype=float)[None, :, None] * 100.0
        s = np.arange(n_samples, dtype=float)[None, None, :] * 1000.0
        return base + offset + t + c + s

    target = TimeSeries.from_times_and_values(
        idx,
        _vals(n_target, 0.0),
        columns=[f"t{i}" for i in range(n_target)],
    )
    if with_static:
        static_df = pd.DataFrame(
            {"s0": [10.0 + i for i in range(n_target)]},
            index=target.components,
        )
        target = target.with_static_covariates(static_df)
    past = TimeSeries.from_times_and_values(
        idx,
        _vals(n_past, 10000.0),
        columns=[f"p{i}" for i in range(n_past)],
    )
    future = TimeSeries.from_times_and_values(
        idx,
        _vals(n_future, 20000.0),
        columns=[f"f{i}" for i in range(n_future)],
    )
    return target, past, future


def _reference_horizon_X(
    target,
    past,
    future,
    *,
    lags,
    lags_past_covariates,
    future_lags_per_comp: dict[str, list[int]],
    stepwise_flags: dict[str, bool],
    horizon: int,
    output_chunk_length: int,
    output_chunk_shift: int = 0,
    use_static_covariates: bool = False,
    is_training: bool = True,
    stride: int = 1,
    max_samples_per_ts: int | None = None,
    concatenate: bool = True,
    target_times=None,
):
    """Build a reference non-stepwise feature matrix for a single horizon ``h``."""
    shifted_future = {
        comp: [lag + (horizon if stepwise_flags[comp] else 0) for lag in comp_lags]
        for comp, comp_lags in future_lags_per_comp.items()
    }
    tab = Tabularizer(
        lags=lags,
        lags_past_covariates=lags_past_covariates,
        lags_future_covariates=shifted_future,
        output_chunk_length=output_chunk_length,
        output_chunk_shift=output_chunk_shift,
        use_static_covariates=use_static_covariates,
    ).fit(target, past_covariates=past, future_covariates=future)
    data = tab.create_lagged_data(
        target,
        past_covariates=past,
        future_covariates=future,
        is_training=is_training,
        stride=stride,
        max_samples_per_ts=max_samples_per_ts,
        concatenate=concatenate,
    )
    if target_times is None:
        return data.X, data.times
    # Align rows to `target_times` (horizon < ocl - 1 can produce extra trailing rows in non-stepwise)
    if concatenate:
        all_times = pd.Index(np.concatenate([t.values for t in data.times]))
        wanted = pd.Index(np.concatenate([t.values for t in target_times]))
        mask = all_times.isin(wanted)
        return data.X[mask], target_times
    aligned = []
    for X_i, t_i, wanted_i in zip(data.X, data.times, target_times):
        aligned.append(X_i[t_i.isin(wanted_i)])
    return aligned, target_times


class TestStepwiseTabularization:
    @pytest.mark.parametrize(
        "lags_fc,stepwise,per_comp,flags",
        [
            (
                [-1, 0],
                True,
                {"f0": [-1, 0], "f1": [-1, 0]},
                {"f0": True, "f1": True},
            ),
            (
                [-1, 0],
                {"f0": True},
                {"f0": [-1, 0], "f1": [-1, 0]},
                {"f0": True, "f1": False},
            ),
            (
                {"f0": [-1, 0], "f1": [0, 1]},
                True,
                {"f0": [-1, 0], "f1": [0, 1]},
                {"f0": True, "f1": True},
            ),
            (
                {"f0": [-1, 0], "f1": [0, 1]},
                {"f0": True, "f1": False},
                {"f0": [-1, 0], "f1": [0, 1]},
                {"f0": True, "f1": False},
            ),
        ],
    )
    @pytest.mark.parametrize("is_training", [True, False])
    def test_stepwise_horizons_match_shifted_reference(
        self, lags_fc, stepwise, per_comp, flags, is_training
    ):
        target, past, future = _make_series(length=30, n_samples=1, with_static=True)
        ocl = 4
        tab = Tabularizer(
            lags=[-2, -1],
            lags_past_covariates=[-1],
            lags_future_covariates=lags_fc,
            lags_future_covariates_stepwise=stepwise,
            output_chunk_length=ocl,
            use_static_covariates=True,
        ).fit(target, past_covariates=past, future_covariates=future)

        data = tab.create_lagged_data(
            target,
            past_covariates=past,
            future_covariates=future,
            is_training=is_training,
        )
        assert isinstance(
            data, LaggedTrainingData if is_training else LaggedInferenceData
        )
        assert data.has_stepwise
        # Accessing .X directly is guarded to avoid silently training every horizon on step 0
        with pytest.raises(ValueError, match="Use `get_features\\(horizon\\)`"):
            _ = data.X
        # repr() does not touch .X and stays safe
        assert "LaggedFeatures" in repr(data)

        X_0 = data.get_features(0)
        assert X_0 is data.features.base
        sw_cols = data.features.stepwise.cols
        np.testing.assert_array_equal(data.features.stepwise.values(0), X_0[:, sw_cols])

        for h in range(ocl):
            X_h = data.get_features(h)
            ref_X, _ = _reference_horizon_X(
                target,
                past,
                future,
                lags=[-2, -1],
                lags_past_covariates=[-1],
                future_lags_per_comp=per_comp,
                stepwise_flags=flags,
                horizon=h,
                output_chunk_length=ocl,
                use_static_covariates=True,
                is_training=is_training,
                target_times=data.times,
            )
            if all(flags.values()) or h == 0:
                np.testing.assert_array_equal(X_h, ref_X)
            else:
                assert X_h.shape == ref_X.shape
                non_sw = np.setdiff1d(np.arange(X_h.shape[1]), sw_cols)
                np.testing.assert_array_equal(X_h[:, non_sw], X_0[:, non_sw])
                np.testing.assert_array_equal(
                    X_h[:, sw_cols],
                    X_0[:, sw_cols] + h,
                )

    @pytest.mark.parametrize("output_chunk_shift", [0, 2])
    @pytest.mark.parametrize("stride", [1, 3])
    @pytest.mark.parametrize("max_samples_per_ts", [None, 5])
    def test_shift_stride_and_max_samples(
        self, output_chunk_shift, stride, max_samples_per_ts
    ):
        target, _, future = _make_series(length=40)
        ocl = 3
        tab = Tabularizer(
            lags=2,
            lags_future_covariates={"f0": [0], "f1": [-1]},
            lags_future_covariates_stepwise={"f0": True},
            output_chunk_length=ocl,
            output_chunk_shift=output_chunk_shift,
        ).fit(target, future_covariates=future)

        data = tab.create_lagged_data(
            target,
            future_covariates=future,
            stride=stride,
            max_samples_per_ts=max_samples_per_ts,
        )
        assert data.has_stepwise
        X_0 = data.get_features(0)
        sw_cols = data.features.stepwise.cols
        for h in range(ocl):
            X_h = data.get_features(h)
            np.testing.assert_array_equal(X_h[:, sw_cols], X_0[:, sw_cols] + h)
            non_sw = np.setdiff1d(np.arange(X_h.shape[1]), sw_cols)
            np.testing.assert_array_equal(X_h[:, non_sw], X_0[:, non_sw])

    @pytest.mark.parametrize("concatenate", [True, False])
    def test_multiple_series_concatenate_and_sequence(self, concatenate):
        t0, _, f0 = _make_series(length=25, offset=0.0)
        t1, _, f1 = _make_series(length=28, offset=500.0)
        ocl = 3
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"f0": True},
            output_chunk_length=ocl,
        ).fit([t0, t1], future_covariates=[f0, f1])

        data = tab.create_lagged_data(
            [t0, t1],
            future_covariates=[f0, f1],
            concatenate=concatenate,
        )
        assert data.has_stepwise
        X_0 = data.get_features(0)

        if concatenate:
            assert isinstance(data.features, LaggedFeatures)
            # zero-copy for horizon 0
            assert X_0 is data.features.base
            sw_cols = data.features.stepwise.cols
            # one window (rows, window length = 1 lag + ocl - 1, step-wise components, samples)
            assert data.features.stepwise.windows.shape == (X_0.shape[0], ocl, 1, 1)
            for h in range(ocl):
                X_h = data.get_features(h)
                np.testing.assert_array_equal(X_h[:, sw_cols], X_0[:, sw_cols] + h)
        else:
            assert isinstance(X_0, list)
            assert len(X_0) == 2
            assert len(data.features) == 2
            for X_0_i, features_i in zip(X_0, data.features):
                assert X_0_i is features_i.base
            sw_cols = data.features[0].stepwise.cols
            for h in range(ocl):
                X_h_list = data.get_features(h)
                assert len(X_h_list) == 2
                for X_h_i, X_0_i in zip(X_h_list, X_0):
                    np.testing.assert_array_equal(
                        X_h_i[:, sw_cols],
                        X_0_i[:, sw_cols] + h,
                    )

    def test_last_step_strategy_has_no_stepwise_metadata(self):
        target, _, future = _make_series(length=25)
        ocl = 4
        tab_sw = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"f0": True},
            output_chunk_length=ocl,
            multi_models=False,
        ).fit(target, future_covariates=future)
        tab_ref = Tabularizer(
            lags=2,
            lags_future_covariates={"f0": [ocl - 1], "f1": [0]},
            output_chunk_length=ocl,
            multi_models=False,
        ).fit(target, future_covariates=future)

        data_sw = tab_sw.create_lagged_data(target, future_covariates=future)
        data_ref = tab_ref.create_lagged_data(target, future_covariates=future)

        assert not data_sw.has_stepwise
        assert data_sw.features.stepwise is None
        assert data_sw.features.n_horizons == 1
        assert data_sw.get_features(0) is data_sw.X
        assert data_sw.get_features(2) is data_sw.X
        np.testing.assert_array_equal(data_sw.X, data_ref.X)
        np.testing.assert_array_equal(data_sw.y, data_ref.y)

    def test_errors_moving_window_freq_and_short_series(self):
        target, _, future = _make_series(length=25)
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=4,
        ).fit(target, future_covariates=future)

        with pytest.raises(ValueError, match="use_moving_windows=False"):
            tab.create_lagged_data(
                target, future_covariates=future, use_moving_windows=False
            )

        _, _, future_hourly = _make_series(length=48, freq="h")
        with pytest.raises(ValueError, match="same frequency"):
            tab.create_lagged_data(target, future_covariates=future_hourly)

        # Future covariates too short to cover 1 lag per horizon (=4) and after the end of first target input chunk (=2)
        with pytest.raises(ValueError, match="future_covariates"):
            tab.create_lagged_data(target, future_covariates=future[2:5])

        # long enough works
        res1 = tab.create_lagged_data(target, future_covariates=future[:6])
        res2 = tab.create_lagged_data(target, future_covariates=future[2:6])
        for h in range(tab.output_chunk_length):
            np.testing.assert_array_equal(res1.get_features(h), res2.get_features(h))

    def test_empty_feature_times_reported_as_non_overlapping(self):
        target, _, future = _make_series(length=20)
        late_future = _make_series(length=20, start="2025-01-01")[2]
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=4,
        ).fit(target, future_covariates=future)

        with pytest.raises(ValueError, match="do not share any common times"):
            tab.create_lagged_data(target, future_covariates=late_future)

    def test_stochastic_series(self):
        target, _, future = _make_series(length=25, n_samples=3, with_static=False)
        ocl = 3
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"f0": True},
            output_chunk_length=ocl,
        ).fit(target, future_covariates=future)
        data = tab.create_lagged_data(target, future_covariates=future)
        X_0 = data.get_features(0)
        assert X_0.shape[-1] == 3
        assert data.features.stepwise.windows.shape == (X_0.shape[0], ocl, 1, 3)
        sw_cols = data.features.stepwise.cols
        for h in range(ocl):
            X_h = data.get_features(h)
            np.testing.assert_array_equal(X_h[:, sw_cols], X_0[:, sw_cols] + h)
        # single samples
        features_1 = data.features.take_sample(1)
        for h in range(ocl):
            np.testing.assert_array_equal(
                features_1.horizon(h), data.get_features(h)[:, :, 1]
            )

    def test_get_features_horizon_validation(self):
        target, _, future = _make_series(length=20)
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise=True,
            output_chunk_length=3,
        ).fit(target, future_covariates=future)
        data = tab.create_lagged_data(target, future_covariates=future)

        assert data.get_features(0) is not data.get_features(1)
        assert data.get_features(1) is not data.get_features(2)
        for bad in (-1, 3, True, 1.5):
            with pytest.raises(ValueError, match="`horizon` must be"):
                data.get_features(bad)

        # Non-stepwise features are identical for all horizons, but negative/invalid horizons are rejected
        tab_plain = Tabularizer(
            lags=2, lags_future_covariates=[0], output_chunk_length=3
        ).fit(target, future_covariates=future)
        data_plain = tab_plain.create_lagged_data(target, future_covariates=future)
        assert data_plain.get_features(0) is data_plain.X
        assert data_plain.get_features(2) is data_plain.X
        for bad in (-1, True, 1.5):
            with pytest.raises(ValueError, match="`horizon` must be"):
                data_plain.get_features(bad)

    def test_get_lagged_indices_stepwise(self):
        target, _, future = _make_series(length=20, n_future=3)
        tab = Tabularizer(
            lags=2,
            lags_future_covariates={"f0": [-1, 2], "f1": [0], "f2": [1, 3]},
            lags_future_covariates_stepwise={"f0": True, "f2": True},
            output_chunk_length=3,
        ).fit(target, future_covariates=future)

        def assert_eq(obj, exp):
            if isinstance(obj, np.ndarray):
                np.testing.assert_array_equal(obj, exp)
            elif isinstance(obj, list):
                for idx in range(len(obj)):
                    np.testing.assert_array_equal(obj[idx], exp[idx])
            elif obj is None:
                assert exp is None

        indices = _get_lagged_indices(tab)
        expected = [
            np.array([-2, -1]),
            None,
            [np.array([-1, 2]), np.array([0]), np.array([1, 3])],
        ]
        for idx in range(len(indices.extract)):
            assert_eq(indices.extract[idx], expected[idx])

        # future features in order: f0_-1 | f1_0 | f2_1 | f0_2 | f2_3
        stepwise = indices.stepwise
        assert isinstance(stepwise, _StepwiseIndices)
        np.testing.assert_array_equal(stepwise.components, [0, 2])
        np.testing.assert_array_equal(stepwise.cols, [0, 2, 3, 4])
        np.testing.assert_array_equal(stepwise.column_components, [0, 1, 0, 1])
        # window covers lags -1 to 3 + (ocl - 1)
        assert stepwise.window == (-1, 5)
        np.testing.assert_array_equal(stepwise.positions, [0, 2, 3, 4])
        assert stepwise.n_horizons == 3

        # without step-wise lags
        tab_plain = Tabularizer(
            lags=2, lags_future_covariates=[0], output_chunk_length=3
        ).fit(target, future_covariates=future)
        assert _get_lagged_indices(tab_plain).stepwise is None

    @pytest.mark.parametrize(
        "lags_fc,stepwise",
        [
            # component-specific lags
            ({"f0": [-1, 0], "f1": [0]}, {"f0": True}),
            # shared lags, step-wise for all components
            ([-1, 0], True),
            # shared lags, step-wise for some components (component-specific with `multi_models=False`)
            ([-1, 0], {"f0": True}),
        ],
    )
    @pytest.mark.parametrize("multi_models", [True, False])
    # one prediction step, two full steps, and a last step that steps back to end at `n`
    @pytest.mark.parametrize("n", [4, 8, 9])
    def test_autoregression_matches_inference_tabularization(
        self, lags_fc, stepwise, multi_models, n
    ):
        """At each step `t_pred` of the auto-regressive prediction loop of `SKLearnModel.predict()`, the features
        equal the last features of the inference tabularization of the target extended by `t_pred` steps (with the
        true target values instead of predictions).

        With `multi_models=False`, the single estimator predicts the last output chunk step, so the target is extended
        only by `t_pred - (ocl - 1)` steps.
        """
        target, past, future = _make_series(length=40, with_static=True)
        ocl, n_known = 4, 15
        tab = Tabularizer(
            lags=2,
            lags_past_covariates=[-1],
            lags_future_covariates=lags_fc,
            lags_future_covariates_stepwise=stepwise,
            output_chunk_length=ocl,
            multi_models=multi_models,
            use_static_covariates=True,
        ).fit(target, past_covariates=past, future_covariates=future)
        # with `multi_models=False`, the step-wise offset is part of the (single horizon) base features
        assert tab.has_stepwise_future_lags == multi_models

        # inputs as built by `SKLearnModel.predict()`
        shift, step = tab.strategy.feature_lag_offset, tab.strategy.pred_dim
        target_values = target.values(copy=False)
        min_target_lag, _ = tab.extreme_lags(TARGET)
        end_time = target[:n_known].end_time()
        covariate_matrices = {}
        for cov_type, cov in [(PAST_COV, past), (FUTURE_COV, future)]:
            min_lag, max_lag = tab.extreme_lags(cov_type)
            n_steps = max_lag - min_lag + 1 + max(0, n - ocl) + shift
            start = end_time + (min_lag + 1 - shift) * target.freq
            end = start + (n_steps - 1) * target.freq
            covariate_matrices[cov_type] = cov.slice(start, end).values(copy=False)[
                None
            ]

        last_step_shift = 0
        for i, t_pred in enumerate(range(0, n, step)):
            if 0 < n - t_pred < step and t_pred > 0:
                last_step_shift = t_pred - (n - step)
                t_pred = n - step
            # the known target, extended with the (full) output chunks of the previous steps
            series_matrix = target_values[
                n_known + min_target_lag - shift : n_known + i * step
            ]
            ar_X = _create_lagged_data_autoregression(
                series=[target[:n_known]],
                t_pred=t_pred,
                last_step_shift=last_step_shift,
                series_matrix=series_matrix[None],
                covariate_matrices=covariate_matrices,
                tabularizer=tab,
                num_samples=1,
            )
            inf_data = tab.create_lagged_data(
                target[: n_known + t_pred - shift],
                past_covariates=past,
                future_covariates=future,
                is_training=False,
            )
            assert isinstance(ar_X, LaggedFeatures)
            assert ar_X.has_stepwise == multi_models
            assert ar_X.n_horizons == (ocl if multi_models else 1)
            for h in range(ar_X.n_horizons):
                np.testing.assert_array_equal(
                    ar_X.horizon(h), inf_data.get_features(h)[-1:, :, 0]
                )


class TestLaggedFeatures:
    @staticmethod
    def _features(n_samples: int | None = None):
        """Features with 4 rows, 3 columns, where column 1 is step-wise with 3 horizons: its value for horizon `h`
        is the base value + 10 * h."""
        base = np.arange(12, dtype=float).reshape(4, 3)
        # windows (rows, window length, components)
        windows = base[:, [1]][:, None, :] + 10.0 * np.arange(3)[None, :, None]
        if n_samples is not None:
            base = np.stack([base + 100 * i for i in range(n_samples)], axis=-1)
            windows = np.stack([windows + 100 * i for i in range(n_samples)], axis=-1)
        stepwise = _StepwiseColumns(
            cols=np.array([1]),
            windows=windows,
            positions=np.array([0]),
            components=np.array([0]),
            n_horizons=3,
        )
        return LaggedFeatures(base, stepwise)

    def test_horizon(self):
        features = self._features()
        base = features.base
        assert len(features) == 4
        assert features.n_horizons == 3
        assert features.has_stepwise
        assert features.horizon(0) is base
        for h in range(3):
            X_h = features.horizon(h)
            np.testing.assert_array_equal(X_h[:, 1], base[:, 1] + 10.0 * h)
            np.testing.assert_array_equal(X_h[:, [0, 2]], base[:, [0, 2]])
        # the base features are not modified
        np.testing.assert_array_equal(base, np.arange(12).reshape(4, 3))

        for bad in (-1, 3, True, 1.5):
            with pytest.raises(ValueError, match="`horizon` must be"):
                features.horizon(bad)

        plain = LaggedFeatures(base)
        assert plain.n_horizons == 1
        assert not plain.has_stepwise
        assert plain.horizon(0) is base
        assert plain.horizon(5) is base

    def test_rows_repeat_and_set_columns(self):
        features = self._features()
        base = features.base.copy()

        rows = features.rows(slice(1, 3))
        assert len(rows) == 2
        np.testing.assert_array_equal(rows.horizon(1)[:, 1], base[1:3, 1] + 10.0)

        repeated = rows.repeat(2)
        assert len(repeated) == 4
        np.testing.assert_array_equal(
            repeated.horizon(2)[:, 1], np.repeat(base[1:3, 1] + 20.0, 2)
        )

        repeated.set_columns([0], np.full((4, 1), -1.0))
        for h in range(3):
            np.testing.assert_array_equal(repeated.horizon(h)[:, 0], -1.0)
        # the original features are not modified
        np.testing.assert_array_equal(features.base, base)

    def test_take_sample(self):
        features = self._features(n_samples=2)
        for sample in range(2):
            features_s = features.take_sample(sample)
            for h in range(3):
                np.testing.assert_array_equal(
                    features_s.horizon(h), features.horizon(h)[:, :, sample]
                )

    def test_formatted(self):
        features = self._features()
        n_calls = 0

        def format_fn(arr):
            nonlocal n_calls
            n_calls += 1
            return arr * 2.0

        # step-wise: formatted lazily for each horizon
        formatted = features.formatted(format_fn)
        assert n_calls == 0
        np.testing.assert_array_equal(formatted.horizon(1), features.horizon(1) * 2.0)
        assert n_calls == 1

        # non-step-wise: formatted once immediately
        plain = LaggedFeatures(features.base).formatted(format_fn)
        assert n_calls == 2

        np.testing.assert_array_equal(plain.horizon(0), features.base * 2.0)
        assert plain.horizon(1) is plain.horizon(0)
        assert n_calls == 2

    def test_column_values(self):
        features = self._features()
        values = features.column_values([0, 1])
        assert values.shape == (3, 4, 2)
        for h in range(3):
            np.testing.assert_array_equal(values[h], features.horizon(h)[:, [0, 1]])

        plain = LaggedFeatures(features.base)
        np.testing.assert_array_equal(
            plain.column_values([2]), features.base[None, :, [2]]
        )

    def test_concatenate(self):
        f0, f1 = self._features(), self._features()
        f1 = f1.rows(slice(2, 4))
        concatenated = LaggedFeatures.concatenate([f0, f1])
        assert len(concatenated) == 6
        for h in range(3):
            np.testing.assert_array_equal(
                concatenated.horizon(h),
                np.concatenate([f0.horizon(h), f1.horizon(h)]),
            )
