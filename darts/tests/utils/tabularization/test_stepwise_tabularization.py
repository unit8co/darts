import numpy as np
import pandas as pd
import pytest

from darts import TimeSeries
from darts.utils.data.tabularization import (
    LaggedInferenceData,
    LaggedTrainingData,
    Tabularizer,
)
from darts.utils.data.tabularization.data import _StepwiseFeatureMatrix
from darts.utils.data.tabularization.tabularization import (
    _create_lagged_data_autoregression,
    _get_lagged_indices,
)
from darts.utils.data.tabularization.utils import FUTURE_COV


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
        assert "has_stepwise=True" in repr(data)

        X_0 = data.get_features(0)
        assert X_0 is data._X
        np.testing.assert_array_equal(
            data._stepwise_values[0], X_0[:, data._stepwise_cols]
        )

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
                non_sw = np.setdiff1d(np.arange(X_h.shape[1]), data._stepwise_cols)
                np.testing.assert_array_equal(X_h[:, non_sw], X_0[:, non_sw])
                np.testing.assert_array_equal(
                    X_h[:, data._stepwise_cols],
                    X_0[:, data._stepwise_cols] + h,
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
        for h in range(ocl):
            X_h = data.get_features(h)
            np.testing.assert_array_equal(
                X_h[:, data._stepwise_cols], X_0[:, data._stepwise_cols] + h
            )
            non_sw = np.setdiff1d(np.arange(X_h.shape[1]), data._stepwise_cols)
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
        # Preserves zero-copy identity for both concatenate=True and concatenate=False
        assert X_0 is data._X

        if concatenate:
            assert isinstance(X_0, np.ndarray)
            assert isinstance(data._stepwise_values, np.ndarray)
            assert data._stepwise_values.shape == (
                ocl,
                X_0.shape[0],
                len(data._stepwise_cols),
                1,
            )
            for h in range(ocl):
                X_h = data.get_features(h)
                np.testing.assert_array_equal(
                    X_h[:, data._stepwise_cols], X_0[:, data._stepwise_cols] + h
                )
        else:
            assert isinstance(X_0, list)
            assert isinstance(data._stepwise_values, list)
            assert len(X_0) == 2
            assert len(data._stepwise_values) == 2
            for h in range(ocl):
                X_h_list = data.get_features(h)
                assert len(X_h_list) == 2
                for X_h_i, X_0_i in zip(X_h_list, X_0):
                    np.testing.assert_array_equal(
                        X_h_i[:, data._stepwise_cols],
                        X_0_i[:, data._stepwise_cols] + h,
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
        assert data_sw._stepwise_values is None
        assert data_sw._stepwise_cols is None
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

        # Future covariates too short to cover max_lag(0) + ocl - 1 = 3 -> needs min_len = 4
        short_future = future[:3]
        with pytest.raises(ValueError, match="future_covariates"):
            tab.create_lagged_data(target, future_covariates=short_future)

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
        assert data._stepwise_values.shape == (ocl, X_0.shape[0], 1, 3)
        for h in range(ocl):
            X_h = data.get_features(h)
            np.testing.assert_array_equal(
                X_h[:, data._stepwise_cols], X_0[:, data._stepwise_cols] + h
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

        for bad in (-1, 3, True, 1.5):
            with pytest.raises(IndexError):
                data.get_features(bad)

        # Non-stepwise also rejects negative/invalid horizons
        tab_plain = Tabularizer(
            lags=2, lags_future_covariates=[0], output_chunk_length=3
        ).fit(target, future_covariates=future)
        data_plain = tab_plain.create_lagged_data(target, future_covariates=future)
        assert data_plain.get_features(0) is data_plain.X
        with pytest.raises(IndexError):
            data_plain.get_features(-1)

    def test_get_lagged_indices_is_cached_and_invalidated_on_fit(self):
        target, _, future = _make_series(length=20)
        tab = Tabularizer(
            lags=2,
            lags_future_covariates=[0],
            lags_future_covariates_stepwise={"f0": True},
            output_chunk_length=3,
        ).fit(target, future_covariates=future)

        first = _get_lagged_indices(tab)
        second = _get_lagged_indices(tab)
        assert first is second

        tab.fit(target, future_covariates=future)
        assert tab._lagged_indices is None
        third = _get_lagged_indices(tab)
        assert third is not first

    def test_autoregression_matches_inference_tabularization(self):
        target, past, future = _make_series(length=25, with_static=True)
        ocl = 4
        tab = Tabularizer(
            lags=2,
            lags_past_covariates=[-1],
            lags_future_covariates={"f0": [-1, 0], "f1": [0]},
            lags_future_covariates_stepwise={"f0": True},
            output_chunk_length=ocl,
            use_static_covariates=True,
        ).fit(target[:15], past_covariates=past, future_covariates=future)

        # Inference tabularization for forecasting right after target[:15]
        inf_data = tab.create_lagged_data(
            target[:15],
            past_covariates=past,
            future_covariates=future,
            is_training=False,
        )
        # Autoregression input matrices for t_pred = 0 right after target[:15]
        tgt_slice = target[:15].values(copy=False)[-2:, :]
        past_slice = past.slice(target[:15].end_time(), target[:15].end_time()).values(
            copy=False
        )
        min_fc, max_fc = tab.extreme_lags(FUTURE_COV)
        fc_start = target[:15].end_time() + (min_fc + 1) * target.freq
        fc_end = target[:15].end_time() + (max_fc + 1) * target.freq
        fc_slice = future.slice(fc_start, fc_end).values(copy=False)

        ar_X = _create_lagged_data_autoregression(
            series=[target[:15]],
            t_pred=0,
            last_step_shift=0,
            series_matrix=tgt_slice[None, :, :],
            covariate_matrices={
                "past": past_slice[None, :, :],
                FUTURE_COV: fc_slice[None, :, :],
            },
            tabularizer=tab,
            num_samples=1,
        )
        assert isinstance(ar_X, _StepwiseFeatureMatrix)
        for h in range(ocl):
            np.testing.assert_array_equal(
                ar_X.horizon(h), inf_data.get_features(h)[-1:, :, 0]
            )

    def test_stepwise_feature_matrix_operations(self):
        base = np.arange(12, dtype=float).reshape(4, 3)
        sw_vals = np.stack([base[:, [1]], base[:, [1]] + 10.0, base[:, [1]] + 20.0])
        sw_cols = np.array([1])
        mat = _StepwiseFeatureMatrix(base, sw_vals, sw_cols)

        assert mat.shape == (4, 3)
        assert mat.ndim == 2
        assert len(mat) == 4
        assert mat.n_horizons == 3
        assert mat.horizon(0) is base
        np.testing.assert_array_equal(mat.horizon(2)[:, 1], base[:, 1] + 20.0)

        sliced = mat[1:3]
        assert sliced.shape == (2, 3)
        np.testing.assert_array_equal(sliced.horizon(1)[:, 1], base[1:3, 1] + 10.0)

        repeated = sliced.repeat(2, axis=0)
        assert repeated.shape == (4, 3)
        np.testing.assert_array_equal(
            repeated.horizon(1)[:, 1], np.repeat(base[1:3, 1] + 10.0, 2)
        )

        with pytest.raises(ValueError, match="axis=0"):
            mat.repeat(2, axis=1)

        formatted = mat.with_format_fn(lambda arr: arr * 2.0)
        np.testing.assert_array_equal(formatted.horizon(1), mat.horizon(1) * 2.0)
