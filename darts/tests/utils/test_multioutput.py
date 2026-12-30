from unittest.mock import Mock

import numpy as np
import pytest
from joblib import parallel_backend
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression

from darts.utils.data.tabularization import LaggedFeatures
from darts.utils.data.tabularization.data import _StepwiseColumns
from darts.utils.multioutput import (
    MultiOutputRegressor,
    _horizon_groups,
    _run_per_horizon,
    _split_contiguous,
)


class TestMultiOutputParameterSpecific:
    def test_univariate_target_with_multiple_param_estimators(self):
        mor = MultiOutputRegressor(
            estimator=[LinearRegression(), LinearRegression()],
            n_jobs=1,
        )
        X = np.arange(12, dtype=float).reshape(6, 2)
        y = 3.0 * X[:, 0]
        mor.fit(X, y)
        assert mor.is_parameter_specific
        assert len(mor.estimators_) == 2
        pred = mor.predict(X)
        assert pred.shape == (6, 1, 2)

    def test_multivariate_predict_shape_and_values(self):
        mor = MultiOutputRegressor(
            estimator=[LinearRegression(), LinearRegression(), LinearRegression()],
            n_jobs=1,
        )
        X = np.arange(20, dtype=float).reshape(10, 2)
        y = np.column_stack([X[:, 0] + 1.0, X[:, 0] + 2.0])
        mor.fit(X, y)
        pred = mor.predict(X)
        assert pred.shape == (10, 2, 3)
        # estimators are interleaved: target major, parameter minor
        for t in range(2):
            for q in range(3):
                idx = t * 3 + q
                np.testing.assert_allclose(
                    pred[:, t, q], mor.estimators_[idx].predict(X)
                )

    def test_non_parameter_specific_still_2d(self):
        mor = MultiOutputRegressor(estimator=LinearRegression(), n_jobs=1)
        X = np.arange(12, dtype=float).reshape(6, 2)
        y = np.column_stack([X[:, 0], X[:, 1]])
        mor.fit(X, y)
        assert not mor.is_parameter_specific
        pred = mor.predict(X)
        assert pred.ndim == 2
        assert pred.shape == (6, 2)

    def test_invalid_model(self):
        X = np.arange(12, dtype=float).reshape(6, 2)
        y = np.column_stack([X[:, 0], X[:, 1]])

        mor = MultiOutputRegressor(estimator=Mock(spec=[]))
        with pytest.raises(ValueError, match="implement a fit method"):
            mor.fit(X, y)

        class _EstimatorWithoutPredict(BaseEstimator):
            def fit(self, X, y):
                self.n_features_in_ = X.shape[1]
                return self

        mor = MultiOutputRegressor(estimator=_EstimatorWithoutPredict(), n_jobs=1)
        mor.fit(X, y)
        with pytest.raises(ValueError, match="implement a predict method"):
            mor.predict(X)

    def test_invalid_y1d(self):
        mor = MultiOutputRegressor(estimator=LinearRegression(), n_jobs=1)
        X = np.arange(12, dtype=float).reshape(6, 2)
        y_1d = X[:, 0]
        with pytest.raises(ValueError, match="must have at least two dimensions"):
            mor.fit(X, y_1d)

        # but allowed with parameter-specific models
        mor = MultiOutputRegressor(
            estimator=[LinearRegression(), LinearRegression()], n_jobs=1
        )
        mor.fit(X, y_1d)

    def test_invalid_sample_weight(self):
        mor = MultiOutputRegressor(estimator=LinearRegression(), n_jobs=1)
        X = np.arange(12, dtype=float).reshape(6, 2)
        y = np.column_stack([X[:, 0], X[:, 1]])
        with pytest.raises(
            ValueError, match="`sample_weight` must have the same dimensions as `y`"
        ):
            mor.fit(X, y, sample_weight=y[:, :1])


class TestMultiOutputLaggedFeatures:
    @staticmethod
    def _stepwise_features(n_rows: int = 10, n_horizons: int = 2) -> LaggedFeatures:
        """Features with 2 columns, where column 1 is step-wise: its value for horizon `h` is the base value + h."""
        rng = np.random.default_rng(0)
        base = rng.normal(size=(n_rows, 2))
        windows = base[:, [1]][:, None, :] + np.arange(n_horizons)[None, :, None]
        stepwise = _StepwiseColumns(
            cols=np.array([1]),
            windows=windows,
            positions=np.array([0]),
            components=np.array([0]),
            n_horizons=n_horizons,
        )
        return LaggedFeatures(base, stepwise)

    # with 3 jobs, a chunk contains the outputs of both horizons
    @pytest.mark.parametrize("n_jobs", [1, 2, 3])
    @pytest.mark.parametrize("n_params", [1, 2])
    def test_estimators_use_features_of_their_horizon(self, n_jobs, n_params):
        n_horizons, n_targets = 2, 2
        X = self._stepwise_features(n_horizons=n_horizons)
        # outputs are ordered horizon first, then target component
        y = np.column_stack([
            X.horizon(h)[:, 1] * (c + 1)
            for h in range(n_horizons)
            for c in range(n_targets)
        ])
        estimator = (
            LinearRegression()
            if n_params == 1
            else [LinearRegression() for _ in range(n_params)]
        )
        mor = MultiOutputRegressor(estimator=estimator, n_jobs=n_jobs)
        mor.fit(X, y)
        assert len(mor.estimators_) == n_horizons * n_targets * n_params

        pred = mor.predict(X)
        if n_params == 1:
            assert pred.shape == y.shape
            np.testing.assert_allclose(pred, y, atol=1e-10)
        else:
            assert pred.shape == y.shape + (n_params,)
            np.testing.assert_allclose(pred, np.repeat(y[..., None], n_params, -1))

        # the estimator of each output reads the features of its own horizon
        for i, estimator in enumerate(mor.estimators_):
            h = i // (n_targets * n_params)
            np.testing.assert_allclose(
                estimator.predict(X.horizon(h)),
                y[:, i // n_params],
                atol=1e-10,
            )

    def test_plain_features_equal_to_array(self):
        X = self._stepwise_features().horizon(0)
        y = np.column_stack([X[:, 0], X[:, 1]])
        mor_array = MultiOutputRegressor(estimator=LinearRegression(), n_jobs=1)
        mor_features = MultiOutputRegressor(estimator=LinearRegression(), n_jobs=1)
        mor_array.fit(X, y)
        mor_features.fit(LaggedFeatures(X), y)
        np.testing.assert_array_equal(
            mor_array.predict(X), mor_features.predict(LaggedFeatures(X))
        )

    def test_horizon_groups(self):
        # without step-wise features, all outputs form a single group
        assert _horizon_groups(3, 1) == [(0, range(0, 3))]
        # with step-wise features, the outputs are grouped by horizon
        assert _horizon_groups(6, 3) == [
            (0, range(0, 2)),
            (1, range(2, 4)),
            (2, range(4, 6)),
        ]
        with pytest.raises(ValueError, match="must be divisible"):
            _horizon_groups(5, 2)

    def test_split_contiguous(self):
        items = list(range(8))
        assert _split_contiguous(items, 1) == [items]
        assert _split_contiguous(items, 3) == [[0, 1, 2], [3, 4, 5], [6, 7]]
        assert _split_contiguous(items, 8) == [[i] for i in items]

    @pytest.mark.parametrize(
        "stepwise,n_jobs,n_horizon_calls",
        [
            # without step-wise features, each output gets the (zero-copy) base features
            (False, 1, 8),
            (False, 3, 8),
            # with step-wise features, each chunk materializes the features of each of its horizons once:
            # one chunk with both horizons -> 2; chunks [0, 0, 0], [0, 1, 1], [1, 1] -> 4
            (True, 1, 2),
            (True, 3, 4),
        ],
    )
    def test_run_per_horizon(self, monkeypatch, stepwise, n_jobs, n_horizon_calls):
        X = self._stepwise_features(n_horizons=2)
        if not stepwise:
            X = LaggedFeatures(X.base)
        calls = []
        horizon = LaggedFeatures.horizon

        def counting_horizon(self, h):
            calls.append(h)
            return horizon(self, h)

        monkeypatch.setattr(LaggedFeatures, "horizon", counting_horizon)
        items = list(range(8))
        # threads, so that the calls are counted
        with parallel_backend("threading"):
            results = _run_per_horizon(
                lambda X_h, i: (i, X_h[0, 1]), X, items, n_jobs=n_jobs
            )
        assert len(calls) == n_horizon_calls
        # results are in the order of the outputs, each computed on the features of its horizon
        n_per_horizon = len(items) // X.n_horizons
        assert results == [(i, X.horizon(i // n_per_horizon)[0, 1]) for i in items]
