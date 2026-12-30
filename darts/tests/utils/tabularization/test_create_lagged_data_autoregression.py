import numpy as np
import pandas as pd
import pytest

from darts import TimeSeries
from darts.utils.data.tabularization import LaggedFeatures, Tabularizer
from darts.utils.data.tabularization.tabularization import (
    _create_lagged_data_autoregression,
)


class TestCreateLaggedDataAutoregression:
    @pytest.mark.parametrize("multi_models,shift", [(True, 0), (False, 1)])
    def test_autoregression_returns_the_feature_array(self, multi_models, shift):
        n = 12
        values = np.arange(n, dtype=float).reshape(n, 1)
        target = TimeSeries.from_values(values)
        tabularizer = Tabularizer(
            lags=3, output_chunk_length=2, multi_models=multi_models
        )
        tabularizer.fit(series=target)

        actual = _create_lagged_data_autoregression(
            series=[target],
            t_pred=0,
            last_step_shift=0,
            series_matrix=values.reshape(1, n, 1),
            covariate_matrices={},
            tabularizer=tabularizer,
            num_samples=1,
        )

        expected = np.array([[values[lag - shift, 0] for lag in [-3, -2, -1]]])
        assert isinstance(actual, LaggedFeatures)
        assert not actual.has_stepwise
        np.testing.assert_array_equal(actual.base, expected)

    def test_autoregression_component_specific_lags(self):
        n = 12
        values = np.stack([np.arange(n), np.arange(n) * 10], axis=1)
        target = TimeSeries.from_values(values, columns=["a", "b"])
        tabularizer = Tabularizer(
            lags={"a": [-3, -1], "b": [-2]}, output_chunk_length=2
        )
        tabularizer.fit(series=target)

        actual = _create_lagged_data_autoregression(
            series=[target],
            t_pred=0,
            last_step_shift=0,
            series_matrix=values.reshape(1, n, 2),
            covariate_matrices={},
            tabularizer=tabularizer,
            num_samples=1,
        )

        # target columns are reordered lag-major, then component: a[-3], b[-2], a[-1]
        expected = np.array([
            [
                values[-3, 0],
                values[-2, 1],
                values[-1, 0],
            ]
        ])
        np.testing.assert_array_equal(actual.base, expected)

    def test_autoregression_adds_static_covariates(self):
        n = 48
        target = TimeSeries.from_values(
            np.stack([np.arange(n), np.arange(n) * 2], axis=1),
            columns=["a", "b"],
            static_covariates=pd.DataFrame({"state": [0, 1]}, index=["a", "b"]),
        )
        tabularizer = Tabularizer(
            lags=3, output_chunk_length=2, use_static_covariates=True
        )
        tabularizer.fit(series=target)

        actual = _create_lagged_data_autoregression(
            series=[target],
            t_pred=0,
            last_step_shift=0,
            series_matrix=target.values(copy=False).reshape(1, len(target), -1),
            covariate_matrices={},
            tabularizer=tabularizer,
            num_samples=1,
        )

        assert actual.base.shape == (1, 2 * 3 + 2)
        np.testing.assert_array_equal(actual.base[:, -2], np.zeros(1))
        np.testing.assert_array_equal(actual.base[:, -1], np.ones(1))
