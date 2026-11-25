"""Tests for :class:`~darts.utils.data.tabularization.LaggedData`."""

import numpy as np

from darts.utils.data.tabularization import LaggedData, create_lagged_training_data
from darts.utils.data.tabularization.forecast_config import ForecastConfig
from darts.utils.timeseries_generation import linear_timeseries


class TestLaggedData:
    def test_container_fields(self):
        target = linear_timeseries(length=12)
        config = ForecastConfig(lags=2, use_static_covariates=False)
        data = create_lagged_training_data(config, series=target)

        assert isinstance(data, LaggedData)
        assert isinstance(data.X, np.ndarray)
        assert isinstance(data.y, np.ndarray)
        assert data.X.ndim == 3
        assert data.feature_names is not None
        assert data.label_names is not None
        np.testing.assert_array_equal(data.to_numpy_X(), data.X)
