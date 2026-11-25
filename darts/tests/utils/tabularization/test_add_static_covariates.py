import numpy as np
import pandas as pd

from darts.utils.data.tabularization import (
    ForecastConfig,
    create_lagged_training_data,
)
from darts.utils.timeseries_generation import linear_timeseries


def test_static_covariates_are_appended_in_tabularization():
    target = linear_timeseries(length=10).with_static_covariates(
        pd.DataFrame({"sc": [3.0]}, index=["0"])
    )
    config = ForecastConfig(lags=2, use_static_covariates=True)
    data = create_lagged_training_data(config, series=target)

    assert "sc_statcov_target_linear" in data.feature_names
    np.testing.assert_allclose(data.X[:, -1, 0], 3.0)
