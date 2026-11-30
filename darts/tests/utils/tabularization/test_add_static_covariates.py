import copy

import numpy as np
import pandas as pd
import pytest

from darts import TimeSeries
from darts.tests.parametrize_helpers import param_product
from darts.utils.data.tabularization import (
    ForecastConfig,
    create_lagged_data,
)
from darts.utils.data.tabularization.tabularization import (
    _add_static_covariates_to_lagged_data,
)
from darts.utils.timeseries_generation import linear_timeseries


class TestAddStaticToLaggedData:
    series = linear_timeseries(length=6)
    series = series.stack(series)
    series_stcov_single = series.with_static_covariates(pd.DataFrame({"a": [0.0]}))
    series_stcov_multi = series.with_static_covariates(
        pd.DataFrame({"a": [0.0], "b": [1.0]})
    )
    series_stcov_multivar = series.with_static_covariates(
        pd.DataFrame({"a": [0.0, 1.0], "b": [10.0, 20.0]})
    )
    features = np.empty(shape=(len(series), 2))

    def _config(self, series, **kwargs):
        return ForecastConfig(lags=1, **kwargs).fit(series)

    @pytest.mark.parametrize(
        "config",
        param_product(
            [
                (tuple(), False, None),
                (tuple(), True, None),
                ((1, 2), False, None),
                ((1, 2), True, (1, 2)),
                ((2, 1), False, None),
                ((2, 1), True, (2, 1)),
            ],
            [True, False],
        ),
    )
    def test_static_covs_last_shape(self, config) -> None:
        (sc_shape, use_static_covariates, expected), multi_ts = config
        if sc_shape:
            ts_shape = (6, sc_shape[0])
            adds_n_feats = sc_shape[0] * sc_shape[1]
        else:
            ts_shape = (6, 1)
            adds_n_feats = 0

        if not use_static_covariates:
            adds_n_feats = 0

        series = TimeSeries.from_values(np.zeros(ts_shape))
        if sc_shape:
            series = series.with_static_covariates(pd.DataFrame(np.zeros(sc_shape)))

        features_in = self.features
        if multi_ts:
            series = [series] * 2
            features_in = [features_in] * 2

        # training when `last_shape=None`
        config = self._config(
            series,
            use_static_covariates=use_static_covariates,
        )
        assert config.use_static_covariates is use_static_covariates
        assert config.static_covariates_shape == expected

        features = _add_static_covariates_to_lagged_data(
            copy.deepcopy(features_in),
            series,
            config,
        )
        assert len(features) == len(features_in)
        if not multi_ts:
            features_in = [features_in] * 2
            features = [features] * 2

        for feat, feat_in in zip(features, features_in):
            assert len(feat) == len(feat_in)
            assert feat.shape[1] == feat_in.shape[1] + adds_n_feats

    def test_invconsistent_static_covs(self):
        config = self._config(
            self.series_stcov_single,
            use_static_covariates=True,
        )
        assert (
            config.static_covariates_shape
            == self.series_stcov_single.static_covariates.shape
        )
        with pytest.raises(ValueError):
            # config trained on series with static covs, other without
            _add_static_covariates_to_lagged_data(
                copy.deepcopy(self.features),
                self.series,
                config,
            )

        with pytest.raises(ValueError):
            # config trained on series with static covs, other without inconsistent shape
            _add_static_covariates_to_lagged_data(
                copy.deepcopy(self.features),
                self.series,
                config,
            )

        with pytest.raises(ValueError):
            # mismatching static covs should raise an error
            _add_static_covariates_to_lagged_data(
                [copy.deepcopy(self.features), copy.deepcopy(self.features)],
                [self.series_stcov_single, self.series_stcov_multi],
                config,
            )

    @pytest.mark.parametrize("is_training", [True, False])
    def test_static_covariates_are_appended_in_tabularization(self, is_training):
        target = linear_timeseries(length=10).with_static_covariates(
            pd.DataFrame({"sc": [3.0]}, index=["0"])
        )
        config = ForecastConfig(lags=2, use_static_covariates=True)
        config.fit(target)
        assert "sc_statcov_target_linear" in config.feature_names

        data = create_lagged_data(config, series=target, is_training=is_training)

        np.testing.assert_allclose(data.X[:, -1, 0], 3.0)
