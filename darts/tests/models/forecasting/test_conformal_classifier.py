import numpy as np
import pandas as pd
import pytest

from darts.models.forecasting.conformal_classifier import ConformalClassifier


class Series:
    def __init__(self, values, components):
        self._values = np.asarray(values)
        self.components = pd.Index(components)
        self.time_index = pd.RangeIndex(len(values))

    def values(self, copy=False):
        return self._values

    def with_values(self, values):
        return Series(values, self.components)


def test_prediction_sets():
    actual = Series([[0], [1], [0], [1]], ["target"])
    probs = Series([[.9, .1], [.2, .8], [.7, .3], [.4, .6]], ["a", "b"])
    model = ConformalClassifier([0, 1], alpha=.4).fit(actual, probs)
    np.testing.assert_equal(model.predict(probs).values(),
                            [[1, 0], [0, 1], [1, 0], [0, 0]])
    with pytest.raises(ValueError):
        model.predict(Series(probs.values(), ["b", "a"]))


def test_small_calibration_set():
    actual = Series([[0]], ["target"])
    probs = Series([[.9, .1]], ["a", "b"])
    model = ConformalClassifier([0, 1], alpha=.1).fit(actual, probs)
    np.testing.assert_equal(model.predict(probs).values(), [[1, 1]])


def test_timeseries_integration():
    from darts import TimeSeries

    actual = TimeSeries.from_values(np.array([0, 1, 0, 1]))
    probs = TimeSeries.from_values(np.array([[.9, .1], [.2, .8], [.7, .3], [.4, .6]]))
    model = ConformalClassifier([0, 1], alpha=.4).fit(actual, probs)
    np.testing.assert_equal(model.predict(probs).values(), [[1, 0], [0, 1], [1, 0], [0, 0]])
