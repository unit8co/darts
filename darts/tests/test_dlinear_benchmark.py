import numpy as np
import pytest

from darts import TimeSeries
from darts.tests.conftest import TORCH_AVAILABLE

if not TORCH_AVAILABLE:
    pytest.skip("DLinear needs PyTorch", allow_module_level=True)

from examples.benchmarks.dlinear_etth1 import (
    LOOKBACK,
    TEST_END,
    TRAIN_END,
    VAL_END,
    prepare_data,
)


def test_dlinear_benchmark_splits():
    # A shift after training exposes accidental scaling on the held-out data.
    values = np.arange(TEST_END + 1, dtype=np.float64)
    values[TRAIN_END:] += 100_000
    series = TimeSeries.from_values(np.column_stack([values, -2 * values]))
    train, val, test = prepare_data(series)

    np.testing.assert_allclose(train.values().mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(train.values().std(axis=0), 1, atol=1e-6)
    assert train.dtype == np.float32
    assert train.time_index.equals(series.time_index[:TRAIN_END])
    assert val.time_index.equals(series.time_index[TRAIN_END - LOOKBACK : VAL_END])
    assert test.time_index.equals(series.time_index[VAL_END - LOOKBACK : TEST_END])
    np.testing.assert_array_equal(val.values()[:LOOKBACK], train.values()[-LOOKBACK:])
    np.testing.assert_array_equal(test.values()[:LOOKBACK], val.values()[-LOOKBACK:])


def test_dlinear_benchmark_short_series():
    with pytest.raises(ValueError, match="hourly observations"):
        prepare_data(TimeSeries.from_values(np.arange(TEST_END - 1)))
