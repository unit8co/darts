"""
Tabularization
--------------

Converts time series into tabular (lagged) data: a feature matrix ``X`` and, for training, labels ``y``. This is
what powers all :class:`~darts.models.forecasting.sklearn_model.SKLearnModel` models, and it can be used to prepare
data for any custom tabular / scikit-learn-like model.

The entry point is :class:`~darts.utils.data.tabularization.tabularizer.Tabularizer`. It takes the same lag and
output chunk arguments as ``SKLearnModel``:

1. Create the ``Tabularizer`` with the lags of the target ``series``, ``past_covariates`` and/or
   ``future_covariates`` and other parameters (the parameters are the same you would supply to a ``SKLearnModel``.
2. :meth:`~darts.utils.data.tabularization.tabularizer.Tabularizer.fit` it on the series to bind the lags to the
   series components and to generate the feature and label names.
3. Generate the tabular data with
   :meth:`~darts.utils.data.tabularization.tabularizer.Tabularizer.create_lagged_data`. It returns a
   :class:`~darts.utils.data.tabularization.data.LaggedTrainingData` (``X``, ``y``, ``times``, ``sample_weights``,
   ``feature_names``, ``label_names``) for training, or a
   :class:`~darts.utils.data.tabularization.data.LaggedInferenceData` (without ``y`` and ``sample_weights``) for
   inference with ``is_training=False``.

``X`` has shape ``(n_rows, n_features, n_samples)`` and ``y`` has shape ``(n_rows, n_labels, n_samples)``, where
``n_samples`` is the number of samples of (stochastic) series. Use ``X[:, :, 0]`` to get a 2D feature matrix of a
deterministic series. Each row corresponds to one forecast, and ``times`` holds the first time step after the input
window of each row (the first predicted step when ``output_chunk_shift=0``).

The features are stored as :class:`~darts.utils.data.tabularization.data.LaggedFeatures` (``features``). With
step-wise future covariates lags (``lags_future_covariates_stepwise``), they depend on the predicted step in the
output chunk: use ``get_features(horizon)`` instead of ``X``.

Examples
--------
Training data with target lags and future covariates:

>>> from darts.utils.data.tabularization import Tabularizer
>>> from darts.utils.timeseries_generation import linear_timeseries, sine_timeseries
>>> series = linear_timeseries(length=10, column_name="y")
>>> future_cov = sine_timeseries(length=12, column_name="fc")
>>> tabularizer = Tabularizer(
>>>     lags=2,
>>>     lags_future_covariates=[0],
>>>     output_chunk_length=2,
>>> ).fit(series, future_covariates=future_cov)
>>> data = tabularizer.create_lagged_data(series, future_covariates=future_cov)
>>> data.X.shape, data.y.shape
((7, 3, 1), (7, 2, 1))
>>> data.feature_names
['y_target_lag-2', 'y_target_lag-1', 'fc_futcov_lag0']
>>> data.label_names
['y_target_hrz0', 'y_target_hrz1']

Inference data, with one row per possible forecast (including the forecast starting right after the end of
``series``):

>>> data = tabularizer.create_lagged_data(series, future_covariates=future_cov, is_training=False)
>>> data.X.shape
(9, 3, 1)
>>> data.times[0][-1]  # first predicted step of the last row
Timestamp('2000-01-11 00:00:00')

Multiple series and component-specific lags (``'default_lags'`` applies to all components without explicit lags):

>>> multi = linear_timeseries(length=10, column_name="a").stack(linear_timeseries(length=10, column_name="b"))
>>> tabularizer = Tabularizer(lags={"a": [-1], "default_lags": [-3, -2]}).fit(multi)
>>> data = tabularizer.create_lagged_data([multi, multi], concatenate=False)
>>> [X.shape for X in data.X]
[(7, 3, 1), (7, 3, 1)]
>>> data.feature_names
['b_target_lag-3', 'b_target_lag-2', 'a_target_lag-1']
"""

from darts.utils.data.tabularization.data import (
    LaggedFeatures,
    LaggedInferenceData,
    LaggedTrainingData,
)
from darts.utils.data.tabularization.tabularizer import Tabularizer

__all__ = [
    "Tabularizer",
    "LaggedTrainingData",
    "LaggedInferenceData",
    "LaggedFeatures",
]
