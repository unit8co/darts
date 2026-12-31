"""
Lagged data containers
-----------------------

Tabularized data containers for training and inference.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Self

import numpy as np
import pandas as pd

from darts.logging import raise_log

ArrayOrArraySequence = np.ndarray | Sequence[np.ndarray]


@dataclass(frozen=True)
class _StepwiseColumns:
    """The feature columns of step-wise future covariates lags, whose values depend on the predicted horizon.

    For a step-wise lag, all horizons read the same future covariates, just shifted by the horizon. Instead of
    storing the column values of every horizon, the values are stored as one window per row and step-wise
    component, covering the lags of all horizons. For horizon ``h``, the feature column ``cols[i]`` holds
    ``windows[:, positions[i] + h, components[i]]``.

    Parameters
    ----------
    cols
        The positions of the step-wise columns in the features.
    windows
        The step-wise future covariates values with shape ``(n_rows, window_length, n_components[, n_samples])``.
    positions
        The position in the window of each step-wise column for horizon ``0``.
    components
        The component index in the window of each step-wise column.
    n_horizons
        The number of horizons.
    """

    cols: np.ndarray
    windows: np.ndarray
    positions: np.ndarray
    components: np.ndarray
    n_horizons: int

    def values(self, horizon: int) -> np.ndarray:
        """The values of the step-wise columns for `horizon` with shape ``(n_rows, n_cols[, n_samples])``."""
        return self.windows[:, self.positions + horizon, self.components]

    def all_values(self, col_idx: np.ndarray) -> np.ndarray:
        """The values of the step-wise columns ``cols[col_idx]`` for all horizons with shape
        ``(n_horizons, n_rows, len(col_idx)[, n_samples])``."""
        positions = (
            self.positions[col_idx][None, :] + np.arange(self.n_horizons)[:, None]
        )
        # -> (n_rows, n_horizons, len(col_idx)[, n_samples])
        values = self.windows[:, positions, self.components[col_idx]]
        return np.moveaxis(values, 1, 0)


class LaggedFeatures:
    def __init__(
        self,
        base: Any,
        stepwise: _StepwiseColumns | None = None,
        format_fn: Callable[[np.ndarray], Any] | None = None,
    ):
        """Lagged features of a tabularized model.

        Holds the features ``base`` with shape ``(n_rows, n_features[, n_samples])``. With step-wise future
        covariates lags (``lags_future_covariates_stepwise``), the features depend on the forecast horizon
        predicted by an estimator. ``base`` then holds the features for horizon ``0``, and the step-wise columns of
        the other horizons are only materialized with :meth:`horizon`.

        Parameters
        ----------
        base
            The features (for horizon ``0``) with shape ``(n_rows, n_features[, n_samples])``.
        stepwise
            Optionally, the step-wise future covariates columns.
        format_fn
            Optionally, a function to format the materialized features (e.g. to convert them to a DataFrame). Only
            effective with step-wise columns; otherwise, apply it to `base` with :meth:`formatted`.
        """
        self.base = base
        self.stepwise = stepwise
        self.format_fn = format_fn

    @property
    def n_horizons(self) -> int:
        """The number of horizons with distinct features (``1`` without step-wise columns)."""
        return 1 if self.stepwise is None else self.stepwise.n_horizons

    @property
    def has_stepwise(self) -> bool:
        """Whether the features depend on the forecast horizon (step-wise future covariates lags)."""
        return self.stepwise is not None

    def __len__(self) -> int:
        return len(self.base)

    def horizon(self, horizon: int) -> Any:
        """The features to predict the output chunk step `horizon`.

        Without step-wise columns, or for ``horizon=0``, this returns ``base`` without copying. Otherwise, it
        returns a copy of ``base`` with the step-wise columns of `horizon`.

        Parameters
        ----------
        horizon
            The zero-based step in the output chunk. Must be ``< n_horizons`` with step-wise columns.
        """
        if not isinstance(horizon, int | np.integer) or isinstance(horizon, bool):
            raise_log(
                ValueError(
                    f"`horizon` must be a non-negative integer; received {horizon!r}."
                )
            )
        if horizon < 0 or (self.stepwise is not None and horizon >= self.n_horizons):
            max_text = "" if self.stepwise is None else f", < {self.n_horizons}"
            raise_log(
                ValueError(f"`horizon` must be >= 0{max_text}; received {horizon}.")
            )

        features = self.base
        if self.stepwise is not None and horizon > 0:
            features = features.copy()
            features[:, self.stepwise.cols] = self.stepwise.values(horizon)

        return features if self.format_fn is None else self.format_fn(features)

    def column_values(self, cols: Sequence[int] | np.ndarray) -> np.ndarray:
        """The values of the feature columns `cols` for all horizons with shape
        ``(n_horizons, n_rows, len(cols)[, n_samples])``, without materializing the features of every horizon."""
        cols = np.asarray(cols, dtype=int)
        # `repeat` copies array
        values = np.repeat(self.base[None, :, cols], self.n_horizons, axis=0)
        if self.stepwise is not None:
            is_stepwise = np.isin(cols, self.stepwise.cols)
            if is_stepwise.any():
                col_idx = np.searchsorted(self.stepwise.cols, cols[is_stepwise])
                values[:, :, is_stepwise] = self.stepwise.all_values(col_idx)
        return values

    def rows(self, key: slice | np.ndarray) -> Self:
        """The features of the rows selected by `key`."""
        return self._with(
            self.base[key],
            None if self.stepwise is None else self.stepwise.windows[key],
        )

    def repeat(self, repeats: int) -> Self:
        """The features with every row repeated `repeats` times."""
        return self._with(
            np.repeat(self.base, repeats, axis=0),
            None
            if self.stepwise is None
            else np.repeat(self.stepwise.windows, repeats, axis=0),
        )

    def take_sample(self, sample: int) -> Self:
        """The 2D features of the (stochastic) sample `sample` from 3D features."""
        return self._with(
            self.base[:, :, sample],
            None if self.stepwise is None else self.stepwise.windows[..., sample],
        )

    def set_columns(self, cols: Sequence[int] | np.ndarray, values: np.ndarray) -> None:
        """Set the values of the (non-step-wise) feature columns `cols` in place, for all horizons."""
        self.base[:, cols] = values

    def formatted(self, format_fn: Callable[[np.ndarray], Any]) -> Self:
        """The features formatted with `format_fn`.

        Without step-wise columns, the features are formatted once, immediately. Otherwise, the features of each
        horizon are formatted when materialized with :meth:`horizon`.
        """
        if self.stepwise is None:
            return self.__class__(format_fn(self.base))
        return self.__class__(self.base, self.stepwise, format_fn)

    @classmethod
    def concatenate(cls, features: Sequence["LaggedFeatures"]) -> Self:
        """Concatenate the rows of multiple features with identical columns."""
        base = np.concatenate([f.base for f in features], axis=0)
        stepwise = features[0].stepwise
        if stepwise is not None:
            stepwise = replace(
                stepwise,
                windows=np.concatenate([f.stepwise.windows for f in features], axis=0),
            )
        return cls(base, stepwise, features[0].format_fn)

    def _with(self, base: np.ndarray, windows: np.ndarray | None) -> Self:
        stepwise = (
            None if self.stepwise is None else replace(self.stepwise, windows=windows)
        )
        return self.__class__(base, stepwise, self.format_fn)


FeaturesOrFeaturesSequence = LaggedFeatures | Sequence[LaggedFeatures]


@dataclass(kw_only=True)
class _LaggedData:
    features: FeaturesOrFeaturesSequence
    times: Sequence[pd.Index]
    feature_names: Sequence[str]
    label_names: Sequence[str]

    @property
    def has_stepwise(self) -> bool:
        """Whether the features depend on the forecast horizon (step-wise future covariates lags)."""
        features = self.features
        if not isinstance(features, LaggedFeatures):
            features = features[0]
        return features.has_stepwise

    @property
    def X(self) -> ArrayOrArraySequence:
        """The features with shape ``(n_rows, n_features, n_samples)`` (or a list of arrays, one per series, with
        ``concatenate=False``).

        Raises
        ------
        ValueError
            If step-wise future covariates lags are active, since the features depend on the forecast horizon. Use
            :meth:`get_features` instead.
        """
        if self.has_stepwise:
            raise_log(
                ValueError(
                    "Features vary by forecast horizon when `lags_future_covariates_stepwise` "
                    "is active. Use `get_features(horizon)` instead of accessing `.X` directly."
                )
            )
        if isinstance(self.features, LaggedFeatures):
            return self.features.base
        return [f.base for f in self.features]

    def get_features(self, horizon: int = 0) -> ArrayOrArraySequence:
        """The features to predict the output chunk step `horizon` with shape ``(n_rows, n_features, n_samples)``
        (or a list of arrays, one per series, with ``concatenate=False``).

        Without step-wise future covariates lags, or for ``horizon=0``, this returns the features without copying.

        Parameters
        ----------
        horizon
            The zero-based step in the output chunk. Default: ``0``.
        """
        if isinstance(self.features, LaggedFeatures):
            return self.features.horizon(horizon)
        return [f.horizon(horizon) for f in self.features]


@dataclass(kw_only=True)
class LaggedTrainingData(_LaggedData):
    """Tabularized data for training.

    Created by :meth:`~darts.utils.data.tabularization.tabularizer.Tabularizer.create_lagged_data` with
    ``is_training=True``.

    Parameters
    ----------
    features
        The :class:`LaggedFeatures` with shape ``(n_rows, n_features, n_samples)`` (or a list, one per series, with
        ``concatenate=False``). Use :attr:`X` to get the feature arrays, or :meth:`get_features` with step-wise
        future covariates lags.
    y
        The labels with shape ``(n_rows, n_labels, n_samples)`` (or a list of arrays, one per series, with
        ``concatenate=False``).
    times
        The time indices (one per series) holding the forecast start times of each row.
    feature_names
        The names of the features in ``X``.
    label_names
        The names of the labels for every step in the output chunk.
    sample_weights
        Optionally, the sample weights with the same shape as ``y`` (or a list of arrays, one per series, with
        ``concatenate=False``). ``None`` if no sample weights were given.
    """

    y: ArrayOrArraySequence
    sample_weights: ArrayOrArraySequence | None = None


@dataclass(kw_only=True)
class LaggedInferenceData(_LaggedData):
    """Tabularized data for inference.

    Created by :meth:`~darts.utils.data.tabularization.tabularizer.Tabularizer.create_lagged_data` with
    ``is_training=False``.

    Parameters
    ----------
    features
        The :class:`LaggedFeatures` with shape ``(n_rows, n_features, n_samples)`` (or a list, one per series, with
        ``concatenate=False``). Use :attr:`X` to get the feature arrays, or :meth:`get_features` with step-wise
        future covariates lags.
    times
        The time indices (one per series) holding the first time step after the input window of each row.
    feature_names
        The names of the features in ``X``.
    label_names
        The names of the labels for every step in the output chunk (the outputs that a model predicts).
    """
