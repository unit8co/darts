"""
Lagged data containers
-----------------------

Tabularized data containers for training and inference.
"""

from collections.abc import Callable, Sequence
from typing import Any, Self

import numpy as np
import pandas as pd

from darts.logging import raise_log

ArrayOrArraySequence = np.ndarray | Sequence[np.ndarray]


class _StepwiseFeatureMatrix:
    """Lightweight internal container for step-wise lagged feature matrices.

    Not part of the public Darts API. Used between ``SKLearnModel``, ``MultiOutputMixin``,
    autoregressive prediction, optimized historical forecasts, and :meth:`_LaggedDataMixin.get_features`
    only when step-wise future covariates are active. Non-stepwise code paths pass plain ``np.ndarray``
    objects directly.
    """

    def __init__(
        self,
        base: np.ndarray,
        stepwise_values: np.ndarray,
        stepwise_cols: np.ndarray,
        format_fn: Callable[[np.ndarray], Any] | None = None,
    ):
        self.base = base
        self.stepwise_values = stepwise_values
        self.stepwise_cols = stepwise_cols
        self.format_fn = format_fn

    @property
    def n_horizons(self) -> int:
        return self.stepwise_values.shape[0]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.base.shape

    @property
    def ndim(self) -> int:
        return self.base.ndim

    @property
    def dtype(self) -> np.dtype:
        return self.base.dtype

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, key) -> "_StepwiseFeatureMatrix":
        return self.__class__(
            base=self.base[key],
            stepwise_values=self.stepwise_values[:, key],
            stepwise_cols=self.stepwise_cols,
            format_fn=self.format_fn,
        )

    def horizon(self, h: int) -> Any:
        """Materialize the feature matrix for forecast horizon ``h``."""
        if not isinstance(h, int | np.integer) or isinstance(h, bool):
            raise_log(
                IndexError(f"`horizon` must be a non-negative integer; received {h!r}.")
            )
        h = int(h)
        if not 0 <= h < self.n_horizons:
            raise_log(
                IndexError(
                    f"`horizon` must be in `[0, {self.n_horizons - 1}]`; received {h}."
                )
            )
        if h == 0:
            features = self.base
        else:
            features = self.base.copy()
            features[:, self.stepwise_cols] = self.stepwise_values[h]
        return self.format_fn(features) if self.format_fn is not None else features

    def with_base(self, base: np.ndarray) -> "_StepwiseFeatureMatrix":
        return self.__class__(
            base=base,
            stepwise_values=self.stepwise_values,
            stepwise_cols=self.stepwise_cols,
            format_fn=self.format_fn,
        )

    def with_format_fn(
        self, format_fn: Callable[[np.ndarray], Any] | None
    ) -> "_StepwiseFeatureMatrix":
        return self.__class__(
            base=self.base,
            stepwise_values=self.stepwise_values,
            stepwise_cols=self.stepwise_cols,
            format_fn=format_fn,
        )

    def repeat(self, repeats: int, axis: int = 0) -> "_StepwiseFeatureMatrix":
        if axis != 0:
            raise_log(
                ValueError("`_StepwiseFeatureMatrix.repeat()` only supports `axis=0`.")
            )
        return self.__class__(
            base=np.repeat(self.base, repeats, axis=0),
            stepwise_values=np.repeat(self.stepwise_values, repeats, axis=1),
            stepwise_cols=self.stepwise_cols,
            format_fn=self.format_fn,
        )


class _LaggedDataMixin:
    """Shared feature-access helpers for lagged data containers."""

    _X: ArrayOrArraySequence
    _stepwise_values: ArrayOrArraySequence | None
    _stepwise_cols: np.ndarray | None

    def _with_stepwise(
        self,
        stepwise_values: ArrayOrArraySequence,
        stepwise_cols: np.ndarray,
    ) -> Self:
        self._stepwise_values = stepwise_values
        self._stepwise_cols = stepwise_cols
        return self

    @property
    def has_stepwise(self) -> bool:
        """Whether this container holds per-horizon step-wise future covariate values."""
        return self._stepwise_values is not None and self._stepwise_cols is not None

    @property
    def X(self) -> ArrayOrArraySequence:
        """The feature matrix (or sequence of matrices) when step-wise lags are not active.

        Raises
        ------
        ValueError
            If step-wise future covariates are active, because features vary by forecast horizon.
            Use :meth:`get_features` instead.
        """
        if self.has_stepwise:
            raise_log(
                ValueError(
                    "Features vary by forecast horizon when `lags_future_covariates_stepwise` "
                    "is active. Use `get_features(horizon)` instead of accessing `.X` directly."
                )
            )
        return self._X

    def get_features(self, horizon: int = 0) -> ArrayOrArraySequence:
        """Return the feature matrix (or sequence of matrices) for forecast ``horizon``.

        When step-wise future covariates are not used, or for ``horizon == 0``, this returns
        the base feature matrix (or sequence) directly without copying. For ``horizon > 0`` with
        step-wise future covariates, returns a copy with the step-wise columns replaced by the
        values for ``horizon``.

        Parameters
        ----------
        horizon
            Zero-based step index within ``output_chunk_length``. Default: ``0``.
        """
        if not isinstance(horizon, int | np.integer) or isinstance(horizon, bool):
            raise_log(
                IndexError(
                    f"`horizon` must be a non-negative integer; received {horizon!r}."
                )
            )
        horizon = int(horizon)
        if not self.has_stepwise:
            if horizon < 0:
                raise_log(IndexError(f"`horizon` must be >= 0; received {horizon}."))
            return self._X

        if isinstance(self._X, np.ndarray):
            return _StepwiseFeatureMatrix(
                self._X, self._stepwise_values, self._stepwise_cols
            ).horizon(horizon)

        n_horizons = self._stepwise_values[0].shape[0] if self._stepwise_values else 0
        if not 0 <= horizon < n_horizons:
            raise_log(
                IndexError(
                    f"`horizon` must be in `[0, {n_horizons - 1}]`; received {horizon}."
                )
            )
        if horizon == 0:
            return self._X
        return [
            _StepwiseFeatureMatrix(X_i, sw_i, self._stepwise_cols).horizon(horizon)
            for X_i, sw_i in zip(self._X, self._stepwise_values)
        ]

    def _to_stepwise_matrix(
        self, *, sample_idx: int = 0, series_idx: int | None = None
    ) -> _StepwiseFeatureMatrix:
        """Build a 2D internal :class:`_StepwiseFeatureMatrix` for one sample (and optional series)."""
        if not self.has_stepwise:
            raise_log(ValueError("Container does not hold step-wise features."))
        if series_idx is None:
            base = self._X[:, :, sample_idx]
            stepwise_values = self._stepwise_values[:, :, :, sample_idx]
        else:
            base = self._X[series_idx][:, :, sample_idx]
            stepwise_values = self._stepwise_values[series_idx][:, :, :, sample_idx]
        return _StepwiseFeatureMatrix(
            base=base,
            stepwise_values=stepwise_values,
            stepwise_cols=self._stepwise_cols,
        )


class LaggedTrainingData(_LaggedDataMixin):
    """Tabularized data for training.

    Created by :meth:`~darts.utils.data.tabularization.tabularizer.Tabularizer.create_lagged_data` with
    ``is_training=True``.

    Parameters
    ----------
    X
        The features with shape ``(n_rows, n_features, n_samples)`` (or a list of arrays, one per series, with
        ``concatenate=False``). When step-wise future covariates are active, accessing :attr:`X` directly raises a
        ``ValueError``; use :meth:`get_features` to obtain the feature matrix for each forecast horizon.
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

    def __init__(
        self,
        X: ArrayOrArraySequence,
        y: ArrayOrArraySequence,
        times: Sequence[pd.Index],
        feature_names: Sequence[str],
        label_names: Sequence[str],
        sample_weights: ArrayOrArraySequence | None = None,
    ):
        self._X = X
        self.y = y
        self.times = times
        self.feature_names = feature_names
        self.label_names = label_names
        self.sample_weights = sample_weights
        self._stepwise_values: ArrayOrArraySequence | None = None
        self._stepwise_cols: np.ndarray | None = None

    def __repr__(self) -> str:
        x_desc = (
            f"shape={self._X.shape}"
            if isinstance(self._X, np.ndarray)
            else f"len={len(self._X)}"
        )
        return (
            f"{self.__class__.__name__}(X=<{x_desc}>, "
            f"has_stepwise={self.has_stepwise}, "
            f"n_features={len(self.feature_names)}, "
            f"n_labels={len(self.label_names)})"
        )


class LaggedInferenceData(_LaggedDataMixin):
    """Tabularized data for inference.

    Created by :meth:`~darts.utils.data.tabularization.tabularizer.Tabularizer.create_lagged_data` with
    ``is_training=False``.

    Parameters
    ----------
    X
        The features with shape ``(n_rows, n_features, n_samples)`` (or a list of arrays, one per series, with
        ``concatenate=False``). When step-wise future covariates are active, accessing :attr:`X` directly raises a
        ``ValueError``; use :meth:`get_features` to obtain the feature matrix for each forecast horizon.
    times
        The time indices (one per series) holding the first time step after the input window of each row.
    feature_names
        The names of the features in ``X``.
    label_names
        The names of the labels for every step in the output chunk (the outputs that a model predicts).
    """

    def __init__(
        self,
        X: ArrayOrArraySequence,
        times: Sequence[pd.Index],
        feature_names: Sequence[str],
        label_names: Sequence[str],
    ):
        self._X = X
        self.times = times
        self.feature_names = feature_names
        self.label_names = label_names
        self._stepwise_values: ArrayOrArraySequence | None = None
        self._stepwise_cols: np.ndarray | None = None

    def __repr__(self) -> str:
        x_desc = (
            f"shape={self._X.shape}"
            if isinstance(self._X, np.ndarray)
            else f"len={len(self._X)}"
        )
        return (
            f"{self.__class__.__name__}(X=<{x_desc}>, "
            f"has_stepwise={self.has_stepwise}, "
            f"n_features={len(self.feature_names)}, "
            f"n_labels={len(self.label_names)})"
        )
