"""Conformal prediction sets from classification forecast probabilities."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from darts import TimeSeries


class ConformalClassifier:
    """Calibrate prediction sets using held out classification probabilities.

    Parameters
    ----------
    class_labels
        Labels in the same order as the probability series components.
    alpha
        Target miscoverage rate. Fit separately for each forecast horizon
        when the error distribution varies with the horizon.

    Notes
    -----
    The finite sample coverage result assumes exchangeable calibration and
    future examples. Temporal dependence can invalidate this assumption.
    """

    def __init__(self, class_labels, alpha: float = 0.1):
        self.class_labels = tuple(class_labels)
        if not self.class_labels or len(set(self.class_labels)) != len(self.class_labels):
            raise ValueError("class_labels must be nonempty and unique.")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1.")
        self.alpha = alpha
        self.threshold = None
        self.components = None

    def _probabilities(self, probabilities):
        values = probabilities.values(copy=False)
        if values.ndim != 2 or values.shape[1] != len(self.class_labels):
            raise ValueError("Expected one probability component per class.")
        if (not np.isfinite(values).all() or (values < 0).any()
                or not np.allclose(values.sum(axis=1), 1)):
            raise ValueError("Probabilities must be finite, nonnegative and sum to one.")
        return values

    def fit(self, actual: TimeSeries, probabilities: TimeSeries):
        """Fit on aligned, held out labels and their forecast probabilities."""
        if not actual.time_index.equals(probabilities.time_index):
            raise ValueError("Calibration times must match.")
        labels = actual.values(copy=False)
        values = self._probabilities(probabilities)
        if labels.ndim != 2 or labels.shape[1] != 1 or len(labels) == 0:
            raise ValueError("Expected a nonempty univariate target series.")
        indices = {label: i for i, label in enumerate(self.class_labels)}
        try:
            columns = [indices[label] for label in labels[:, 0]]
        except KeyError as exc:
            raise ValueError(f"Unknown calibration label: {exc.args[0]}") from exc
        scores = 1 - values[np.arange(len(columns)), columns]
        rank = math.ceil((len(scores) + 1) * (1 - self.alpha))
        self.threshold = (
            float(np.partition(scores, rank - 1)[rank - 1])
            if rank <= len(scores) else math.inf
        )
        self.components = probabilities.components.copy()
        return self

    def predict(self, probabilities: TimeSeries) -> TimeSeries:
        """Return a binary series indicating membership for each class."""
        if self.threshold is None:
            raise ValueError("Call fit before predict.")
        if not self.components.equals(probabilities.components):
            raise ValueError("Probability components must match calibration order.")
        values = self._probabilities(probabilities)
        return probabilities.with_values((1 - values <= self.threshold).astype(float))
