"""
Lagged data containers
-----------------------

Tabularized data containers for training and inference.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

ArrayOrArraySequence = np.ndarray | Sequence[np.ndarray]


@dataclass
class LaggedTrainingData:
    """Tabularized data for training.

    Created by :meth:`~darts.utils.data.tabularization.tabularizer.Tabularizer.create_lagged_data` with
    ``is_training=True``.

    Parameters
    ----------
    X
        The features with shape ``(n_rows, n_features, n_samples)`` (or a list of arrays, one per series, with
        ``concatenate=False``).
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

    X: ArrayOrArraySequence
    y: ArrayOrArraySequence
    times: Sequence[pd.Index]
    feature_names: Sequence[str]
    label_names: Sequence[str]
    sample_weights: ArrayOrArraySequence | None = None


@dataclass
class LaggedInferenceData:
    """Tabularized data for inference.

    Created by :meth:`~darts.utils.data.tabularization.tabularizer.Tabularizer.create_lagged_data` with
    ``is_training=False``.

    Parameters
    ----------
    X
        The features with shape ``(n_rows, n_features, n_samples)`` (or a list of arrays, one per series, with
        ``concatenate=False``).
    times
        The time indices (one per series) holding the first time step after the input window of each row.
    feature_names
        The names of the features in ``X``.
    label_names
        The names of the labels for every step in the output chunk (the outputs that a model predicts).
    """

    X: ArrayOrArraySequence
    times: Sequence[pd.Index]
    feature_names: Sequence[str]
    label_names: Sequence[str]
