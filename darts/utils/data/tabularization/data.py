"""
Lagged data containers
-----------------------

Container returned by the tabularization helpers and the config-driven tabularization core.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

ArrayOrArraySequence = np.ndarray | Sequence[np.ndarray]


@dataclass
class LaggedTrainingData:
    """Tabularized data for training.

    Attributes
    ----------
    X
        The feature array (or sequence of arrays for multi-series with ``concatenate=False``).
    y
        The label array (or sequence of arrays for multi-series with ``concatenate=False``).
    times
        The forecast start times for each sample / row of ``X`` and ``y``.
    feature_names
        The feature names in ``X``.
    label_names
        The label names in ``y``.
    sample_weights
        Optional, some sample weights.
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

    Attributes
    ----------
    X
        The feature array (or sequence of arrays for multi-series with ``concatenate=False``).
    times
        The forecast start times for each sample / row of ``X``.
    feature_names
        The feature names in ``X``.
    label_names
        The label names in ``y``.
    """

    X: ArrayOrArraySequence
    times: Sequence[pd.Index]
    feature_names: Sequence[str]
    label_names: Sequence[str]
