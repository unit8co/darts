"""
Lagged data containers
-----------------------

Container returned by the tabularization helpers and the config-driven tabularization core.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class LaggedData:
    """Tabularized features, labels and their metadata.

      ``X`` is the feature matrix (or a sequence of them when ``concatenate=False``), including
    static covariate columns when the :class:`~darts.utils.data.tabularization.ForecastConfig`
      has ``use_static_covariates=True``. ``y`` is ``None`` for prediction data.
    """

    X: np.ndarray | Sequence[np.ndarray]
    y: np.ndarray | Sequence[np.ndarray] | None
    times: Sequence[pd.Index]
    sample_weights: np.ndarray | Sequence[np.ndarray] | None = None
    feature_names: Sequence[str] | None = None
    label_names: Sequence[str] | None = None

    def to_numpy_X(self) -> np.ndarray | Sequence[np.ndarray]:
        """Return the feature matrix ``X``."""
        return self.X
