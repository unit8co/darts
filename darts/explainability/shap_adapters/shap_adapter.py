"""
Base Adapter for SHAP Explainer
-------------------------------
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import NamedTuple, Self

import numpy as np
import pandas as pd
import shap

from darts import TimeSeries
from darts.logging import get_logger, raise_log
from darts.models.forecasting.forecasting_model import ForecastingModel
from darts.typing import TimeSeriesLike
from darts.utils.data.tabularization.data import LaggedFeatures

logger = get_logger(__name__)

MIN_BACKGROUND_SAMPLE = 10
MAX_BACKGROUND_SAMPLE = 1000


class SHAPMethod(Enum):
    TREE = 0
    DEEP = 2
    KERNEL = 3
    SAMPLING = 4
    PARTITION = 5
    LINEAR = 6
    PERMUTATION = 7
    ADDITIVE = 8


class DartsShapExplanation(shap.Explanation):
    def __init__(self, *args, time_index: pd.Index, **kwargs):
        super().__init__(*args, **kwargs)
        self.time_index = time_index


@dataclass(frozen=True)
class ShapInput:
    """The model input features of one or several forecasts.

    The features that predict a step (horizon) in the output chunk can differ between the horizons in two ways:

    - the values of some feature columns depend on the horizon (see :class:`LaggedFeatures`).
    - the horizons read different rows of the features (``rows``).

    Parameters
    ----------
    features
        The features with shape ``(n_rows, n_features)``.
    times
        The forecast start times with length ``n_forecasts``.
    rows
        Optionally, the feature row that predicts each forecast and horizon, with shape
        ``(n_forecasts, output_chunk_length)``. If ``None``, row ``i`` predicts all horizons of forecast ``i``.
    """

    features: LaggedFeatures
    times: pd.Index
    rows: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.times)

    def horizon(self, horizon: int) -> np.ndarray:
        """The features of all forecasts for the (zero-based) `horizon` with shape ``(n_forecasts, n_features)``."""
        features = self.features.horizon(horizon)
        return features if self.rows is None else features[self.rows[:, horizon]]

    def take(self, key: slice | np.ndarray) -> Self:
        """The input of the forecasts selected by `key`."""
        if self.rows is None:
            return replace(
                self, features=self.features.rows(key), times=self.times[key]
            )
        return replace(self, times=self.times[key], rows=self.rows[key])

    def compact(self, horizons: Sequence[int]) -> Self:
        """The input with only the feature rows that are required to predict the (zero-based) `horizons`.

        The other horizons must not be accessed afterwards.
        """
        if self.rows is None:
            return self
        horizons = list(horizons)
        required, positions = np.unique(self.rows[:, horizons], return_inverse=True)
        rows = np.full_like(self.rows, fill_value=-1)
        rows[:, horizons] = positions.reshape(len(self), len(horizons))
        return replace(self, features=self.features.rows(required), rows=rows)


class _ExplainerOutput(NamedTuple):
    """Where to find the SHAP values of one horizon and target component."""

    explainer: shap.Explainer
    # the position in the outputs of the explainer
    index: int
    # the expected number of outputs of the explainer
    n_outputs: int


class ShapAdapter(ABC):
    def __init__(
        self,
        model: ForecastingModel,
        n: int,
        target_components: Sequence[str],
        past_covariates_components: Sequence[str] | None,
        future_covariates_components: Sequence[str] | None,
        static_covariates_components: Sequence[str] | None,
        background_series: Sequence[TimeSeries],
        background_past_covariates: Sequence[TimeSeries] | None,
        background_future_covariates: Sequence[TimeSeries] | None,
        background_num_samples: int | None,
        shap_method: str | None,
        batch_size: int | None = None,
        **kwargs,
    ):
        """Model-specific adapter between Darts forecasting models and the SHAP library.

        Parameters
        ----------
        model
            A fitted Darts forecasting model to explain.
        n
            The number of forecast steps to explain (at most ``output_chunk_length``).
        target_components
            Component names of the target series.
        past_covariates_components
            Component names of the past covariates, or ``None`` if unused.
        future_covariates_components
            Component names of the future covariates, or ``None`` if unused.
        static_covariates_components
            Component names of the static covariates, or ``None`` if unused.
        background_series
            Reference (background) target series for the SHAP explainer.
        background_past_covariates
            Reference past covariates, or ``None`` if unused.
        background_future_covariates
            Reference future covariates, or ``None`` if unused.
        background_num_samples
            Optional cap on the number of background samples (for performance).
        shap_method
            Name of the SHAP method to use, or ``None`` to auto-select.
        batch_size
            Optional batch size for model inference during explanation.
        **kwargs
            Extra keyword arguments forwarded to the ``shap.Explainer`` constructor.
        """
        self._validate_model(model)

        if isinstance(shap_method, str):
            shap_method_upper = shap_method.upper()
            if shap_method_upper in {sm.name for sm in self._supported_shap_methods}:
                self.shap_method = SHAPMethod[shap_method_upper]
            else:
                raise_log(
                    ValueError(
                        f"Invalid `shap_method='{shap_method}'`. Expected one of the following:"
                        f" {[e.name.lower() for e in self._supported_shap_methods]}."
                    )
                )
        else:
            self.shap_method = self._get_default_shap_method(model)

        if (
            background_num_samples is not None
            and background_num_samples > MAX_BACKGROUND_SAMPLE
        ):
            raise_log(
                ValueError(
                    f"`background_num_samples` must be less than or equal to "
                    f"MAX_BACKGROUND_SAMPLE={MAX_BACKGROUND_SAMPLE}. Got {background_num_samples}."
                )
            )

        self.model = model

        likelihood = model.likelihood
        if likelihood is not None:
            target_components_likelihood = likelihood.component_names(
                components=target_components
            )
            logger.warning(
                f"The explained model is probabilistic and the SHAP explanations will be computed for the likelihood "
                f"parameters of the target components, which includes the following components: "
                f"{target_components_likelihood}. Adjust the `target_components` argument accordingly."
            )
        else:
            target_components_likelihood = target_components
        self.target_components_likelihood = target_components_likelihood
        self.target_components = target_components
        self.past_covariates_components = past_covariates_components
        self.future_covariates_components = future_covariates_components
        self.static_covariates_components = static_covariates_components

        self.n_targets = len(target_components)
        self.n_targets_likelihood = len(target_components_likelihood)
        self.n_past_covs = (
            len(past_covariates_components)
            if past_covariates_components is not None
            else 0
        )
        self.n_future_covs = (
            len(future_covariates_components)
            if future_covariates_components is not None
            else 0
        )
        self.n_static_covs = (
            len(static_covariates_components)
            if static_covariates_components is not None
            else 0
        )
        self.n_variables = self.n_targets + self.n_past_covs + self.n_future_covs

        self.n = n
        self.output_chunk_length = model.output_chunk_length or 1
        self.output_chunk_shift = model.output_chunk_shift
        self.batch_size: int = batch_size or getattr(model, "batch_size", 0)

        self.background_series = background_series
        self.background_past_covariates = background_past_covariates
        self.background_future_covariates = background_future_covariates
        self.feature_names = self._build_feature_names()

        self.background = self.create_shap_input(
            series=self.background_series,
            past_covariates=self.background_past_covariates,
            future_covariates=self.background_future_covariates,
            n_samples=background_num_samples,
            input_type="background",
        )

        self.explainer = self._build_explainer(
            model=self.model,
            background=self.background,
            shap_method=self.shap_method,
            **kwargs,
        )

    def shap_explanations(
        self,
        foreground: ShapInput,
        horizons: Sequence[int],
        target_components: Sequence[str],
        **kwargs,
    ) -> dict[int, dict[str, DartsShapExplanation]]:
        """
        Computes SHAP explanations for the given foreground data, horizons, and target components.
        It returns a nested dictionary of SHAP Explanation objects for each horizon and target component:

        - first dimension: each step in the forecast horizon.
        - second dimension: each component of the target time series.

        Parameters
        ----------
        foreground
            The input features of the forecasts to explain.
        horizons
            A sequence of integers representing which points/steps in the future to explain, starting from the first
            prediction step at 1. Each horizon must be no greater than ``output_chunk_length`` of the explained
            forecasting model.
        target_components
            A sequence of strings with the target components to explain. Each component must be among the target
            components of the explained forecasting model.
        **kwargs
            Additional keyword arguments to be passed to the SHAP explainer when calling it for explanations.
             This can include parameters for sampling or approximation methods used by some SHAP explainers.

        Returns
        -------
        dict[int, dict[str, DartsShapExplanation]]
            A nested dictionary ``{horizon : {target_component : DartsShapExplanation}}`` containing the SHAP
            Explanation objects for each horizon and target component, where the SHAP values are extracted and
            reshaped for easier accessibility.
        """
        foreground = foreground.compact([h - 1 for h in horizons])

        # an explainer is run only once, even if it explains several horizons or components. This is possible since
        # horizons with different feature columns never share an explainer (they can only differ in the rows they read)
        explained: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        explanations = {}
        for h in horizons:
            features = foreground.features.horizon(h - 1)
            rows = slice(None) if foreground.rows is None else foreground.rows[:, h - 1]
            explanations[h] = {}
            for t_idx, t in enumerate(self.target_components_likelihood):
                if t not in target_components:
                    continue
                explainer, output_idx, n_outputs = self._get_explainer_output(
                    horizon=int(h) - 1, t_idx=t_idx
                )
                if id(explainer) not in explained:
                    explained[id(explainer)] = self._run_explainer(
                        explainer, features, n_outputs=n_outputs, **kwargs
                    )
                values, base_values, data = explained[id(explainer)]
                explanations[h][t] = DartsShapExplanation(
                    values=values[rows, :, output_idx],
                    data=data[rows],
                    base_values=base_values[rows, output_idx],
                    feature_names=self.feature_names,
                    time_index=foreground.times,
                )
        return explanations

    @staticmethod
    def _run_explainer(
        explainer: shap.Explainer, features: np.ndarray, n_outputs: int, **kwargs
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Runs the explainer and brings the results into a common shape.

        Returns the SHAP values with shape ``(E, F, O)``, the base values with shape ``(E, O)``, and the feature
        values with shape ``(E, F)``, where:

        - E: number of explained feature rows
        - F: number of lagged model input features
        - O: number of outputs of the explained estimator (``n_outputs``)
        """
        explanation: shap.Explanation = explainer(features, **kwargs)
        values = explanation.values
        if values.ndim == 2:
            # single output
            values = values[:, :, np.newaxis]
        if values.shape[-1] != n_outputs:
            raise_log(
                ValueError(
                    "The SHAP explainer did not return one set of values per explained model output (horizon, target "
                    f"component and / or likelihood parameter): expected {n_outputs} outputs, but got values of "
                    f"shape {explanation.values.shape}. Use `shap_method='permutation'` to explain all outputs."
                )
            )

        base_values = np.asarray(explanation.base_values)
        if n_outputs == 1 and base_values.ndim == 1:
            # one base value per row
            base_values = base_values[:, np.newaxis]
        # some SHAP explainers (e.g. shap.SamplingExplainer) return the same base values for all rows
        base_values = np.broadcast_to(base_values, (len(values), n_outputs))
        return values, base_values, explanation.data

    def _get_explainer_output(self, horizon: int, t_idx: int) -> _ExplainerOutput:
        """The explainer and its output for the (zero-based) `horizon` and target (likelihood) component `t_idx`.

        By default, a single explainer explains all horizons and components jointly.
        """
        return _ExplainerOutput(
            explainer=self.explainer,
            index=horizon * self.n_targets_likelihood + t_idx,
            n_outputs=self.output_chunk_length * self.n_targets_likelihood,
        )

    @property
    def has_horizon_dependent_features(self) -> bool:
        """Whether the feature values of a forecast differ between the horizons."""
        return False

    def shap_explanations_single(
        self,
        foreground: ShapInput,
        target_components: Sequence[str],
        **kwargs,
    ) -> dict[str, DartsShapExplanation]:
        """
        Similar to :func:`shap_explanations()`, but computes SHAP explanations for only one forecasted timestamp, which
        corresponds to the last forecastable timestamp in the foreground series. The output is a dictionary of SHAP
        Explanation objects for each target component, where the SHAP values are extracted from the raw Explanation
        object returned by the SHAP explainer and reshaped into the expected format for easier accessibility.

        Parameters
        ----------
        foreground
            The input features of the forecasts. Only the last forecast will be explained.
        target_components
            A sequence of strings with the target components to explain. Each component must be among the target
            components of the explained forecasting model.
        **kwargs
            Additional keyword arguments to be passed to the SHAP explainer when calling it for explanations.
            This can include parameters for sampling or approximation methods used by some SHAP explainers.

        Returns
        -------
        dict[str, DartsShapExplanation]
            A dictionary ``{target_component : DartsShapExplanation}`` containing the SHAP Explanation objects for each
            target component, where the SHAP values are extracted and reshaped for easier accessibility.
        """
        horizons = list(range(1, self.n + 1))

        # explain only the last forecast
        explanations = self.shap_explanations(
            foreground.take(slice(-1, None)),
            horizons,
            target_components,
            **kwargs,
        )

        result = {}
        for t in target_components:
            horizon_expls = [explanations[h][t] for h in horizons]
            result[t] = DartsShapExplanation(
                values=np.concatenate(
                    [np.atleast_2d(e.values) for e in horizon_expls], axis=0
                ),
                data=np.concatenate(
                    [np.atleast_2d(e.data) for e in horizon_expls], axis=0
                ),
                base_values=np.concatenate([
                    np.atleast_1d(e.base_values) for e in horizon_expls
                ]),
                feature_names=horizon_expls[0].feature_names,
                time_index=horizon_expls[0].time_index,
            )
        return result

    @abstractmethod
    def _build_feature_names(self) -> list[str]:
        """
        Builds the feature names for the SHAP explanations based on the input features used by the
        forecasting model. See above for the naming convention.
        """

    @abstractmethod
    def _build_explainer(
        self,
        model: ForecastingModel,
        background: ShapInput,
        shap_method: SHAPMethod,
        **kwargs,
    ) -> shap.Explainer | dict[int, dict[int, shap.Explainer]]:
        """
        Builds the SHAP explainer based on the specified SHAP method.

        Parameters
        ----------
        model
            The forecasting model to be explained.
        background
            The input features of the background forecasts, to be passed to the SHAP explainer.
        shap_method
            The SHAP method to use for explanations. Must be one of the methods available in the SHAP library,
            specified in the enum ``SHAPMethod``.
        **kwargs
            Additional keyword arguments to be passed to the SHAP explainer constructor.
        """

    @abstractmethod
    def create_shap_input(
        self,
        series: TimeSeriesLike,
        past_covariates: TimeSeriesLike | None,
        future_covariates: TimeSeriesLike | None,
        n_samples: int | None = None,
        input_type: str = "background",
    ) -> ShapInput:
        """
        Creates the SHAP input for the given series and covariates, by following the logic of the model's prediction /
        inference dataset and prediction step. It returns the lagged features and the start times of all forecasts.

        Parameters
        ----------
        series
            A sequence of target series to be explained. Can be a single TimeSeries or a sequence of TimeSeries.
        past_covariates
            Optionally, a sequence of past covariate series if required by the forecasting model. Can be a single
            TimeSeries or a sequence of TimeSeries. Must be provided if the model uses past covariates.
        future_covariates
            Optionally, a sequence of future covariate series if required by the forecasting model. Can be a single
            TimeSeries or a sequence of TimeSeries. Must be provided if the model uses future covariates.
        n_samples
            Optionally, an integer for sampling the dataset for the sake of performance. If ``train=True``,
            the samples will be randomly drawn from the dataset. If ``train=False``, the last ``n_samples`` samples
            will be taken from the dataset. Default: ``None``, which means that all samples in the dataset will be used.
        input_type
            A string indicating whether the SHAP array is being created for the background or foreground data. This
            affects how the dataset is sampled and how the bounds are created. Default: ``background``.
        """

    @property
    @abstractmethod
    def _supported_shap_methods(self) -> set[SHAPMethod]:
        """Specifies the supported SHAP methods."""

    @abstractmethod
    def _get_default_shap_method(self, model) -> SHAPMethod:
        """Return the default SHAP method."""

    @abstractmethod
    def _validate_model(self, model: ForecastingModel) -> None:
        """Validates the model."""
