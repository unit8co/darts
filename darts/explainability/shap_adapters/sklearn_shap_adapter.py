"""
SKLearnModel Adapter for SHAP Explainer
---------------------------------------
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import shap
import sklearn

from darts import TimeSeries
from darts.explainability.shap_adapters.shap_adapter import (
    MIN_BACKGROUND_SAMPLE,
    ShapAdapter,
    ShapInput,
    SHAPMethod,
    _ExplainerOutput,
)
from darts.logging import get_logger, raise_log
from darts.models.forecasting.sklearn_model import SKLearnModel
from darts.typing import TimeSeriesLike
from darts.utils.data.tabularization.utils import FUTURE_COV, PAST_COV
from darts.utils.likelihood_models.sklearn import QuantileRegression
from darts.utils.multioutput import MultiOutputMixin
from darts.utils.ts_utils import series2seq

logger = get_logger(__name__)


class SKLearnShapAdapter(ShapAdapter):
    model: SKLearnModel
    default_sklearn_shap_explainers: dict[str, SHAPMethod] = {
        # Gradient boosting models
        "LGBMRegressor": SHAPMethod.TREE,
        "CatBoostRegressor": SHAPMethod.TREE,
        # `CatBoostModel` wraps `CatBoostRegressor` to build the validation `Pool` when fitting
        "_CatBoostRegressorWrapper": SHAPMethod.TREE,
        "XGBRegressor": SHAPMethod.TREE,
        "GradientBoostingRegressor": SHAPMethod.TREE,
        "HistGradientBoostingRegressor": SHAPMethod.TREE,
        # Tree models
        "DecisionTreeRegressor": SHAPMethod.TREE,
        "ExtraTreeRegressor": SHAPMethod.TREE,
        "ExtraTreesRegressor": SHAPMethod.TREE,
        "RandomForestRegressor": SHAPMethod.TREE,
        # Ensemble model
        "AdaBoostRegressor": SHAPMethod.PERMUTATION,
        "BaggingRegressor": SHAPMethod.PERMUTATION,
        "RidgeCV": SHAPMethod.PERMUTATION,
        "Ridge": SHAPMethod.PERMUTATION,
        # Linear models
        "LinearRegression": SHAPMethod.LINEAR,
        "ARDRegression": SHAPMethod.LINEAR,
        "MultiTaskElasticNet": SHAPMethod.LINEAR,
        "MultiTaskElasticNetCV": SHAPMethod.LINEAR,
        "MultiTaskLasso": SHAPMethod.LINEAR,
        "MultiTaskLassoCV": SHAPMethod.LINEAR,
        "PassiveAggressiveRegressor": SHAPMethod.LINEAR,
        "PoissonRegressor": SHAPMethod.LINEAR,
        "QuantileRegressor": SHAPMethod.LINEAR,
        "RANSACRegressor": SHAPMethod.LINEAR,
        "GammaRegressor": SHAPMethod.LINEAR,
        "HuberRegressor": SHAPMethod.LINEAR,
        "BayesianRidge": SHAPMethod.LINEAR,
        "SGDRegressor": SHAPMethod.LINEAR,
        "TheilSenRegressor": SHAPMethod.LINEAR,
        "TweedieRegressor": SHAPMethod.LINEAR,
        # Gaussian process
        "GaussianProcessRegressor": SHAPMethod.PERMUTATION,
        # neighbors
        "KNeighborsRegressor": SHAPMethod.PERMUTATION,
        "RadiusNeighborsRegressor": SHAPMethod.PERMUTATION,
        # Neural network
        "MLPRegressor": SHAPMethod.PERMUTATION,
    }

    def _build_explainer(
        self,
        model: SKLearnModel,
        background: ShapInput,
        shap_method: SHAPMethod,
        **kwargs,
    ) -> shap.Explainer | dict[int, dict[int, shap.Explainer]]:
        estimator = model.model
        if not isinstance(estimator, MultiOutputMixin):
            # native multioutput -> single explainer
            return self._build_explainer_sklearn(
                model_sklearn=estimator,
                background_arr=background.horizon(0),
                shap_method=shap_method,
                **kwargs,
            )

        # per-estimator explainers (MultiOutputMixin): one explainer per horizon and likelihood component. Components
        # of the same target (e.g. all parameters of a gaussian) and horizons (with `multi_models=False`) can share an
        # estimator, for which the explainer is only built once
        likelihood = model.likelihood
        n_params = likelihood.num_parameters if likelihood is not None else 1
        is_quantile_regression = type(likelihood) is QuantileRegression
        explainers = {}
        built: dict[int, shap.Explainer] = {}
        for i in range(self.n):
            explainers[i] = {}
            background_arr = background.horizon(i)
            for t_idx in range(self.n_targets_likelihood):
                target_dim, param_idx = divmod(t_idx, n_params)
                sklearn_estimator = model.get_estimator(
                    horizon=i,
                    target_dim=target_dim,
                    quantile=likelihood.quantiles[param_idx]
                    if is_quantile_regression
                    else None,
                )
                if id(sklearn_estimator) not in built:
                    built[id(sklearn_estimator)] = self._build_explainer_sklearn(
                        model_sklearn=sklearn_estimator,
                        background_arr=background_arr,
                        shap_method=shap_method,
                        **kwargs,
                    )
                explainers[i][t_idx] = built[id(sklearn_estimator)]
        return explainers

    def _get_explainer_output(self, horizon: int, t_idx: int) -> _ExplainerOutput:
        strategy = self.model.tabularizer.strategy
        if not isinstance(self.explainer, dict):
            # native multioutput
            return _ExplainerOutput(
                explainer=self.explainer,
                index=strategy.estimator_index(
                    horizon=horizon,
                    component=t_idx,
                    n_components=self.n_targets_likelihood,
                ),
                n_outputs=strategy.pred_dim * self.n_targets_likelihood,
            )

        # quantile regression uses one estimator per quantile; for all other likelihoods, the estimator natively
        # outputs all parameters of its target component
        likelihood = self.model.likelihood
        n_outputs = (
            1
            if likelihood is None or type(likelihood) is QuantileRegression
            else likelihood.num_parameters
        )
        return _ExplainerOutput(
            explainer=self.explainer[horizon][t_idx],
            index=t_idx % n_outputs,
            n_outputs=n_outputs,
        )

    @property
    def has_horizon_dependent_features(self) -> bool:
        tabularizer = self.model.tabularizer
        return (
            tabularizer.has_stepwise_future_lags
            or tabularizer.strategy.feature_row_offset(0) > 0
        )

    def _build_explainer_sklearn(
        self,
        model_sklearn,
        background_arr: np.ndarray,
        shap_method: SHAPMethod,
        **kwargs,
    ) -> shap.Explainer:
        if shap_method == SHAPMethod.TREE:
            if kwargs.get("feature_perturbation") == "interventional":
                explainer = shap.TreeExplainer(model_sklearn, background_arr, **kwargs)
            else:
                explainer = shap.TreeExplainer(model_sklearn, **kwargs)
        elif shap_method == SHAPMethod.PERMUTATION:
            explainer = shap.PermutationExplainer(
                model_sklearn.predict, background_arr, **kwargs
            )
        elif shap_method == SHAPMethod.PARTITION:
            explainer = shap.PartitionExplainer(
                model_sklearn.predict, background_arr, **kwargs
            )
        elif shap_method == SHAPMethod.KERNEL:
            explainer = shap.KernelExplainer(
                model_sklearn.predict, background_arr, keep_index=True, **kwargs
            )
        elif shap_method == SHAPMethod.LINEAR:
            explainer = shap.LinearExplainer(model_sklearn, background_arr, **kwargs)
        elif shap_method == SHAPMethod.ADDITIVE:
            explainer = shap.AdditiveExplainer(model_sklearn, background_arr, **kwargs)
        else:
            raise_log(
                ValueError(
                    f"Unknown SHAP method `'{shap_method}'`. Must be one of "
                    f"{[el.name.lower() for el in self._supported_shap_methods]}"
                )
            )

        logger.info("The SHAP method used is of type: " + str(type(explainer)))
        return explainer

    def create_shap_input(
        self,
        series: TimeSeriesLike,
        past_covariates: TimeSeriesLike | None,
        future_covariates: TimeSeriesLike | None,
        n_samples: int | None = None,
        input_type: str = "background",
    ) -> ShapInput:
        # use the fitted model's config as is: re-resolving it against the input series
        # would change the model's state
        tabularizer = self.model.tabularizer
        data = tabularizer.create_lagged_data(
            series=series,
            past_covariates=(
                past_covariates if tabularizer.has_lags(PAST_COV) else None
            ),
            future_covariates=(
                future_covariates if tabularizer.has_lags(FUTURE_COV) else None
            ),
            check_inputs=True,
            is_training=False,
        )
        times, rows = self._get_forecasts(series2seq(series), data.times)
        if not len(times):
            raise_log(
                ValueError(
                    f"The {input_type} series are too short to create at least one forecast to explain."
                )
            )
        if input_type == "background" and len(times) <= MIN_BACKGROUND_SAMPLE:
            raise_log(
                ValueError(
                    "The number of samples in the background dataset is too small to compute SHAP values."
                )
            )

        # remove the sample axis
        shap_input = ShapInput(data.features.take_sample(0), times=times, rows=rows)
        if n_samples and n_samples < len(shap_input):
            shap_input = shap_input.take(
                sklearn.utils.shuffle(
                    np.arange(len(shap_input)), n_samples=n_samples, random_state=0
                )
            )
        return shap_input

    def _get_forecasts(
        self, series: Sequence[TimeSeries], row_times: Sequence[pd.Index]
    ) -> tuple[pd.Index, np.ndarray | None]:
        """The start times and feature rows (see :class:`ShapInput`) of all forecasts, from the times (one index per
        series) of the feature rows."""
        strategy = self.model.tabularizer.strategy
        offsets = np.array([strategy.feature_row_offset(h) for h in range(self.n)])
        max_offset = offsets.max()

        rows = None
        if max_offset > 0:
            # some horizons read earlier rows, which must come from the same series; the first rows of each series
            # do not have enough history to start a forecast
            starts, n_rows = [], 0
            for series_i, times_i in zip(series, row_times):
                starts.append(np.arange(n_rows + max_offset, n_rows + len(times_i)))
                n_rows += len(times_i)
            rows = np.concatenate(starts)[:, np.newaxis] - offsets
            row_times = [times_i[max_offset:] for times_i in row_times]

        times = row_times[0]
        for times_i in row_times[1:]:
            times = times.append(times_i)
        return times, rows

    def _build_feature_names(self) -> list[str]:
        return self.model.lagged_feature_names

    @property
    def _supported_shap_methods(self) -> set[SHAPMethod]:
        return {
            SHAPMethod.TREE,
            SHAPMethod.DEEP,
            SHAPMethod.KERNEL,
            SHAPMethod.SAMPLING,
            SHAPMethod.PARTITION,
            SHAPMethod.LINEAR,
            SHAPMethod.PERMUTATION,
            SHAPMethod.ADDITIVE,
        }

    def _get_default_shap_method(self, model: SKLearnModel) -> SHAPMethod:
        actual_model = model.model
        if isinstance(actual_model, MultiOutputMixin):
            sklearn_model = actual_model.estimator
        else:
            sklearn_model = actual_model

        model_name = type(sklearn_model).__name__
        if model_name in self.default_sklearn_shap_explainers:
            shap_method = self.default_sklearn_shap_explainers[model_name]
        else:
            shap_method = SHAPMethod.KERNEL
        return shap_method

    def _validate_model(self, model: SKLearnModel) -> None:
        if not isinstance(model, SKLearnModel):
            raise_log(
                ValueError(
                    f"Invalid `model` type: `{type(model)}`. Only models of type "
                    f"`SKLearnModel` are supported."
                )
            )
