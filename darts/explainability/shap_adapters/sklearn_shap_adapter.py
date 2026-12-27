"""
SKLearnModel Adapter for SHAP Explainer
---------------------------------------
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import shap
import sklearn

from darts.explainability.shap_adapters.shap_adapter import (
    MIN_BACKGROUND_SAMPLE,
    DartsShapExplanation,
    ShapAdapter,
    SHAPMethod,
)
from darts.logging import get_logger, raise_log
from darts.models.forecasting.sklearn_model import SKLearnModel
from darts.typing import TimeSeriesLike
from darts.utils.data.tabularization.utils import FUTURE_COV, PAST_COV
from darts.utils.likelihood_models.sklearn import QuantileRegression
from darts.utils.multioutput import MultiOutputMixin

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
        background_arr: np.ndarray,
        shap_method: SHAPMethod,
        **kwargs,
    ) -> shap.Explainer | dict[int, dict[int, shap.Explainer]]:
        estimator = model.model
        if not isinstance(estimator, MultiOutputMixin):
            # native multioutput -> single explainer
            return self._build_explainer_sklearn(
                model_sklearn=estimator,
                background_arr=background_arr,
                shap_method=shap_method,
                **kwargs,
            )

        # per-estimator explainers (MultiOutputMixin): one explainer per horizon and likelihood component. Components
        # of the same target can share an estimator (e.g. all parameters of a gaussian), which is only built once
        likelihood = model.likelihood
        n_params = likelihood.num_parameters if likelihood is not None else 1
        is_quantile_regression = type(likelihood) is QuantileRegression
        explainers = {}
        built: dict[int, shap.Explainer] = {}
        for i in range(self.n):
            explainers[i] = {}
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

    def shap_explanations(
        self,
        foreground_arr: np.ndarray,
        foreground_times: pd.Index,
        horizons: Sequence[int],
        target_components: Sequence[str],
        **kwargs,
    ) -> dict[int, dict[str, DartsShapExplanation]]:
        if not isinstance(self.explainer, dict):
            # native multioutput models are explained by the base adapter
            return super().shap_explanations(
                foreground_arr=foreground_arr,
                foreground_times=foreground_times,
                horizons=horizons,
                target_components=target_components,
                **kwargs,
            )

        # an explainer is run once, even if it is shared by several horizons (e.g. recursive models) or components
        explained: dict[int, shap.Explanation] = {}
        explanations = {}
        for h in horizons:
            tmp_n = {}
            for t_idx, t in enumerate(self.target_components_likelihood):
                if t not in target_components:
                    continue
                explainer = self.explainer[h - 1][t_idx]
                if id(explainer) not in explained:
                    explained[id(explainer)] = explainer(foreground_arr, **kwargs)
                explanation = explained[id(explainer)]
                values, base_values = self._likelihood_output(explanation, t_idx)
                tmp_n[t] = DartsShapExplanation(
                    values=values,
                    data=explanation.data,
                    base_values=base_values.ravel(),
                    feature_names=self.feature_names,
                    time_index=foreground_times,
                )
            explanations[h] = tmp_n
        return explanations

    def _likelihood_output(
        self, explanation: shap.Explanation, t_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns the SHAP values and base values of likelihood component ``t_idx`` from the explanation of its
        estimator."""
        likelihood = self.model.likelihood
        n_params = likelihood.num_parameters if likelihood is not None else 1
        values, base_values = explanation.values, explanation.base_values
        # quantile regression estimators (one per quantile) and single-parameter estimators have a single output
        if n_params == 1 or type(likelihood) is QuantileRegression:
            return values, base_values

        # the estimator natively outputs all `n_params` parameters of its target component:
        # `values`: (E, F, n_params); `base_values`: (E, n_params)
        if values.ndim != 3 or values.shape[-1] != n_params:
            raise_log(
                ValueError(
                    "The SHAP explainer did not return one set of values per likelihood parameter: expected "
                    f"{n_params} parameters per target component, but got values of shape {values.shape}. Use "
                    "`shap_method='permutation'` to explain all likelihood parameters."
                )
            )
        param_idx = t_idx % n_params
        return values[:, :, param_idx], base_values[:, param_idx]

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
    ) -> tuple[np.ndarray, pd.Index]:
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
        indexes = data.times
        # Remove sample axis:
        X = data.X[:, :, 0]

        if input_type == "background" and len(X) <= MIN_BACKGROUND_SAMPLE:
            raise_log(
                ValueError(
                    "The number of samples in the background dataset is too small to compute SHAP values."
                )
            )

        index_complete = indexes[0]
        for index_i in indexes[1:]:
            index_complete = index_complete.append(index_i)

        if n_samples:
            X, index_complete = _sample_arrays(X, index_complete, n_samples=n_samples)

        return X, index_complete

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

        if not model.multi_models:
            raise_log(
                ValueError(
                    "Invalid `multi_models` value `False`. Currently, "
                    "ShapExplainer only supports SKLearnModels "
                    "with `multi_models=True`."
                )
            )

        if model.tabularizer.has_stepwise_future_lags:
            raise_log(
                ValueError(
                    "Invalid `lags_future_covariates_stepwise` value. Currently, "
                    "ShapExplainer does not support SKLearnModels with "
                    "step-wise future covariates lags."
                )
            )


def _sample_arrays(*arrays, n_samples: int | None = None):
    """Shuffle arrays in a consistent way.

    Parameters
    ----------
    *arrays
        Sequence of indexable data-structures.
    n_samples
        Number of samples to generate. If left to None the arrays are returned as is.
        If smaller than the length of the first array, returns a subsample of size `n_samples` per array.
    """

    if n_samples is None:
        return arrays

    over_count = n_samples >= arrays[0].shape[0]
    if over_count:
        return arrays
    return sklearn.utils.shuffle(*arrays, n_samples=n_samples, random_state=0)
