"""
Output-chunk strategies
-----------------------

Strategies that define how a forecast horizon and target components map to the estimators
of a multi-output model. They are model independent so they can be reused by ``get_estimator()`` and the optimized
historical forecasts.
"""

from abc import ABC, abstractmethod

from darts.logging import raise_log


class OutputChunkStrategy(ABC):
    def __init__(
        self,
        output_chunk_length: int,
        pred_dim: int,
        feature_lag_offset: int,
        name: str,
    ):
        """Output Chunk Strategy.

        Defines which estimators a ``SKLearnModel`` fits for the steps in ``output_chunk_length``, and how
        they are used to predict an output chunk. The strategy only affects a single output chunk: for
        ``n > output_chunk_length``, all strategies predict auto-regressively, by feeding back their
        own predictions.

        Parameters
        ----------
        output_chunk_length
            Number of time steps in the output chunk. Valid ``horizon`` arguments to
            :meth:`estimator_index` lie in ``[0, output_chunk_length - 1]``.
        pred_dim
            Number of target time steps predicted at once by each underlying estimator (equals
            ``output_chunk_length`` for :class:`DirectOutputStrategy`, ``1`` for :class:`LastStepOutputStrategy`).
        feature_lag_offset
            Offset subtracted from covariate lags and added to lookback when aligning lagged
            features with training labels and during autoregressive prediction (``0`` for
            :class:`DirectOutputStrategy`, ``output_chunk_length - 1`` for :class:`LastStepOutputStrategy`).
        name
            Short strategy identifier (e.g. ``"direct"`` or ``"last_step"``), used to derive
            settings such as ``multi_models``.
        """
        if not isinstance(output_chunk_length, int) or isinstance(
            output_chunk_length, bool
        ):
            raise_log(
                ValueError(
                    "`output_chunk_length` must be a positive integer greater than 0. "
                    f"Given: {output_chunk_length}."
                ),
            )
        if output_chunk_length < 1:
            raise_log(
                ValueError(
                    "`output_chunk_length` must be a positive integer greater than 0. "
                    f"Given: {output_chunk_length}."
                ),
            )
        self.output_chunk_length = output_chunk_length
        self.pred_dim = pred_dim
        self.feature_lag_offset = feature_lag_offset
        self.name = name

    @property
    @abstractmethod
    def estimator_horizons(self) -> range:
        """The steps in the output chunk that the estimators are trained to predict.

        Step-wise future covariates lags are relative to these steps: the features of the estimators for step
        ``h`` read the step-wise components ``h`` steps after the first step of the output chunk.
        """

    @abstractmethod
    def feature_row_offset(self, horizon: int) -> int:
        """How many rows before the row of a forecast's start time the features to predict ``horizon`` are located.

        Assumes consecutive feature rows (one per time step).

        Parameters
        ----------
        horizon
            The index of the forecasting point within ``output_chunk_length``.
        """

    def estimator_index(
        self,
        horizon: int,
        component: int,
        n_components: int,
        param_index: int = 0,
        n_params: int = 1,
    ) -> int:
        """Index of the estimator for ``horizon`` and ``component``.

        Parameters
        ----------
        horizon
            The index of the forecasting point within ``output_chunk_length``.
        component
            The index of the target component.
        n_components
            The number of target components fit by the model.
        param_index
            Index of the distributional parameter.
        n_params
            Number of distributional parameters fitted per target component and output horizon
            (for example, one per quantile when using quantile regression).
        """
        self._validate_horizon(horizon)
        self._validate_component(component, n_components)
        return self._estimator_index(
            horizon=horizon,
            component=component,
            n_components=n_components,
            param_index=param_index,
            n_params=n_params,
        )

    @abstractmethod
    def _estimator_index(
        self,
        horizon: int,
        component: int,
        n_components: int,
        param_index: int = 0,
        n_params: int = 1,
    ) -> int:
        pass

    def _validate_n_components(self, n_components: int) -> None:
        if not isinstance(n_components, int) or isinstance(n_components, bool):
            raise_log(
                ValueError(
                    f"`n_components` must be a positive integer. Given: {n_components}."
                ),
            )
        if n_components < 1:
            raise_log(
                ValueError(
                    f"`n_components` must be a positive integer. Given: {n_components}."
                ),
            )

    def _validate_horizon(self, horizon: int) -> None:
        if not isinstance(horizon, int) or isinstance(horizon, bool):
            raise_log(
                ValueError(
                    f"`horizon` must be an integer in `[0, {self.output_chunk_length - 1}]`; "
                    f"received {horizon}."
                ),
            )
        if not 0 <= horizon < self.output_chunk_length:
            raise_log(
                ValueError(
                    f"`horizon` must be in `[0, {self.output_chunk_length - 1}]`; "
                    f"received {horizon}."
                ),
            )

    def _validate_component(self, component: int, n_components: int) -> None:
        self._validate_n_components(n_components)
        if not isinstance(component, int) or isinstance(component, bool):
            raise_log(
                ValueError(
                    f"`component` must be an integer in `[0, {n_components - 1}]`; "
                    f"received {component}."
                ),
            )
        if not 0 <= component < n_components:
            raise_log(
                ValueError(
                    f"`component` must be in `[0, {n_components - 1}]`; "
                    f"received {component}."
                ),
            )


class DirectOutputStrategy(OutputChunkStrategy):
    def __init__(self, output_chunk_length: int):
        """Direct Output Strategy.

        Fits one independent estimator per step in ``output_chunk_length`` and target component
        (``multi_models=True``).

        - Fit: the estimator for step ``i`` is trained to predict the target at position ``i`` of the
          output chunk.
        - Predict: all steps in the output chunk are predicted at once from the same lagged features,
          each by its own estimator.

        Parameters
        ----------
        output_chunk_length : int
            The length of the output chunk.
        """
        super().__init__(
            output_chunk_length=output_chunk_length,
            pred_dim=output_chunk_length,
            feature_lag_offset=0,
            name="direct",
        )

    @property
    def estimator_horizons(self) -> range:
        return range(self.output_chunk_length)

    def feature_row_offset(self, horizon: int) -> int:
        self._validate_horizon(horizon)
        return 0

    def _estimator_index(
        self,
        horizon: int,
        component: int,
        n_components: int,
        param_index: int = 0,
        n_params: int = 1,
    ) -> int:
        base = horizon * n_components + component
        return base * n_params + param_index


class LastStepOutputStrategy(OutputChunkStrategy):
    def __init__(self, output_chunk_length: int):
        """Last-Step Output Strategy.

        Fits a single estimator per target component, shared by all steps in ``output_chunk_length``
        (``multi_models=False``).

        - Fit: the estimator is only trained to predict the target at the last position of the output
          chunk ``output_chunk_length - 1``.
        - Predict: each step ``i`` is predicted by the same estimator, with the feature lags shifted back
          by ``output_chunk_length - 1 - i`` steps. Earlier steps use older input data, and none of the
          steps depend on each other's predictions.

        Parameters
        ----------
        output_chunk_length : int
            The length of the output chunk.
        """
        super().__init__(
            output_chunk_length=output_chunk_length,
            pred_dim=1,
            feature_lag_offset=output_chunk_length - 1,
            name="last_step",
        )

    @property
    def estimator_horizons(self) -> range:
        return range(self.output_chunk_length - 1, self.output_chunk_length)

    def feature_row_offset(self, horizon: int) -> int:
        self._validate_horizon(horizon)
        return self.output_chunk_length - 1 - horizon

    def _estimator_index(
        self,
        horizon: int,
        component: int,
        n_components: int,
        param_index: int = 0,
        n_params: int = 1,
    ) -> int:
        return component * n_params + param_index


# TODO: Add `ChainedOutputStrategy` for dir rec models
