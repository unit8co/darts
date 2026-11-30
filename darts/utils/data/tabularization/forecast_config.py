"""
Forecast configuration
----------------------

Configuration shared by the tabularization, model and historical-forecast layers. It owns the
parsed lags and the output-chunk strategy, and is fitted in place against concrete series.
"""

from typing import Literal, Self, overload

import numpy as np

from darts.logging import raise_log
from darts.typing import TimeSeriesLike
from darts.utils.data.tabularization.data import LaggedInferenceData, LaggedTrainingData
from darts.utils.data.tabularization.lags import (
    Lags,
)
from darts.utils.data.tabularization.output_chunk import (
    DirectOutputStrategy,
    LastStepOutputStrategy,
)
from darts.utils.data.tabularization.tabularization import (
    create_lagged_data as _create_lagged_data,
)
from darts.utils.data.tabularization.utils import (
    FUTURE_COV,
    FUTURE_LAGS_TYPE,
    LAGS_KIND_KEYS,
    LAGS_TYPE,
    PAST_COV,
    SERIES_KIND_KEYS,
    STABLE_SORT_KWARGS,
    TARGET,
    LagsKind,
)
from darts.utils.ts_utils import get_single_series


class ForecastConfig:
    def __init__(
        self,
        lags: LAGS_TYPE | None = None,
        lags_past_covariates: LAGS_TYPE | None = None,
        lags_future_covariates: FUTURE_LAGS_TYPE | None = None,
        output_chunk_length: int = 1,
        output_chunk_shift: int = 0,
        multi_models: bool | None = True,
        use_static_covariates: bool = False,
    ):
        """Configuration of a tabularized forecasting model.

        Holds the lags of the target series, past covariates and future covariates, and the output chunk
        settings (`output_chunk_length`, `output_chunk_shift` and `multi_models`). It takes the same arguments as
        :class:`~darts.models.forecasting.sklearn_model.SKLearnModel`, and is the first argument of the public
        tabularization helpers (:func:`~darts.utils.data.tabularization.create_lagged_data`,
        :func:`~darts.utils.data.tabularization.create_lagged_training_data`,
        :func:`~darts.utils.data.tabularization.create_lagged_prediction_data` and
        :func:`~darts.utils.data.tabularization.create_lagged_component_names`).

        The lags are validated when the config is created. Component-specific lags are bound to the
        components of the actual series with :meth:`fit`; the public helpers fit a copy and leave the config
        unchanged.

        Parameters
        ----------
        lags
            Lagged target `series` values used as features.
            If an integer, must be > 0. Uses the last `n=lags` past lags; e.g. `(-1, -2, ..., -lags)`, where `0`
            corresponds the first predicted time step of each sample. If `output_chunk_shift > 0`, then
            lag `-1` translates to `-1 - output_chunk_shift` steps before the first prediction step.
            If a list of integers, each value must be < 0. Uses only the specified values as lags.
            If a dictionary, the keys correspond to the `series` component names (of the first series when
            using multiple series) and the values correspond to the component lags (integer or list of integers). The
            key 'default_lags' can be used to provide default lags for un-specified components. Raises and error when
            resolving if some components are missing and the 'default_lags' key is not provided.
        lags_past_covariates
            Lagged `past_covariates` values used as features.
            If an integer, must be > 0. Uses the last `n=lags_past_covariates` past lags; e.g. `(-1, -2, ..., -lags)`,
            where `0` corresponds to the first predicted time step of each sample. If `output_chunk_shift > 0`, then
            lag `-1` translates to `-1 - output_chunk_shift` steps before the first prediction step.
            If a list of integers, each value must be < 0. Uses only the specified values as lags.
            If a dictionary, the keys correspond to the `past_covariates` component names (of the first series when
            using multiple series) and the values correspond to the component lags (integer or list of integers). The
            key 'default_lags' can be used to provide default lags for un-specified components. Raises and error when
            resolving if some components are missing and the 'default_lags' key is not provided.
        lags_future_covariates
            Lagged `future_covariates` values used as features. The lags are always relative to the first step in the
            output chunk, even when `output_chunk_shift > 0`.
            If a tuple of `(past, future)`, both values must be >= 0 and not both 0. Uses the last `n=past` past lags
            and `n=future` future lags; e.g. `(-past, -(past - 1), ..., -1, 0, 1, .... future - 1)`, where `0`
            corresponds the first predicted time step of each sample.
            If a list of integers, uses only the specified values as lags.
            If a dictionary, the keys correspond to the `future_covariates` component names (of the first series when
            using multiple series) and the values correspond to the component lags (tuple or list of integers). The key
            'default_lags' can be used to provide default lags for un-specified components. Raises and error when
            resolving if some components are missing and the 'default_lags' key is not provided.
        output_chunk_length
            Number of time steps predicted at once (per chunk) by the model. Default: ``1``.
        output_chunk_shift
            Optionally, the number of steps to shift the start of the output chunk into the future (relative to the
            input chunk end). The `lags_future_covariates` are relative to the first step in the shifted output chunk.
            Default: ``0``.
        multi_models
            If ``True``, a separate model is used for each step in the output chunk, and the labels contain all
            `output_chunk_length` steps. If ``False``, a single model predicts the last step of the output chunk, and
            the labels contain only that step. Ignored when `output_chunk_length = 1`. Default: ``True``.
        use_static_covariates
            Whether static covariates of the target series are appended to the lagged features when present.
            Default: ``False``.

        Raises
        ------
        ValueError
            If none of `lags`, `lags_past_covariates` or `lags_future_covariates` is given, or if any of them, or
            `output_chunk_length`, is invalid.

        Examples
        --------
        >>> from darts.utils.data.tabularization import ForecastConfig, create_lagged_data
        >>> from darts.utils.timeseries_generation import linear_timeseries
        >>> series = linear_timeseries(length=10)
        >>> config = ForecastConfig(lags=[-2, -1], output_chunk_length=2)
        >>> data = config.create_lagged_data(series, is_training=True)
        >>> data.X.shape, data.y.shape
        ((7, 2, 1), (7, 2, 1))
        """
        if (
            lags is None
            and lags_past_covariates is None
            and lags_future_covariates is None
        ):
            raise_log(
                ValueError(
                    f"At least one of `{LAGS_KIND_KEYS[TARGET]}`, "
                    f"`{LAGS_KIND_KEYS[PAST_COV]}` or `{LAGS_KIND_KEYS[FUTURE_COV]}` "
                    f"must be not None."
                )
            )

        self.target = None if lags is None else Lags.parse(lags, kind=TARGET)
        self.past = (
            None
            if lags_past_covariates is None
            else Lags.parse(lags_past_covariates, kind=PAST_COV)
        )
        self.future = (
            None
            if lags_future_covariates is None
            else Lags.parse(lags_future_covariates, kind=FUTURE_COV)
        )

        if self.future is not None and output_chunk_shift:
            self.future = self.future.shifted(output_chunk_shift)

        strategy_cls = (
            DirectOutputStrategy
            if (multi_models or multi_models is None) or output_chunk_length == 1
            else LastStepOutputStrategy
        )
        self.strategy = strategy_cls(output_chunk_length)
        self.output_chunk_shift = output_chunk_shift
        self.use_static_covariates = use_static_covariates

        self._is_fitted = False
        self._feature_names: list[str] | None = None
        self._label_names: list[str] | None = None
        self.static_covariates_shape: tuple[int, int] | None = None

    def fit(
        self,
        series: TimeSeriesLike,
        past_covariates: TimeSeriesLike | None = None,
        future_covariates: TimeSeriesLike | None = None,
    ) -> Self:
        """Bind lags to series components and compute feature and label names.

        Parameters
        ----------
        series
            TimeSeries or Sequence[TimeSeries] object containing the target values.
        past_covariates
            Optionally, a series or sequence of series specifying past-observed covariates
        future_covariates
            Optionally, a series or sequence of series specifying future-known covariates

        Raises
        ------
        ValueError
            If lags are defined for a variate without components, or if the component-specific lags name
            components that are not in the series or miss components without `'default_lags'`. The errors of all
            variates are reported together.
        """
        if series is None:  # pragma: no cover
            raise_log(ValueError("Target `series` must be provided."))

        lagged_feature_names: list[str] = []
        for series_, series_lags, series_type in (
            (series, self.target, "target"),
            (past_covariates, self.past, "pastcov"),
            (future_covariates, self.future, "futcov"),
        ):
            if series_lags is None:
                continue
            elif series_ is None:
                raise_log(
                    ValueError(
                        f"`{LAGS_KIND_KEYS[series_lags.kind]}` were defined, "
                        f"but no `{SERIES_KIND_KEYS[series_lags.kind]}` were provided."
                    )
                )
            series_lags.fit(series_)
            components = get_single_series(series_).components.tolist()

            if series_lags.is_component_specific:
                per_component = series_lags.fitted_component_lags
                # combine all the lags and sort them in ascending order across all the components
                comp_lags_reordered = np.concatenate([
                    np.array(per_component[comp_name], dtype=int)
                    for comp_name in components
                ]).argsort(**STABLE_SORT_KWARGS)
                tmp_lagged_feats_names = []
                for name in components:
                    tmp_lagged_feats_names += [
                        f"{name}_{series_type}_lag{lag}" for lag in per_component[name]
                    ]

                # adding feats names reordered across components
                lagged_feature_names += [
                    tmp_lagged_feats_names[idx] for idx in comp_lags_reordered
                ]
            else:
                lagged_feature_names += [
                    f"{name}_{series_type}_lag{lag}"
                    for lag in series_lags.shared
                    for name in components
                ]

        static_covariates_shape: tuple[int, int] | None = None
        if self.use_static_covariates:
            static_covs = get_single_series(series).static_covariates
            if static_covs is not None:
                static_covariates_shape = static_covs.shape
                # static covariate names
                names = static_covs.columns.tolist()
                # target components that the static covariates reference to
                comps = static_covs.index.tolist()
                lagged_feature_names += [
                    f"{name}_statcov_target_{comp}" for name in names for comp in comps
                ]
        self.static_covariates_shape = static_covariates_shape

        self._feature_names = lagged_feature_names
        self._label_names: list[str] = [
            f"{name}_target_hrz{lag}"
            for lag in range(self.output_chunk_length)
            for name in get_single_series(series).components.tolist()
        ]
        self._is_fitted = True
        return self

    @overload
    def create_lagged_data(
        self,
        series: TimeSeriesLike,
        past_covariates: TimeSeriesLike | None = None,
        future_covariates: TimeSeriesLike | None = None,
        *,
        is_training: Literal[True] = True,
        max_samples_per_ts: int | None = None,
        check_inputs: bool = True,
        use_moving_windows: bool = True,
        concatenate: bool = True,
        sample_weight: str | TimeSeriesLike | None = None,
        stride: int = 1,
        show_warnings: bool = True,
    ) -> LaggedTrainingData: ...

    @overload
    def create_lagged_data(
        self,
        series: TimeSeriesLike,
        past_covariates: TimeSeriesLike | None = None,
        future_covariates: TimeSeriesLike | None = None,
        *,
        is_training: Literal[False],
        max_samples_per_ts: int | None = None,
        check_inputs: bool = True,
        use_moving_windows: bool = True,
        concatenate: bool = True,
        sample_weight: str | TimeSeriesLike | None = None,
        stride: int = 1,
        show_warnings: bool = True,
    ) -> LaggedInferenceData: ...

    @overload
    def create_lagged_data(
        self,
        series: TimeSeriesLike,
        past_covariates: TimeSeriesLike | None = None,
        future_covariates: TimeSeriesLike | None = None,
        *,
        is_training: bool = True,
        max_samples_per_ts: int | None = None,
        check_inputs: bool = True,
        use_moving_windows: bool = True,
        concatenate: bool = True,
        sample_weight: str | TimeSeriesLike | None = None,
        stride: int = 1,
        show_warnings: bool = True,
    ) -> LaggedTrainingData | LaggedInferenceData: ...

    def create_lagged_data(
        self,
        series: TimeSeriesLike,
        past_covariates: TimeSeriesLike | None = None,
        future_covariates: TimeSeriesLike | None = None,
        *,
        is_training: bool = True,
        max_samples_per_ts: int | None = None,
        check_inputs: bool = True,
        use_moving_windows: bool = True,
        concatenate: bool = True,
        sample_weight: str | TimeSeriesLike | None = None,
        stride: int = 1,
        show_warnings: bool = True,
    ) -> LaggedTrainingData | LaggedInferenceData:
        return _create_lagged_data(
            config=self,
            series=series,
            past_covariates=past_covariates,
            future_covariates=future_covariates,
            max_samples_per_ts=max_samples_per_ts,
            check_inputs=check_inputs,
            use_moving_windows=use_moving_windows,
            is_training=is_training,
            concatenate=concatenate,
            sample_weight=sample_weight,
            stride=stride,
            show_warnings=show_warnings,
        )

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def feature_names(self) -> list[str]:
        if not self._is_fitted or self._feature_names is None:
            raise_log(
                ValueError(
                    "`ForecastConfig` must be fitted before accessing `feature_names`."
                )
            )
        return self._feature_names

    @property
    def label_names(self) -> list[str]:
        if not self._is_fitted or self._label_names is None:
            raise_log(
                ValueError(
                    "`ForecastConfig` must be fitted before accessing `label_names`."
                )
            )
        return self._label_names

    @property
    def output_chunk_length(self) -> int:
        return self.strategy.output_chunk_length

    @property
    def multi_models(self) -> bool:
        return isinstance(self.strategy, DirectOutputStrategy)

    def lags_for(self, kind: LagsKind) -> Lags | None:
        """The parsed lags of ``kind``, or ``None`` when they were not defined."""
        if kind == TARGET:
            return self.target
        if kind == PAST_COV:
            return self.past
        if kind == FUTURE_COV:
            return self.future
        raise_log(ValueError(f"Unknown lags kind: {kind!r}."))

    def extreme_lags(self, kind: LagsKind) -> tuple[int, int] | None:
        lags = self.lags_for(kind)
        return None if lags is None else lags.extreme_lags

    def fitted_component_lags(
        self, kind: LagsKind
    ) -> dict[str, tuple[int, ...]] | None:
        lags = self.lags_for(kind)
        return None if lags is None else lags.fitted_component_lags

    def is_component_specific(self, kind: LagsKind) -> bool:
        lags = self.lags_for(kind)
        return False if lags is None else lags.is_component_specific

    def has_lags(self, kind: LagsKind) -> bool:
        return self.lags_for(kind) is not None
