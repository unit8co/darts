"""
Tabularizer
-----------

Tabularizer for tabular-based forecasting models.
"""

from typing import Literal, Self, overload

import numpy as np

from darts.logging import raise_log
from darts.typing import TimeSeriesLike
from darts.utils.data.tabularization.data import LaggedInferenceData, LaggedTrainingData
from darts.utils.data.tabularization.lags import (
    Lags,
    _normalize_stepwise,
)
from darts.utils.data.tabularization.output_chunk import (
    DirectOutputStrategy,
    LastStepOutputStrategy,
)
from darts.utils.data.tabularization.tabularization import (
    create_lagged_data as _create_lagged_data,
)
from darts.utils.data.tabularization.utils import (
    _STEPWISE_ARG_NAME,
    FUTURE_COV,
    FUTURE_LAGS_STEPWISE_TYPE,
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


class Tabularizer:
    def __init__(
        self,
        lags: LAGS_TYPE | None = None,
        lags_past_covariates: LAGS_TYPE | None = None,
        lags_future_covariates: FUTURE_LAGS_TYPE | None = None,
        output_chunk_length: int = 1,
        output_chunk_shift: int = 0,
        multi_models: bool | None = True,
        use_static_covariates: bool = False,
        lags_future_covariates_stepwise: FUTURE_LAGS_STEPWISE_TYPE = False,
    ):
        """Tabularizer for tabular forecasting models.

        Converts time series into lagged / tabular features ``X`` and labels ``y`` (see :meth:`create_lagged_data`).
        It is used by all :class:`~darts.models.forecasting.sklearn_model.SKLearnModel` models, and takes the same
        lag and output chunk arguments.

        The lags are validated at creation. :meth:`fit` binds them to the components of the actual series and
        generates the feature and label names. The tabularizer must be fitted before calling
        :meth:`create_lagged_data`.

        Parameters
        ----------
        lags
            Lagged target `series` values used as features.
            If an integer, must be > 0. Uses the last `n=lags` past lags; e.g. `(-1, -2, ..., -lags)`, where `0`
            corresponds to the first predicted time step of each sample. If `output_chunk_shift > 0`, then
            lag `-1` translates to `-1 - output_chunk_shift` steps before the first prediction step.
            If a list of integers, each value must be < 0. Uses only the specified values as lags.
            If a dictionary, the keys correspond to the `series` component names (of the first series when
            using multiple series) and the values correspond to the component lags (integer or list of integers). The
            key 'default_lags' can be used to provide default lags for un-specified components. Raises an error when
            resolving if some components are missing and the 'default_lags' key is not provided.
        lags_past_covariates
            Lagged `past_covariates` values used as features.
            If an integer, must be > 0. Uses the last `n=lags_past_covariates` past lags; e.g. `(-1, -2, ..., -lags)`,
            where `0` corresponds to the first predicted time step of each sample. If `output_chunk_shift > 0`, then
            lag `-1` translates to `-1 - output_chunk_shift` steps before the first prediction step.
            If a list of integers, each value must be < 0. Uses only the specified values as lags.
            If a dictionary, the keys correspond to the `past_covariates` component names (of the first series when
            using multiple series) and the values correspond to the component lags (integer or list of integers). The
            key 'default_lags' can be used to provide default lags for un-specified components. Raises an error when
            resolving if some components are missing and the 'default_lags' key is not provided.
        lags_future_covariates
            Lagged `future_covariates` values used as features. The lags are always relative to the first step in the
            output chunk, even when `output_chunk_shift > 0`.
            If a tuple of `(past, future)`, both values must be >= 0 and not both 0. Uses the last `n=past` past lags
            and `n=future` future lags; e.g. `(-past, -(past - 1), ..., -1, 0, 1, .... future - 1)`, where `0`
            corresponds to the first predicted time step of each sample.
            If a list of integers, uses only the specified values as lags.
            If a dictionary, the keys correspond to the `future_covariates` component names (of the first series when
            using multiple series) and the values correspond to the component lags (tuple or list of integers). The key
            'default_lags' can be used to provide default lags for un-specified components. Raises an error when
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
            Whether to append the static covariates of the target series to the lagged features (if the series
            have static covariates). Default: ``False``.
        lags_future_covariates_stepwise
            Whether the `lags_future_covariates` of a component are relative to the step forecasted by each
            estimator ("step-wise" lags) instead of the first predicted time step of the sample. Only effective
            with ``output_chunk_length > 1``. If a dictionary, the keys correspond to the `future_covariates`
            component names and the values are booleans; omitted components default to ``False``, and the optional
            key ``'default_lags'`` sets the default for all remaining components. Requires `lags_future_covariates`
            to be set. With ``multi_models=False``, step-wise lags are equivalent to shifting the lags of the
            flagged components by ``output_chunk_length - 1``. Feature names (and estimator feature importances)
            keep the base ``lag`` label, interpreted as ``horizon + lag`` for the estimator of ``horizon``.
            Default: ``False``.

        Examples
        --------
        >>> from darts.utils.data.tabularization import Tabularizer
        >>> from darts.utils.timeseries_generation import linear_timeseries
        >>> series = linear_timeseries(length=10)
        >>> tabularizer = Tabularizer(lags=[-2, -1], output_chunk_length=2).fit(series)
        >>> data = tabularizer.create_lagged_data(series)
        >>> data.X.shape, data.y.shape
        ((7, 2, 1), (7, 2, 1))
        >>> data.feature_names, data.label_names
        (['linear_target_lag-2', 'linear_target_lag-1'], ['linear_target_hrz0', 'linear_target_hrz1'])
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

        normalized_stepwise = _normalize_stepwise(lags_future_covariates_stepwise)
        if lags_future_covariates is None and normalized_stepwise is not False:
            raise_log(
                ValueError(
                    f"`{_STEPWISE_ARG_NAME}` requires "
                    f"`{LAGS_KIND_KEYS[FUTURE_COV]}` to be not None."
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
            else Lags.parse(
                lags_future_covariates, kind=FUTURE_COV, stepwise=normalized_stepwise
            )
        )

        if self.future is not None and output_chunk_shift:
            self.future = self.future.shifted(output_chunk_shift)

        strategy_cls = (
            DirectOutputStrategy
            if (multi_models or multi_models is None) or output_chunk_length == 1
            else LastStepOutputStrategy
        )
        self.strategy = strategy_cls(output_chunk_length)

        self._deferred_last_step_future: Lags | None = None
        if (
            self.future is not None
            and self.future.has_stepwise
            and isinstance(self.strategy, LastStepOutputStrategy)
        ):
            # A single estimator predicts the last step of the output chunk, so step-wise lags
            # collapse to a constant shift of the flagged components by `output_chunk_length - 1`.
            if self.future.stepwise_shared is not None:
                self.future = self.future.shifted(
                    self.strategy.feature_lag_offset,
                    clear_stepwise=True,
                )
            else:
                # Component-specific step-wise flags: defer the selective shift until `fit()` binds
                # the actual component names.
                self._deferred_last_step_future = self.future

        self.output_chunk_shift = output_chunk_shift
        self.use_static_covariates = use_static_covariates

        self._is_fitted = False
        self._feature_names: list[str] | None = None
        self._label_names: list[str] | None = None
        self._lagged_indices: tuple | None = None
        self.static_covariates_shape: tuple[int, int] | None = None

    def fit(
        self,
        series: TimeSeriesLike,
        past_covariates: TimeSeriesLike | None = None,
        future_covariates: TimeSeriesLike | None = None,
    ) -> Self:
        """Fits the tabularizer in place.

        Binds the lags to the components of the series and generates the feature and label names. Only the
        components (and static covariates) of the first series are used, so the series can be the same as those
        passed to :meth:`create_lagged_data`, or just a representative single series.

        Parameters
        ----------
        series
            The target series (or sequence of series).
        past_covariates
            Optionally, the past covariates series (or sequence of series). Required if `lags_past_covariates`
            were given.
        future_covariates
            Optionally, the future covariates series (or sequence of series). Required if `lags_future_covariates`
            were given.

        Returns
        -------
        Tabularizer
            The fitted tabularizer (itself).

        Raises
        ------
        ValueError
            If lags were given for covariates that were not passed, or if the component-specific lags refer to
            components that are not in the series, or are missing components without ``'default_lags'``.
        """
        if series is None:  # pragma: no cover
            raise_log(ValueError("Target `series` must be provided."))

        self._lagged_indices = None
        if self._deferred_last_step_future is not None:
            self.future = self._deferred_last_step_future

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
            if (
                series_lags.kind == FUTURE_COV
                and self._deferred_last_step_future is not None
                and series_lags.has_stepwise
            ):
                # Collapsing component-specific step-wise flags under LastStepOutputStrategy turns
                # shared future lags into component-specific lags (one shifted lag tuple per component).
                self.future = series_lags.shifted(
                    self.strategy.feature_lag_offset,
                    stepwise_only=True,
                    clear_stepwise=True,
                )
                series_lags = self.future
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
        r"""Creates the tabular (lagged) data from the series.

        With ``is_training=True``, creates the features ``X`` and labels ``y`` to train a tabular model. With
        ``is_training=False``, creates only the features ``X`` to predict with an already trained model. The lags,
        `output_chunk_length`, `output_chunk_shift` and `multi_models` are taken from the tabularizer, which must be
        fitted beforehand (see :meth:`fit`).

        **Features** ``X`` have shape ``(n_rows, n_features, n_samples)``. Each row holds the features to predict one
        output chunk, and is built from the lagged values of (in this order, if lags were defined for them):

        1. the target `series`,
        2. the `past_covariates` (only known up until the end of the input window),
        3. the `future_covariates` (also known into the future, so lags can be ``>= 0``),
        4. the static covariates of `series` (if ``use_static_covariates=True``).

        Within each series, the features are ordered by lag first, then by component; e.g. for lags ``[-2, -1]`` and
        two components: ``comp0_lag-2 | comp1_lag-2 | comp0_lag-1 | comp1_lag-1``. With component-specific lags, all
        the lags of the series are sorted together (ascending), keeping the component order for equal lags. See
        :attr:`feature_names`.

        **Labels** ``y`` have shape ``(n_rows, n_labels, n_samples)``. With ``multi_models=True``,
        ``n_labels = output_chunk_length * n_components``, ordered by horizon first, then by component; e.g.
        ``comp0_hrz0 | comp1_hrz0 | comp0_hrz1 | comp1_hrz1``. With ``multi_models=False``, only the last step of the
        output chunk is used as label, and ``n_labels = n_components``.

        The rows are built for each sample of (stochastic) series independently and stacked along the last axis.
        All series of the same type must have the same number of components and samples.

        **Multiple series**: The data is created for each series (tuple of target and covariates at the same position)
        independently. With ``concatenate=True``, the arrays of all series are concatenated along the first axis.
        Otherwise, ``X``, ``y`` and ``sample_weights`` are lists with one array per series. ``times`` is always a list
        with one index per series.

        If all series of a tuple share the same frequency, the data is extracted with fast strided moving windows.
        Otherwise, it falls back to intersecting the time indices. Moving windows consume more memory for sparse lags
        with large gaps (e.g. ``lags=[-1000, -1]``) since they extract all values between the minimum and maximum lags.

        Parameters
        ----------
        series
            The target series (or sequence of series).
        past_covariates
            Optionally, the past covariates series (or sequence of series). Required if the tabularizer has past
            covariates lags.
        future_covariates
            Optionally, the future covariates series (or sequence of series). Required if the tabularizer has future
            covariates lags.
        is_training
            Whether to create the data for training (features and labels) or inference (features only). With
            ``is_training=False``, the rows also include the forecasts that start after the end of `series`
            (as far as the covariates allow).
        max_samples_per_ts
            Optionally, the maximum number of rows to create per series. Only the most recent rows are kept.
        check_inputs
            Whether to check that the series are long enough, and that `stride` is valid. Only disable it if the
            inputs have already been validated.
        use_moving_windows
            Whether to use the faster strided moving windows to extract the lagged values, when all series of a tuple
            share the same frequency. If ``False``, always uses the time intersection method. ``False`` is not
            supported with component-specific lags.
        concatenate
            Whether to concatenate the arrays of all series along the first axis, or return a list with one array per
            series.
        sample_weight
            Optionally, some sample weights to apply to the labels (per row, per label, and per component). Only
            effective with ``is_training=True``.
            If a series or sequence of series, then those weights are used. If the weight series only have a single
            component / column, then the weights are applied globally to all components in `series`. Otherwise, for
            component-specific weights, the number of components must match those of `series`.
            If a string, then the weights are generated using built-in weighting functions. The available options are
            `"linear"` or `"exponential"` decay - the further in the past, the lower the weight. The weights are
            computed globally based on the length of the longest series in `series`. Then for each series, the weights
            are extracted from the end of the global weights. This gives a common time weighting across all series.
        stride
            The number of time steps between consecutive rows, applied starting from the end of the series.
        show_warnings
            Whether to show warnings.

        Returns
        -------
        LaggedTrainingData
            With ``is_training=True``, a :class:`~darts.utils.data.tabularization.data.LaggedTrainingData` holding
            ``X``, ``y``, ``times``, ``sample_weights`` (``None`` if not given), ``feature_names`` and
            ``label_names``.
        LaggedInferenceData
            With ``is_training=False``, a :class:`~darts.utils.data.tabularization.data.LaggedInferenceData` holding
            ``X``, ``times``, ``feature_names`` and ``label_names``.

        Raises
        ------
        ValueError
            If the tabularizer is not fitted.
        ValueError
            If the series for which lags were defined are not given, if the number of series or components differ
            between the inputs, or if the series do not share the same type of time index.
        ValueError
            If the component-specific lags do not match the components of the series.
        ValueError
            If the series are too short or do not share enough time steps to create at least one row.

        Examples
        --------
        >>> from darts.utils.data.tabularization import Tabularizer
        >>> from darts.utils.timeseries_generation import linear_timeseries
        >>> series = linear_timeseries(length=10)
        >>> tabularizer = Tabularizer(lags=[-2, -1], output_chunk_length=2).fit(series)
        >>> train_data = tabularizer.create_lagged_data(series)
        >>> train_data.X.shape, train_data.y.shape
        ((7, 2, 1), (7, 2, 1))
        >>> pred_data = tabularizer.create_lagged_data(series, is_training=False)
        >>> pred_data.X.shape
        (9, 2, 1)
        """
        return _create_lagged_data(
            tabularizer=self,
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
        """Whether the tabularizer has been fitted."""
        return self._is_fitted

    @property
    def feature_names(self) -> list[str]:
        """The names of the features in ``X``, in the order of the columns.

        The names follow the pattern ``"{component}_{type}_lag{lag}"``, with type one of ``"target"``,
        ``"pastcov"``, ``"futcov"``. The static covariates are named
        ``"{static_covariate}_statcov_target_{component}"``.
        Only available after :meth:`fit`.
        """
        if not self._is_fitted or self._feature_names is None:
            raise_log(
                ValueError(
                    "`Tabularizer` must be fitted before accessing `feature_names`."
                )
            )
        return self._feature_names

    @property
    def label_names(self) -> list[str]:
        """The names of the labels for every step in the output chunk.

        The names follow the pattern ``"{component}_target_hrz{step}"``, for all steps in
        ``range(output_chunk_length)``. Only available after :meth:`fit`.
        """
        if not self._is_fitted or self._label_names is None:
            raise_log(
                ValueError(
                    "`Tabularizer` must be fitted before accessing `label_names`."
                )
            )
        return self._label_names

    @property
    def output_chunk_length(self) -> int:
        """The number of time steps predicted at once."""
        return self.strategy.output_chunk_length

    @property
    def multi_models(self) -> bool:
        """Whether one model is used per step in the output chunk (``True``), or a single model for the last
        step (``False``)."""
        return isinstance(self.strategy, DirectOutputStrategy)

    def lags_for(self, kind: LagsKind) -> Lags | None:
        """The parsed lags of `kind` (one of ``"target"``, ``"past"``, ``"future"``), or ``None`` if not
        defined."""
        if kind == TARGET:
            return self.target
        if kind == PAST_COV:
            return self.past
        if kind == FUTURE_COV:
            return self.future
        raise_log(ValueError(f"Unknown lags kind: {kind!r}."))

    @property
    def has_stepwise_future_lags(self) -> bool:
        """Whether at least one future covariate component uses per-horizon step-wise lags."""
        return (
            isinstance(self.strategy, DirectOutputStrategy)
            and self.output_chunk_length > 1
            and self.future is not None
            and self.future.has_stepwise
        )

    def extreme_lags(self, kind: LagsKind) -> tuple[int, int] | None:
        """The minimum and maximum lag of `kind`, or ``None`` if not defined."""
        lags = self.lags_for(kind)
        if lags is None:
            return None
        if kind == FUTURE_COV and self.output_chunk_length > 1 and lags.has_stepwise:
            return lags.extreme_lags_with_horizon_offset(self.output_chunk_length - 1)
        return lags.extreme_lags

    def fitted_component_lags(
        self, kind: LagsKind
    ) -> dict[str, tuple[int, ...]] | None:
        """The lags of `kind` per component of the fitted series, or ``None`` if not defined."""
        lags = self.lags_for(kind)
        return None if lags is None else lags.fitted_component_lags

    @property
    def fitted_component_stepwise(self) -> dict[str, bool] | None:
        """Whether each fitted future covariate component uses step-wise lags, or ``None`` if no future lags."""
        return None if self.future is None else self.future.fitted_component_stepwise

    def is_component_specific(self, kind: LagsKind) -> bool:
        """Whether the lags of `kind` are component-specific.

        Note that with ``multi_models=False``, shared ``lags_future_covariates`` and component-specific
        ``lags_future_covariates_stepwise``, collapsing the step-wise shift in :meth:`fit` promotes
        the future lags to component-specific lags when at least one fitted component is flagged.
        """
        lags = self.lags_for(kind)
        return False if lags is None else lags.is_component_specific

    def has_lags(self, kind: LagsKind) -> bool:
        """Whether lags of `kind` were defined."""
        return self.lags_for(kind) is not None
