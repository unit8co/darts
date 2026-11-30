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
    ):
        """Tabularizer for tabular-based forecasting model.

        Converts time series data into lagged / tabular data that can be used for tabular-based forecasting models
        (see :meth:`create_lagged_data`).

        `Tabularizer` takes the same arguments as :class:`~darts.models.forecasting.sklearn_model.SKLearnModel`, and is
        the first argument of the public. It holds the lags of the target series, past covariates and future covariates,
        feature and label names, as well as the output chunk strategy.

        The lags are validated at creation time. Lags are bound to the components of the actual series with :meth:`fit`.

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

        Examples
        --------
        >>> from darts.utils.data.tabularization import Tabularizer
        >>> from darts.utils.timeseries_generation import linear_timeseries
        >>> series = linear_timeseries(length=10)
        >>> tabularizer = Tabularizer(lags=[-2, -1], output_chunk_length=2)
        >>> tabularizer.fit(series)
        >>> data = tabularizer.create_lagged_data(series, is_training=True)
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
        r"""
        Creates the features `X` and labels array `y` to train a lagged-variables `SKLearnModel` when
        `is_training = True`; alternatively, creates the features `X` to produce a series of prediction from an
        already-trained model when `is_training = False`. In both cases, a list of time indices corresponding to
        each generated observation is also returned.

        The lags, `output_chunk_length`, `output_chunk_shift` and `multi_models` are taken from a `tabularizer`, a
        :class:`~darts.utils.data.tabularization.Tabularizer` built with the same arguments as `SKLearnModel`.
        `tabularizer` must be fit before calling this function.

        Notes
        -----
        Instead of calling `create_lagged_data` directly, it is instead recommended that:

        - `create_lagged_training_data` be called if one wishes to create the `X` and `y` arrays
          to train an `SKLearnModel`.
        - `create_lagged_prediction_data` be called if one wishes to create the `X` array required
          to generate a prediction from an already-trained `SKLearnModel`.

        This is because both of these functions are merely wrappers around `create_lagged_data` that set
        `is_training` for you. For example, `create_lagged_prediction_data` returns only `X` and `times` as outputs,
        as opposed to returning `y` as `None` along with `X` and `times`.

        The `X` array is constructed from the lagged values of up to three separate timeseries:

        1. The `series`, which contains the target values we're trying to predict. An `SKLearnModel` that
           uses previous values of the target its predicting is referred to as *autoregressive*; please refer to
           [1]_ for further details about autoregressive timeseries models.
        2. The past covariates series, which contains values that are *not* known into the future. Unlike
           the target series, however, past covariates are *not* to be predicted by the `SKLearnModel`.
        3. The future covariates (AKA 'exogenous' covariates) series, which contains values that are known
           into the future, even beyond the data in `series` and `past_covariates`.

        With `is_training=True`, returns a :class:`~darts.utils.data.tabularization.LaggedTrainingData` instance.
        The feature matrix ``X`` has shape `(n_observations, n_lagged_features, n_samples)`, where `n_observations`
        equals either the number of time points shared between all specified series, or `max_samples_per_ts`, whichever
        is smallest. The shape of `y` is: `(n_observations, output_chunk_length, n_samples)`, if `tabularizer` uses
        `multi_models = True`, otherwise: `(n_observations, 1, n_samples)`.

        With `is_training=False`, returns a :class:`~darts.utils.data.tabularization.LaggedTrainingData`. This is
        similar to the training data instance above but without ``y`` and ``sample_weights``.

        Along the `n_lagged_features` axis, `X` has the following structure (for `\*_lags=[-2,-1]` and
        `\*_series.n_components = 2`):

        .. highlight:: md
        .. code-block:: md

            lagged_target | lagged_past_covariates | lagged_future_covariates
        ..

        where each `lagged_\*` has the following structure:

        .. highlight:: md
        .. code-block:: md

            lag_-2_comp_1_* | lag_-2_comp_2_* | lag_-1_comp_1_* | lag_-1_comp_2_*
        ..

        Along the `n_lagged_labels` axis, `y` has the following structure (for `output_chunk_length=4` and
        `series.n_components=2`):

        .. highlight:: md
        .. code-block:: md

            lag_+0_comp_1_target | lag_+0_comp_2_target | ... | lag_+3_comp_1_target | lag_+3_comp_2_target
        ..

        The target and past covariates lags of `tabularizer` must contain only values less than or equal to -1. In other
        words, one cannot use the value of either of these series at time `t` to predict the value of the target series
        at the same time `t`; this is because the values of `series` and `past_covariates` at time `t` aren't
        available at prediction time, by definition. Conversely, since the values of `future_covariates` are known into
        the future, the future covariates lags can contain negative, positive, and/or zero lag values (i.e. we *can* use
        the values of `future_covariates` at time `t` or beyond to predict the value of `series` at time `t`).

        The exact method used to construct `X` and `y` depends on whether all specified timeseries are
        of the same frequency or not:

        - If all specified timeseries are of the same frequency, `strided_moving_window` is used to extract
          contiguous time blocks from each timeseries; the lagged variables are then extracted from each window.
        - If all specified timeseries are *not* of the same frequency, then `get_shared_times` is first used
          to find those times common to all three timeseries, after which the lagged features are extracted by
          offsetting the time indices of these common times by the requested lags.

        In cases where it can be validly applied, the 'moving window' method is expected to be faster than the
        'intersecting time' method. However, in exceptional cases where only a small number of lags are being
        extracted, but the difference between the lag values is large (e.g. `lags = [-1, -1000]`), the 'moving
        window' method is expected to consume significantly more memory, since it extracts all series values
        between the maximum and minimum lags as 'windows', before actually extracting the specific requested lag values.

        In order for the lagged features of a series to be added to `X`, *both* that series and the corresponding lags
        in `tabularizer` must be specified; if a series is specified without the corresponding lags, that series will be
        ignored and not added to `X`. `X` and `y` arrays are constructed independently over the samples dimension
        (i.e. the third axis) of each series.

        If the provided series are stochastic (i.e. `series.n_samples > 1`), then an `X` and `y` array will be
        constructed for each sample; the arrays corresponding to each sample are concatenated together along the `2`nd
        axis of `X` and `y`. In other words, `create_lagged_data` is vectorized over the sample axis of the `series`,
        `past_covariates`, and `future_covariates` inputs. Importantly, if stochastic series are provided, each series
        must have the same number of samples, otherwise an error will be thrown.

        Each series input (i.e. `series`, `past_covariates`, and `future_covariates`) can be specified either as
        a single `TimeSeries`, or as a `Sequence` of `TimeSeries`; the specified series must all be of the same type,
        however (i.e. either all `TimeSeries` or all `Sequence[TimeSeries]`). If `Sequence[TimeSeries]` are specified,
        then a feature matrix `X` and labels array `y` will be constructed using the corresponding `TimeSeries` in
        each `Sequence` (i.e. the first `TimeSeries` in each `Sequence` are used to create an `X` and `y`, then
        the second `TimeSeries` in each `Sequence` are used to create an `X` and `y`, etc.). If `concatenate = True`,
        these `X`'s and `y`'s will be concatenated along the `0`th axis; otherwise, a list of `X` and `y` array will
        be returned. Note that `times` is always returned as a `Sequence[pd.Index]`, however, even when
        `concatenate = True`.

        Parameters
        ----------
        tabularizer
            A fitted :class:`~darts.utils.data.tabularization.Tabularizer` that defines the lags of the target series,
            past covariates and future covariates, `output_chunk_length`, `output_chunk_shift` and `multi_models`.
            Lags passed as a dictionary are specific to each component of the corresponding series.
        series
            The target series for the `SKLearnModel` to predict. Must be specified if `is_training = True`, or if
            `tabularizer` defines target lags. Can be specified as either a `TimeSeries` or as a `Sequence[TimeSeries]`.
        past_covariates
            Optionally, the past covariates series that the `SKLearnModel` will use as inputs. Unlike `series`,
            `past_covariates` are *not* to be predicted by the `SKLearnModel`. Can be specified as either a `TimeSeries`
            or as a `Sequence[TimeSeries]`.
        future_covariates
            Optionally, the future covariates (i.e. exogenous covariates) series that the `SKLearnModel` will use as
            inputs. Can be specified as either a `TimeSeries` or as a `Sequence[TimeSeries]`.
        is_training
            Optionally, specifies whether the constructed lagged data are to be used for training an `SKLearnModel`
            (i.e. `is_training = True`), or for generating predictions from an already-trained `SKLearnModel` (i.e.
            `is_training = False`). If `is_training = True`, `series` must be specified, the output chunk settings of
            `tabularizer` are used to build the labels, and a label array `y` is returned. Conversely, if
            `is_training = False`, the returned `y` value is `None`.
        max_samples_per_ts
            Optionally, the maximum number of samples to be drawn for training/validation; only the most recent samples
            are kept. In theory, specifying a smaller `max_samples_per_ts` should reduce computation time, especially
            in cases where many observations could be generated.
        check_inputs
            Optionally, specifies that the series inputs and `stride` should be checked for validity. Should be set to
            `False` if inputs have already been checked for validity, otherwise should be set to `True`.
        use_moving_windows
            Optionally, specifies that the 'moving window' method should be used to construct `X` and `y` if all
            provided series are of the same frequency. If `use_moving_windows = False`, the 'time intersection' method
            will always be used, even when all provided series are of the same frequency. In general, setting to `True`
            results in faster tabularization at the potential cost of higher memory usage. See Notes for further
            details. `use_moving_windows = False` is not supported when `tabularizer` has component-specific lags.
        concatenate
            Optionally, specifies that the feature and label arrays inside the returned
            :class:`~darts.utils.data.tabularization.LaggedData` should be concatenated along the sample axis instead of
            returned as sequences. When ``concatenate = False`` and ``Sequence[TimeSeries]`` inputs are provided, ``X``
            and ``y`` are lists; when ``concatenate = True``, they are single arrays. ``times`` is always a
            ``Sequence[pd.Index]``.
        sample_weight
            Optionally, some sample weights to apply to the target `series` labels. They are applied per observation,
            per label (each step in `output_chunk_length`), and per component.
            If a series or sequence of series, then those weights are used. If the weight series only have a single
            component / column, then the weights are applied globally to all components in `series`. Otherwise, for
            component-specific weights, the number of components must match those of `series`.
            If a string, then the weights are generated using built-in weighting functions. The available options are
            `"linear"` or `"exponential"` decay - the further in the past, the lower the weight. The weights are
            computed globally based on the length of the longest series in `series`. Then for each series, the weights
            are extracted from the end of the global weights. This gives a common time weighting across all series.
        stride
            The number of time steps between consecutive samples, applied starting from the end of the series. This
            should be used with caution as it might introduce bias in the forecasts.
        show_warnings
            Whether to show warnings.

        Returns
        -------
        LaggedTrainingData
            Container with feature matrix ``X``, labels ``y`` (``None`` when ``is_training=False``), observation
            times, optional ``sample_weights``, and feature/label names when ``tabularizer`` is fitted. Static covariate
            columns are included in ``X`` when ``tabularizer.use_static_covariates=True`` and the target series carry
            static covariates.

        Raises
        ------
        ValueError
            If ``tabularizer`` has not been fitted.
        ValueError
            If the specified time series do not share any times for which features (and labels if `is_training = True`)
            can be constructed.
        ValueError
            If the component-specific lags of `tabularizer` do not match the components of the corresponding series.
        ValueError
            If any of the series are too short to create features and/or labels for the requested lags and
            `output_chunk_length` values.
        ValueError
            If `series` is *not* specified when `is_training = True`, or when `tabularizer` defines target lags.
        ValueError
            If the provided series do not share the same type of `time_index` (e.g. `series` uses a
            pd.RangeIndex, but `future_covariates` uses a `pd.DatetimeIndex`).

        References
        ----------
        .. [1] https://otexts.com/fpp2/AR.html#AR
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
        return self._is_fitted

    @property
    def feature_names(self) -> list[str]:
        if not self._is_fitted or self._feature_names is None:
            raise_log(
                ValueError(
                    "`Tabularizer` must be fitted before accessing `feature_names`."
                )
            )
        return self._feature_names

    @property
    def label_names(self) -> list[str]:
        if not self._is_fitted or self._label_names is None:
            raise_log(
                ValueError(
                    "`Tabularizer` must be fitted before accessing `label_names`."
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
