"""
Lags for tabularization
-----------------------

Semantic layer for the lags of a tabularized model.
"""

from collections.abc import Callable, Mapping
from typing import Any, NoReturn, TypeVar

from darts.logging import raise_log
from darts.typing import TimeSeriesLike
from darts.utils.data.tabularization.utils import (
    _DEFAULT_LAGS_KEY,
    _SHARED_LAGS_KEY,
    _STEPWISE_ARG_NAME,
    FUTURE_COV,
    FUTURE_LAGS_STEPWISE_TYPE,
    FUTURE_LAGS_TYPE,
    LAGS_KIND_KEYS,
    LAGS_TYPE,
    LagsKind,
)
from darts.utils.ts_utils import get_single_series

T = TypeVar("T")


class Lags:
    def __init__(
        self,
        lags: LAGS_TYPE | FUTURE_LAGS_TYPE,
        kind: LagsKind,
        stepwise: FUTURE_LAGS_STEPWISE_TYPE = False,
        horizons: range = range(1),
        shift: int = 0,
    ):
        """Semantic representation of the lags of one variate.

        Parses and validates the lags as given by the user. The lags are either shared by every component of the
        series (:attr:`shared`) or component-specific (:attr:`component_lags`, with optional :attr:`default` lags
        for the components without explicit lags). They are resolved on the actual components with :meth:`fit`.

        Future covariates lags can be step-wise for some components (``stepwise``): for the estimators that predict
        the output chunk step ``h`` (one of ``horizons``), the lag ``lag`` of a step-wise component reads the value
        at ``lag + h``, instead of ``lag``. The features are extracted with the lags at the first horizon
        ``horizons[0]`` (see :attr:`fitted_component_lags`).

        Parameters
        ----------
        lags
            The lags as given by the user: an integer, a list (or for ``kind="future"``, a tuple) of integers, or a
            dictionary with component-specific lags (and optionally ``'default_lags'``).
        kind
            The series type that the lags apply to. One of ("target", "past", "future").
        stepwise
            Optionally (only for ``kind="future"``), whether the lags of a component are step-wise. Can be a boolean
            or a dictionary mapping component names (and optionally ``'default_lags'``) to booleans; omitted
            components default to ``False`` unless ``'default_lags'`` is set to ``True``.
        horizons
            The steps in the output chunk predicted by the estimators that use the lags (see
            :attr:`~darts.utils.data.tabularization.output_chunk.OutputChunkStrategy.estimator_horizons`). Only
            relevant for step-wise lags. Default: ``range(1)``.
        shift
            The number of steps to shift all lags by, e.g. the ``output_chunk_shift`` for future covariates lags.
            Default: ``0``.
        """
        self.kind = _validate_kind(kind)
        if self.kind != FUTURE_COV and stepwise is not False:
            raise_log(
                ValueError(
                    "Step-wise lags are only supported for future covariates (`kind='future'`)."
                )
            )

        shared, component_lags, default = _split_component_spec(
            lags,
            normalize=lambda comp_lags, comp_name: _normalize_component_lags(
                comp_lags, comp_name, self.kind
            ),
            arg_name=LAGS_KIND_KEYS[self.kind],
        )
        self.shared: tuple[int, ...] | None = (
            None if shared is None else _shift(shared, shift)
        )
        self.component_lags: dict[str, tuple[int, ...]] = {
            comp: _shift(comp_lags, shift) for comp, comp_lags in component_lags.items()
        }
        self.default: tuple[int, ...] | None = (
            None if default is None else _shift(default, shift)
        )

        # the step-wise flags follow the same (shared / per component / default) structure as the lags
        stepwise_shared, stepwise_component, stepwise_default = _split_component_spec(
            stepwise, normalize=_normalize_stepwise_flag, arg_name=_STEPWISE_ARG_NAME
        )
        self.stepwise_shared: bool | None = stepwise_shared
        self.stepwise_component: dict[str, bool] = stepwise_component
        self.stepwise_default: bool = bool(stepwise_default)
        self.horizons = horizons

        # declared lags, step-wise flags and lags at the first horizon of the fitted components, and the extreme
        # lags of the fitted components (computed once, since they are queried frequently)
        self._fitted: dict[str, tuple[int, ...]] | None = None
        self._fitted_stepwise: dict[str, bool] | None = None
        self._fitted_base: dict[str, tuple[int, ...]] | None = None
        self._fitted_extreme_lags: tuple[int, int] | None = None

    def fit(self, series: TimeSeriesLike) -> None:
        """Fit the lags (and step-wise flags) in place on the components of the series.

        Parameters
        ----------
        series
            The series to fit the lags on.
        """
        components = tuple(get_single_series(series).components)
        fitted = _resolve_component_values(
            components=components,
            shared=self.shared,
            per_component=self.component_lags,
            default=self.default,
            arg_name=LAGS_KIND_KEYS[self.kind],
            value_name="lags",
        )
        fitted_stepwise = _resolve_component_values(
            components=components,
            shared=self.stepwise_shared,
            per_component=self.stepwise_component,
            default=self.stepwise_default,
            arg_name=_STEPWISE_ARG_NAME,
            value_name="flags",
        )
        self._fitted = fitted
        self._fitted_stepwise = fitted_stepwise
        h0 = self.horizons[0]
        self._fitted_base = {
            comp: _shift(lags, h0 if fitted_stepwise[comp] else 0)
            for comp, lags in fitted.items()
        }
        self._fitted_extreme_lags = self._compute_extreme_lags()

    @property
    def is_component_specific(self) -> bool:
        """Whether the features are extracted with different lags per component.

        The features are extracted at the first horizon ``h0 = horizons[0]``, where step-wise components read
        ``lag + h0``. Shared lags therefore stay shared unless ``h0 > 0`` and the step-wise flags can differ
        between components. This only happens with ``multi_models=False`` (one estimator at the last step). With
        ``multi_models=True``, ``h0 = 0`` and the later horizons come from the step-wise feature block instead.
        """
        if self.shared is None:
            return True
        stepwise_shift_differs = self.horizons[0] > 0 and self.stepwise_shared is None
        return stepwise_shift_differs

    @property
    def has_stepwise(self) -> bool:
        """Whether at least one component has step-wise lags enabled."""
        if self._fitted_stepwise is not None:
            return any(self._fitted_stepwise.values())
        if self.stepwise_shared is not None:
            return self.stepwise_shared
        return self.stepwise_default or any(self.stepwise_component.values())

    @property
    def fitted_component_lags(self) -> dict[str, tuple[int, ...]]:
        """The lags per fitted component used to extract the features (at the first of the `horizons`)."""
        if self._fitted_base is None:
            raise_log(
                ValueError("`Lags` have not been fitted yet; call `fit()` first.")
            )
        return self._fitted_base

    @property
    def fitted_shared_lags(self) -> tuple[int, ...]:
        """The lags shared by all fitted components used to extract the features (at the first of the `horizons`).

        Only available if the lags are not component-specific (see :attr:`is_component_specific`).
        """
        if self.is_component_specific:
            raise_log(ValueError("`Lags` are component-specific."))
        return next(iter(self.fitted_component_lags.values()))

    @property
    def fitted_component_stepwise(self) -> dict[str, bool]:
        """Whether each fitted component has step-wise lags."""
        if self._fitted_stepwise is None:
            raise_log(
                ValueError("`Lags` have not been fitted yet; call `fit()` first.")
            )
        return self._fitted_stepwise

    @property
    def extreme_lags(self) -> tuple[int, int]:
        """The minimum and maximum lags read by the estimators of all `horizons`.

        Before :meth:`fit`, these are the declared lags, including ``default`` (conservatively assuming that any
        step-wise flag can apply to the lags without an explicit flag). After :meth:`fit`, only the lags and
        step-wise flags of the fitted components count.
        """
        if self._fitted_extreme_lags is not None:
            return self._fitted_extreme_lags
        return self._compute_extreme_lags()

    def _compute_extreme_lags(self) -> tuple[int, int]:
        h_first, h_last = self.horizons[0], self.horizons[-1]
        min_lags, max_lags = [], []
        for lags, flags in self._lags_and_stepwise_flags():
            for is_stepwise in flags:
                min_lags.append(min(lags) + (h_first if is_stepwise else 0))
                max_lags.append(max(lags) + (h_last if is_stepwise else 0))
        return min(min_lags), max(max_lags)

    def _lags_and_stepwise_flags(self) -> list[tuple[tuple[int, ...], set[bool]]]:
        """The (sorted) lags of each component (group), and the step-wise flags that can apply to them."""
        if self._fitted is not None and self._fitted_stepwise is not None:
            return [
                (lags, {self._fitted_stepwise[comp]})
                for comp, lags in self._fitted.items()
            ]

        if self.stepwise_shared is not None:
            # same flag for all components
            groups = [self.shared, self.default, *self.component_lags.values()]
            return [(g, {self.stepwise_shared}) for g in groups if g is not None]

        # flags of the components without explicit lags (unknown before fit)
        flags_unlisted = {self.stepwise_default} | {
            flag
            for comp, flag in self.stepwise_component.items()
            if comp not in self.component_lags
        }
        groups = [
            (lags, {self.stepwise_component.get(comp, self.stepwise_default)})
            for comp, lags in self.component_lags.items()
        ]
        for lags in (self.shared, self.default):
            if lags is not None:
                groups.append((lags, flags_unlisted))
        return groups


def _split_component_spec(
    spec: Any,
    normalize: Callable[[object, str], Any],
    arg_name: str,
) -> tuple[Any, dict[str, Any], Any]:
    """Split a user specification (of lags or step-wise flags) into normalized ``(shared, per component, default)``.

    A non-dictionary value, or a dictionary with only the ``'default_lags'`` key, is shared by all components.
    """
    if not isinstance(spec, Mapping):
        return normalize(spec, _SHARED_LAGS_KEY), {}, None
    if len(spec) == 0:
        raise_log(
            ValueError(
                f"When passed as a dictionary, `{arg_name}` must contain at least one key."
            )
        )
    if list(spec.keys()) == [_DEFAULT_LAGS_KEY]:
        return normalize(spec[_DEFAULT_LAGS_KEY], _DEFAULT_LAGS_KEY), {}, None

    per_component: dict[str, Any] = {}
    default: Any | None = None
    for comp_name, value in spec.items():
        value = normalize(value, comp_name)
        if comp_name == _DEFAULT_LAGS_KEY:
            default = value
        else:
            per_component[comp_name] = value
    return None, per_component, default


def _resolve_component_values(
    components: tuple[str, ...],
    shared: T | None,
    per_component: dict[str, T],
    default: T | None,
    arg_name: str,
    value_name: str,
) -> dict[str, T]:
    """Resolve the values (lags or step-wise flags) of every component of a series."""
    if shared is not None:
        return {comp: shared for comp in components}

    wrong_components = [comp for comp in per_component if comp not in components]
    if wrong_components:
        raise_log(
            ValueError(
                f"The `{arg_name}` dictionary specifies {value_name} for components that are not "
                f"present in the series : {wrong_components}. They must be removed to avoid any ambiguity."
            )
        )
    missing_components = [comp for comp in components if comp not in per_component]
    if missing_components and default is None:
        raise_log(
            ValueError(
                f"The `{arg_name}` dictionary is missing the {value_name} for the following components "
                f"present in the series: {missing_components}. The key 'default_lags' can "
                f"be used to provide {value_name} for all the non-explicitly defined components."
            )
        )
    return {comp: per_component.get(comp, default) for comp in components}


def _normalize_stepwise_flag(is_stepwise: object, comp_name: str) -> bool:
    """Validate the step-wise flag of one component."""
    if not isinstance(is_stepwise, bool):
        if comp_name == _SHARED_LAGS_KEY:
            raise_log(
                ValueError(
                    f"`{_STEPWISE_ARG_NAME}` must be a boolean or a dictionary mapping "
                    "`future_covariates` component names to booleans. Given: "
                    f"{type(is_stepwise)}."
                )
            )
        raise_log(
            ValueError(
                f"`{_STEPWISE_ARG_NAME}` - `{comp_name}`: must be a boolean. "
                f"Given: {type(is_stepwise)}."
            )
        )
    return is_stepwise


def _shift(lags: tuple[int, ...], n: int) -> tuple[int, ...]:
    return tuple(lag + n for lag in lags) if n else lags


def _validate_kind(kind: T) -> T:
    if kind not in LAGS_KIND_KEYS:
        raise_log(ValueError(f"Unknown lags kind: {kind!r}."))
    return kind


def _raise_invalid_component_lags(
    lags_name: str,
    comp_name: str,
    supported_types: str,
    comp_lags: object,
) -> NoReturn:
    raise_log(
        ValueError(
            f"`{lags_name}` - `{comp_name}`: must be either a {supported_types}. "
            f"Given : {type(comp_lags)}."
        )
    )


# they are not component lags, should rather be `_normalize_lags` (or shared)
def _normalize_component_lags(
    comp_lags: object, comp_name: str, kind: LagsKind
) -> tuple[int, ...]:
    """Validate the lags of one component and convert them to a sorted tuple."""
    lags_name = LAGS_KIND_KEYS[kind]

    if kind == "future":
        if isinstance(comp_lags, tuple):
            if not (
                len(comp_lags) == 2
                and isinstance(comp_lags[0], int)
                and isinstance(comp_lags[1], int)
            ):
                raise_log(
                    ValueError(
                        f"`{lags_name}` - `{comp_name}`: tuple must be of length 2, and must "
                        "contain two integers."
                    )
                )
            if isinstance(comp_lags[0], bool) or isinstance(comp_lags[1], bool):
                raise_log(
                    ValueError(
                        f"`{lags_name}` - `{comp_name}`: tuple must contain integers, not bool."
                    )
                )
            if not (comp_lags[0] >= 0 and comp_lags[1] >= 0):
                raise_log(
                    ValueError(
                        f"`{lags_name}` - `{comp_name}`: tuple must contain positive integers. "
                        f"Given: {comp_lags}."
                    )
                )
            if comp_lags[0] == 0 and comp_lags[1] == 0:
                raise_log(
                    ValueError(
                        f"`{lags_name}` - `{comp_name}`: tuple cannot be (0, 0) as it corresponds "
                        "to an empty list of lags."
                    )
                )
            return tuple(range(-comp_lags[0], comp_lags[1]))

        if isinstance(comp_lags, list):
            if len(comp_lags) == 0:
                raise_log(
                    ValueError(
                        f"`{lags_name}` - `{comp_name}`: list must contain at least one lag."
                    )
                )
            for lag in comp_lags:
                if not isinstance(lag, int) or isinstance(lag, bool):
                    raise_log(
                        ValueError(
                            f"`{lags_name}` - `{comp_name}`: list must contain "
                            f"only integers. Given: {comp_lags}."
                        )
                    )
            _check_uniqueness(comp_lags, lags_name, comp_name)
            return tuple(sorted(comp_lags))

        _raise_invalid_component_lags(
            lags_name, comp_name, "tuple or a list", comp_lags
        )

    if isinstance(comp_lags, int):
        if comp_lags <= 0:
            raise_log(
                ValueError(
                    f"`{lags_name}` - `{comp_name}`: integer must be strictly "
                    f"positive . Given: {comp_lags}."
                )
            )
        return tuple(range(-comp_lags, 0))

    if isinstance(comp_lags, list):
        if len(comp_lags) == 0:
            raise_log(
                ValueError(
                    f"`{lags_name}` - `{comp_name}`: list must contain at least one lag."
                )
            )
        for lag in comp_lags:
            if not isinstance(lag, int) or (lag >= 0):
                raise_log(
                    ValueError(
                        f"`{lags_name}` - `{comp_name}`: list must contain "
                        f"only strictly negative integers. Given: {comp_lags}."
                    )
                )
        _check_uniqueness(comp_lags, lags_name, comp_name)
        return tuple(sorted(comp_lags))

    _raise_invalid_component_lags(
        lags_name, comp_name, "strictly positive integer or a list", comp_lags
    )


def _check_uniqueness(lags: list[int], lags_name: str, comp_name: str):
    if len(lags) != len(set(lags)):
        raise_log(
            ValueError(
                f"`{lags_name}` - `{comp_name}`: lags must be unique "
                f"per component. Given: {lags}."
            )
        )
