"""
Lags for tabularization
-----------------------

Semantic layer for the lags of a tabularized model.
"""

from collections.abc import Mapping
from typing import NoReturn, Self, TypeVar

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
        kind: LagsKind,
        shared: tuple[int, ...] | None = None,
        component_lags: dict[str, tuple[int, ...]] | None = None,
        default: tuple[int, ...] | None = None,
        stepwise: FUTURE_LAGS_STEPWISE_TYPE = False,
    ):
        """Semantic representation of the lags of one variate.

        A ``Lags`` instance is either shared by every component of the series (``shared``) or
        component-specific (``component_lags``, with an optional ``default``). It is parsed with
        :meth:`parse`, fitted in place on the actual components with :meth:`fit`, and can be
        shifted with :meth:`shifted`.

        Parameters
        ----------
        kind
            The series type that the lags apply to. One of ("target", "past", "future").
        shared
            Optionally, a set of lags is shared across all components. Mutually exclusive with `component_lags`.
        component_lags
            Optionally, a set of lags per component. Mutually exclusive with `shared`.
        default
            Optionally, a set of default lags that is applied to all series components that are not referenced in
            `component_lags`. Only effective when `component_lags` are provided.
        stepwise
            Optionally (only for ``kind="future"``), whether the future covariate lags are relative to the step
            forecasted by each estimator ("step-wise" lags) instead of the first predicted time step. Can be a
            boolean or a dictionary mapping component names (and optionally ``'default_lags'``) to booleans;
            omitted components default to ``False`` unless ``'default_lags'`` is set to ``True``.
        """
        self.kind = _validate_kind(kind)
        self.shared = tuple(shared) if shared is not None else None
        self.default = tuple(default) if default is not None else None
        component_lags = component_lags or {}
        self.component_lags = {
            comp: tuple(lags) for comp, lags in component_lags.items()
        }

        if self.shared is not None and self.component_lags:
            raise_log(
                ValueError(
                    "`Lags` cannot define both shared and component-specific lags."
                )
            )
        if self.shared is None and not self.component_lags:
            raise_log(
                ValueError("`Lags` must define shared or component-specific lags.")
            )

        if self.kind != FUTURE_COV and stepwise is not False:
            raise_log(
                ValueError(
                    "Step-wise lags are only supported for future covariates (`kind='future'`)."
                )
            )

        normalized_stepwise = _normalize_stepwise(stepwise)
        self.stepwise_shared: bool | None = None
        self.stepwise_component: dict[str, bool] = {}
        self.stepwise_default: bool = False
        if isinstance(normalized_stepwise, bool):
            self.stepwise_shared = normalized_stepwise
        elif list(normalized_stepwise.keys()) == [_DEFAULT_LAGS_KEY]:
            self.stepwise_shared = normalized_stepwise[_DEFAULT_LAGS_KEY]
        else:
            for comp_name, is_stepwise in normalized_stepwise.items():
                if comp_name == _DEFAULT_LAGS_KEY:
                    self.stepwise_default = is_stepwise
                else:
                    self.stepwise_component[comp_name] = is_stepwise

        self._fitted: dict[str, tuple[int, ...]] | None = None
        self._fitted_stepwise: dict[str, bool] | None = None

    @classmethod
    def parse(
        cls,
        lags: LAGS_TYPE | FUTURE_LAGS_TYPE,
        kind: LagsKind,
        stepwise: FUTURE_LAGS_STEPWISE_TYPE = False,
    ) -> Self:
        """Parse the user representation of the lags of one variate.

        Parameters
        ----------
        lags
            The lags as given by the user (an integer, a list or tuple of integers, or a dictionary with
            component-specific lags).
        kind
            The series type that the lags apply to. One of ("target", "past", "future").
        stepwise
            Optionally (only for ``kind="future"``), whether the future covariate lags are step-wise.
        """
        kind = _validate_kind(kind)

        if not isinstance(lags, dict):
            return cls(
                kind=kind,
                shared=_normalize_component_lags(lags, _SHARED_LAGS_KEY, kind),
                stepwise=stepwise,
            )

        if len(lags) == 0:
            raise_log(
                ValueError(
                    f"When passed as a dictionary, `{LAGS_KIND_KEYS[kind]}` must contain "
                    "at least one key."
                )
            )
        if list(lags.keys()) == [_DEFAULT_LAGS_KEY]:
            return cls(
                kind=kind,
                shared=_normalize_component_lags(
                    lags[_DEFAULT_LAGS_KEY], _DEFAULT_LAGS_KEY, kind
                ),
                stepwise=stepwise,
            )

        component_lags: dict[str, tuple[int, ...]] = {}
        default: tuple[int, ...] | None = None
        for comp_name, comp_lags in lags.items():
            normalized = _normalize_component_lags(comp_lags, comp_name, kind)
            if comp_name == _DEFAULT_LAGS_KEY:
                default = normalized
            else:
                component_lags[comp_name] = normalized
        return cls(
            kind=kind,
            component_lags=component_lags,
            default=default,
            stepwise=stepwise,
        )

    def fit(self, series: TimeSeriesLike) -> None:
        """Fit the lags in place on the components of the series.

        Parameters
        ----------
        series
            The series to fit the lags on.
        """
        components = tuple(get_single_series(series).components)
        if self.shared is not None:
            fitted = {comp: self.shared for comp in components}
        else:
            required = set(components)
            provided = set(self.component_lags)
            wrong_components = [
                comp for comp in self.component_lags if comp not in required
            ]
            missing_components = [comp for comp in components if comp not in provided]
            lags_name = LAGS_KIND_KEYS[self.kind]

            if len(wrong_components) > 0:
                raise_log(
                    ValueError(
                        f"The `{lags_name}` dictionary specifies lags for components that are not "
                        f"present in the series : {wrong_components}. They must be removed to avoid any ambiguity."
                    )
                )
            if len(missing_components) > 0 and self.default is None:
                raise_log(
                    ValueError(
                        f"The `{lags_name}` dictionary is missing the lags for the following components "
                        f"present in the series: {missing_components}. The key 'default_lags' can "
                        "be used to provide lags for all the non-explicitly defined components."
                    )
                )
            fitted = {
                comp: self.component_lags.get(comp, self.default) for comp in components
            }

        if self.stepwise_shared is not None:
            fitted_stepwise = {comp: self.stepwise_shared for comp in components}
        else:
            required = set(components)
            wrong_components = [
                comp for comp in self.stepwise_component if comp not in required
            ]
            if len(wrong_components) > 0:
                raise_log(
                    ValueError(
                        f"The `{_STEPWISE_ARG_NAME}` dictionary specifies flags for components that are not "
                        f"present in the series : {wrong_components}. They must be removed to avoid any ambiguity."
                    )
                )
            fitted_stepwise = {
                comp: self.stepwise_component.get(comp, self.stepwise_default)
                for comp in components
            }

        self._fitted = fitted
        self._fitted_stepwise = fitted_stepwise

    def shifted(
        self,
        n: int,
        *,
        stepwise_only: bool = False,
        clear_stepwise: bool = False,
    ) -> Self:
        """Return a copy with lags shifted by ``n`` steps.

        Used when applying ``output_chunk_shift`` to future lags at config construction, and when
        collapsing step-wise lags into a constant shift under ``LastStepOutputStrategy``.

        Parameters
        ----------
        n
            The number of steps to shift the lags by.
        stepwise_only
            If ``True``, shift only the components flagged as step-wise. Requires :meth:`fit` to
            have been called first.
        clear_stepwise
            If ``True``, clear all step-wise flags on the returned copy.
        """
        if clear_stepwise:
            stepwise_arg: FUTURE_LAGS_STEPWISE_TYPE = False
        elif self.stepwise_shared is not None:
            stepwise_arg = self.stepwise_shared
        else:
            stepwise_arg = dict(self.stepwise_component)
            if self.stepwise_default:
                stepwise_arg[_DEFAULT_LAGS_KEY] = True

        if not stepwise_only:
            lags_shifted = self.__class__(
                kind=self.kind,
                shared=(
                    None
                    if self.shared is None
                    else tuple(lag + n for lag in self.shared)
                ),
                component_lags={
                    comp: tuple(lag + n for lag in lags)
                    for comp, lags in self.component_lags.items()
                },
                default=(
                    None
                    if self.default is None
                    else tuple(lag + n for lag in self.default)
                ),
                stepwise=stepwise_arg,
            )
            if self._fitted is not None:
                lags_shifted._fitted = {
                    comp: tuple(lag + n for lag in lags)
                    for comp, lags in self._fitted.items()
                }
                lags_shifted._fitted_stepwise = (
                    {comp: False for comp in self._fitted}
                    if clear_stepwise
                    else (
                        None
                        if self._fitted_stepwise is None
                        else dict(self._fitted_stepwise)
                    )
                )
            return lags_shifted

        if self._fitted is None or self._fitted_stepwise is None:
            raise_log(
                ValueError("Cannot selectively shift step-wise lags before `fit()`.")
            )

        shifted_fitted = {
            comp: tuple(lag + (n if self._fitted_stepwise[comp] else 0) for lag in lags)
            for comp, lags in self._fitted.items()
        }
        lags_shifted = self.__class__(
            kind=self.kind,
            component_lags=shifted_fitted,
            stepwise=stepwise_arg,
        )
        lags_shifted._fitted = shifted_fitted
        lags_shifted._fitted_stepwise = (
            {comp: False for comp in shifted_fitted}
            if clear_stepwise
            else dict(self._fitted_stepwise)
        )
        return lags_shifted

    @property
    def is_component_specific(self) -> bool:
        return self.shared is None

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
        if self._fitted is None:
            raise_log(
                ValueError("`Lags` have not been fitted yet; call `fit()` first.")
            )
        return self._fitted

    @property
    def fitted_component_stepwise(self) -> dict[str, bool]:
        if self._fitted_stepwise is None:
            raise_log(
                ValueError("`Lags` have not been fitted yet; call `fit()` first.")
            )
        return self._fitted_stepwise

    @property
    def extreme_lags(self) -> tuple[int, int]:
        """The minimum and maximum of the lags used by the components.

        Before :meth:`fit`, these are the declared lags, including ``default``. After :meth:`fit`, ``default``
        only counts if at least one component uses it.
        """
        if self.shared is not None:
            values = list(self.shared)
        elif self._fitted is not None:
            values = [lag for lags in self._fitted.values() for lag in lags]
        else:
            values = [lag for lags in self.component_lags.values() for lag in lags]
            if self.default is not None:
                values.extend(self.default)
        return _min_max(values)

    def extreme_lags_with_horizon_offset(self, offset: int) -> tuple[int, int]:
        """The minimum and maximum lags when step-wise components reach ``offset`` steps ahead.

        Before :meth:`fit`, uses the declared lags (including ``default``). After :meth:`fit`,
        uses only the lags and step-wise flags bound to the fitted components.
        """
        min_lag, max_lag = self.extreme_lags
        if offset <= 0 or not self.has_stepwise:
            return min_lag, max_lag
        if self._fitted is not None and self._fitted_stepwise is not None:
            max_with_offset = max(
                max(comp_lags) + (offset if self._fitted_stepwise[comp] else 0)
                for comp, comp_lags in self._fitted.items()
            )
            return min_lag, max_with_offset
        if self.stepwise_shared is True or self.shared is not None:
            return min_lag, max_lag + offset

        candidates = [max_lag]
        for comp, comp_lags in self.component_lags.items():
            if self.stepwise_component.get(comp, self.stepwise_default):
                candidates.append(max(comp_lags) + offset)
        if self.default is not None:
            extra_stepwise = self.stepwise_default or any(
                is_sw
                for comp, is_sw in self.stepwise_component.items()
                if comp not in self.component_lags
            )
            if extra_stepwise:
                candidates.append(max(self.default) + offset)
        return min_lag, max(candidates)


def _normalize_stepwise(stepwise: object) -> bool | dict[str, bool]:
    """Validate and copy the step-wise flags."""
    if isinstance(stepwise, bool):
        return stepwise
    if not isinstance(stepwise, Mapping):
        raise_log(
            ValueError(
                f"`{_STEPWISE_ARG_NAME}` must be a boolean or a dictionary mapping "
                "`future_covariates` component names to booleans. Given: "
                f"{type(stepwise)}."
            )
        )
    if len(stepwise) == 0:
        raise_log(
            ValueError(
                f"When passed as a dictionary, `{_STEPWISE_ARG_NAME}` must contain at least "
                "one key."
            )
        )
    for comp_name, is_stepwise in stepwise.items():
        if not isinstance(is_stepwise, bool):
            raise_log(
                ValueError(
                    f"`{_STEPWISE_ARG_NAME}` - `{comp_name}`: must be a boolean. "
                    f"Given: {type(is_stepwise)}."
                )
            )
    return dict(stepwise)


def _min_max(values: list[int]) -> tuple[int, int]:
    if len(values) == 0:
        raise_log(ValueError("Lags must contain at least one lag."))
    return min(values), max(values)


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
