"""
Lags for tabularization
-----------------------

Semantic layer for the lags of a tabularized model: parsing and validating user-provided
lags, handling ``output_chunk_shift`` and resolving component-specific lags against the components
of the actual series.
"""

from typing import NoReturn, Self, TypeVar

from darts.logging import raise_log
from darts.typing import TimeSeriesLike
from darts.utils.data.tabularization.utils import (
    _DEFAULT_LAGS_KEY,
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
    ):
        """Semantic representation of the lags of one variate.

        A ``Lags`` instance is either shared by every component of the series (``shared``) or
        component-specific (``component_lags``, with an optional ``default``). It is parsed with
        :meth:`parse`, resolved in place against the actual components with :meth:`resolve`, and can be
        shifted with :meth:`shifted`.

        Parameters
        ----------
        kind
            The series type that the lags apply. One of ("target", "past", "future").
        shared
            Optionally, a set of lags is shared across all components. Mutually exclusive with `component_lags`.
        component_lags
            Optionally, a set of lags per component. Mutually exclusive with `shared`.
        default
            Optionally, a set of default lags that is applied to all series components that are not referenced in
            `component_lags`. Only effective when `component_lags` are provided.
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
        self._resolved: dict[str, tuple[int, ...]] | None = None

    @classmethod
    def parse(cls, lags: LAGS_TYPE | FUTURE_LAGS_TYPE, kind: LagsKind) -> Self:
        """Parse the user representation of the lags of one variate.

        Parameters
        ----------
        kind
            The series type that the lags apply to. One of ("target", "past", "future").
        lags
            The lags to apply.
        """
        kind = _validate_kind(kind)

        if not isinstance(lags, dict):
            return cls(
                kind=kind,
                shared=_normalize_component_lags(lags, _DEFAULT_LAGS_KEY, kind),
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
            )

        component_lags: dict[str, tuple[int, ...]] = {}
        default: tuple[int, ...] | None = None
        for comp_name, comp_lags in lags.items():
            normalized = _normalize_component_lags(comp_lags, comp_name, kind)
            if comp_name == _DEFAULT_LAGS_KEY:
                default = normalized
            else:
                component_lags[comp_name] = normalized
        return cls(kind=kind, component_lags=component_lags, default=default)

    def resolve(self, series: TimeSeriesLike) -> None:
        """Resolve the lags in place against the components of the series.

        Parameters
        ----------
        series
            The series to resolve the lags against.
        """
        components = tuple(get_single_series(series).components)
        if self.shared is not None:
            self._resolved = {comp: self.shared for comp in components}
            return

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
        self._resolved = {
            comp: self.component_lags.get(comp, self.default) for comp in components
        }

    def shifted(self, n: int) -> Self:
        """Return a copy with every lag shifted by ``n`` steps.

        Used when applying ``output_chunk_shift`` to future lags at config construction.

        Parameters
        ----------
        n
            The number of steps to shift the lags by.
        """
        lags_shifted = self.__class__(
            kind=self.kind,
            shared=(
                None if self.shared is None else tuple(lag + n for lag in self.shared)
            ),
            component_lags={
                comp: tuple(lag + n for lag in lags)
                for comp, lags in self.component_lags.items()
            },
            default=(
                None if self.default is None else tuple(lag + n for lag in self.default)
            ),
        )
        if self._resolved is not None:
            lags_shifted._resolved = {
                comp: tuple(lag + n for lag in lags)
                for comp, lags in self._resolved.items()
            }
        return lags_shifted

    @property
    def is_component_specific(self) -> bool:
        return self.shared is None

    @property
    def resolved_per_component(self) -> dict[str, tuple[int, ...]]:
        if self._resolved is None:
            raise_log(
                ValueError("`Lags` have not been resolved yet; call `resolve()` first.")
            )
        return self._resolved

    @property
    def extreme_lags(self) -> tuple[int, int]:
        """The minimum and maximum of the declared lags.

        They include the `'default_lags'` even if every component has explicit lags, and do not depend on the
        resolution. The model uses them for its extreme lags and for the input windows of `predict()`.
        """
        if self.shared is not None:
            values = list(self.shared)
        else:
            values = [lag for lags in self.component_lags.values() for lag in lags]
            if self.default is not None:
                values.extend(self.default)
        return _min_max(values)

    @property
    def resolved_extreme_lags(self) -> tuple[int, int]:
        """The minimum and maximum of the lags used by the resolved components.

        Differs from :meth:`extreme_lags` when ``default_lags`` is declared but unused by any
        resolved component. Tabularization uses this property for feature times and length checks.
        """
        if self.shared is not None:
            values = list(self.shared)
        else:
            values = [
                lag for lags in self.resolved_per_component.values() for lag in lags
            ]
        return _min_max(values)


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
        return tuple(sorted(comp_lags))

    _raise_invalid_component_lags(
        lags_name, comp_name, "strictly positive integer or a list", comp_lags
    )
