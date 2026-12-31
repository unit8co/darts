from typing import Any, Literal

import numpy as np

LAGS_TYPE = int | list[int] | dict[str, int | list[int]]
FUTURE_LAGS_TYPE = tuple[int, int] | list[int] | dict[str, tuple[int, int] | list[int]]
FUTURE_LAGS_STEPWISE_TYPE = bool | dict[str, bool]

LagsKind = Literal["target", "past", "future"]

TARGET: LagsKind = "target"
PAST_COV: LagsKind = "past"
FUTURE_COV: LagsKind = "future"

SERIES_KIND_KEYS: dict[LagsKind, str] = {
    TARGET: "series",
    PAST_COV: "past_covariates",
    FUTURE_COV: "future_covariates",
}
LAGS_KIND_KEYS: dict[LagsKind, str] = {
    TARGET: "lags",
    PAST_COV: "lags_past_covariates",
    FUTURE_COV: "lags_future_covariates",
}

_DEFAULT_LAGS_KEY = "default_lags"
_SHARED_LAGS_KEY = "shared_lags"
_STEPWISE_ARG_NAME = "lags_future_covariates_stepwise"

# numpy sorting differs depending on platform
STABLE_SORT_KWARGS: dict[str, Any] = (
    {"stable": True} if int(np.__version__.split(".")[0]) >= 2 else {"kind": "stable"}
)


def lag_kinds() -> list[LagsKind]:
    return [TARGET, PAST_COV, FUTURE_COV]
