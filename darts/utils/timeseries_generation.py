"""
Utils for TimeSeries generation
-------------------------------
"""

from collections.abc import Callable, Sequence
from typing import Any

import holidays
import numpy as np
import pandas as pd

from darts.logging import raise_log
from darts.timeseries import (
    DIMS,
    HIERARCHY_TAG,
    METADATA_TAG,
    STATIC_COV_TAG,
    TIME_AX,
    TimeSeries,
)
from darts.typing import IntoFrequency, IntoTimeStamp, TimeIndex, TimeStamp, TimeZone
from darts.utils.utils import _maybe_cast_array_dtype, generate_index

ONE_INDEXED_FREQS = {
    "day",
    "month",
    "quarter",
    "dayofyear",
    "day_of_year",
    "week",
    "weekofyear",
    "week_of_year",
}
TIMES_NAME = DIMS[TIME_AX]


def constant_timeseries(
    value: float = 1,
    start: IntoTimeStamp | None = "2000-01-01",
    end: IntoTimeStamp | None = None,
    length: int | None = None,
    freq: IntoFrequency | None = None,
    column_name: str | None = "constant",
    dtype: np.typing.DTypeLike = np.float64,
) -> TimeSeries:
    """
    Creates a constant univariate TimeSeries with the given value, length (or end date), start date and frequency.

    Parameters
    ----------
    value
        The constant value that the TimeSeries object will assume at every index.
    start
        The start of the returned TimeSeries' index. If a pandas Timestamp is passed, the TimeSeries will have a pandas
        DatetimeIndex. If an integer is passed, the TimeSeries will have a pandas RangeIndex index. Works only with
        either `length` or `end`.
    end
        Optionally, the end of the returned index. Works only with either `start` or `length`. If `start` is
        set, `end` must be of same type as `start`. Else, it can be either a pandas Timestamp or an integer.
    length
        Optionally, the length of the returned index. Works only with either `start` or `end`.
    freq
        The time difference between two adjacent entries in the returned index. In case `start` is a timestamp,
        a DateOffset alias is expected; see
        `docs <https://pandas.pydata.org/docs/user_guide/timeseries.html#dateoffset-objects>`__.
        By default, "D" (daily) is used.
        If `start` is an integer, `freq` will be interpreted as the step size in the underlying RangeIndex.
        The freq is optional for generating an integer index (if not specified, 1 is used).
    column_name
        Optionally, the name of the value column for the returned TimeSeries
    dtype
        The desired NumPy dtype (np.float32 or np.float64) for the resulting series

    Returns
    -------
    TimeSeries
        A constant TimeSeries with value 'value'.
    """

    index = generate_index(
        start=start, end=end, freq=freq, length=length, name=TIMES_NAME
    )
    values = np.full(len(index), value, dtype=dtype)
    return TimeSeries(
        times=index,
        values=values,
        components=pd.Index([column_name]),
        copy=False,
    )


def linear_timeseries(
    start_value: float = 0,
    end_value: float = 1,
    start: IntoTimeStamp | None = "2000-01-01",
    end: IntoTimeStamp | None = None,
    length: int | None = None,
    freq: IntoFrequency | None = None,
    column_name: str | None = "linear",
    dtype: np.typing.DTypeLike = np.float64,
) -> TimeSeries:
    """
    Creates a univariate TimeSeries with a starting value of `start_value` that increases linearly such that
    it takes on the value `end_value` at the last entry of the TimeSeries. This means that
    the difference between two adjacent entries will be equal to
    (`end_value` - `start_value`) / (`length` - 1).

    Parameters
    ----------
    start_value
        The value of the first entry in the TimeSeries.
    end_value
        The value of the last entry in the TimeSeries.
    start
        The start of the returned TimeSeries' index. If a pandas Timestamp is passed, the TimeSeries will have a pandas
        DatetimeIndex. If an integer is passed, the TimeSeries will have a pandas RangeIndex index. Works only with
        either `length` or `end`.
    end
        Optionally, the end of the returned index. Works only with either `start` or `length`. If `start` is
        set, `end` must be of same type as `start`. Else, it can be either a pandas Timestamp or an integer.
    length
        Optionally, the length of the returned index. Works only with either `start` or `end`.
    freq
        The time difference between two adjacent entries in the returned index. In case `start` is a timestamp,
        a DateOffset alias is expected; see
        `docs <https://pandas.pydata.org/docs/user_guide/timeseries.html#dateoffset-objects>`__.
        By default, "D" (daily) is used.
        If `start` is an integer, `freq` will be interpreted as the step size in the underlying RangeIndex.
        The freq is optional for generating an integer index (if not specified, 1 is used).
    column_name
        Optionally, the name of the value column for the returned TimeSeries
    dtype
        The desired NumPy dtype (np.float32 or np.float64) for the resulting series

    Returns
    -------
    TimeSeries
        A linear TimeSeries created as indicated above.
    """

    index = generate_index(
        start=start, end=end, freq=freq, length=length, name=TIMES_NAME
    )
    values = np.linspace(start_value, end_value, len(index), dtype=dtype)
    return TimeSeries(
        times=index,
        values=values,
        components=pd.Index([column_name]),
        copy=False,
    )


def sine_timeseries(
    value_frequency: float = 0.1,
    value_amplitude: float = 1.0,
    value_phase: float = 0.0,
    value_y_offset: float = 0.0,
    start: IntoTimeStamp | None = "2000-01-01",
    end: IntoTimeStamp | None = None,
    length: int | None = None,
    freq: IntoFrequency | None = None,
    column_name: str | None = "sine",
    dtype: np.typing.DTypeLike = np.float64,
) -> TimeSeries:
    """
    Creates a univariate TimeSeries with a sinusoidal value progression with a given frequency, amplitude,
    phase and y offset.

    Parameters
    ----------
    value_frequency
        The number of periods that take place within one time unit given in `freq`.
    value_amplitude
        The maximum  difference between any value of the returned TimeSeries and `y_offset`.
    value_phase
        The relative position within one period of the first value of the returned TimeSeries (in radians).
    value_y_offset
        The shift of the sine function along the y axis.
    start
        The start of the returned TimeSeries' index. If a pandas Timestamp is passed, the TimeSeries will have a pandas
        DatetimeIndex. If an integer is passed, the TimeSeries will have a pandas RangeIndex index. Works only with
        either `length` or `end`.
    end
        Optionally, the end of the returned index. Works only with either `start` or `length`. If `start` is
        set, `end` must be of same type as `start`. Else, it can be either a pandas Timestamp or an integer.
    length
        Optionally, the length of the returned index. Works only with either `start` or `end`.
    freq
        The time difference between two adjacent entries in the returned index. In case `start` is a timestamp,
        a DateOffset alias is expected; see
        `docs <https://pandas.pydata.org/docs/user_guide/timeseries.html#dateoffset-objects>`__.
        By default, "D" (daily) is used.
        If `start` is an integer, `freq` will be interpreted as the step size in the underlying RangeIndex.
        The freq is optional for generating an integer index (if not specified, 1 is used).
    column_name
        Optionally, the name of the value column for the returned TimeSeries
    dtype
        The desired NumPy dtype (np.float32 or np.float64) for the resulting series

    Returns
    -------
    TimeSeries
        A sinusoidal TimeSeries parametrized as indicated above.
    """

    index = generate_index(
        start=start, end=end, freq=freq, length=length, name=TIMES_NAME
    )
    values = np.array(range(len(index)), dtype=dtype)
    values = (
        value_amplitude * np.sin(2 * np.pi * value_frequency * values + value_phase)
        + value_y_offset
    )
    return TimeSeries(
        times=index,
        values=values,
        components=pd.Index([column_name]),
        copy=False,
    )


def gaussian_timeseries(
    mean: float | np.ndarray = 0.0,
    std: float | np.ndarray = 1.0,
    start: IntoTimeStamp | None = "2000-01-01",
    end: IntoTimeStamp | None = None,
    length: int | None = None,
    freq: IntoFrequency | None = None,
    column_name: str | None = "gaussian",
    dtype: np.typing.DTypeLike = np.float64,
) -> TimeSeries:
    """
    Creates a gaussian univariate TimeSeries by sampling all the series values independently,
    from a gaussian distribution with mean `mean` and standard deviation `std`.

    Parameters
    ----------
    mean
        The mean of the gaussian distribution that is sampled at each step.
        If a float value is given, the same mean is used at every step.
        If a numpy.ndarray of floats with the same length as `length` is
        given, a different mean is used at each time step.
    std
        The standard deviation of the gaussian distribution that is sampled at each step.
        If a float value is given, the same standard deviation is used at every step.
        If an array of dimension `(length, length)` is given, it will
        be used as covariance matrix for a multivariate gaussian distribution.
    start
        The start of the returned TimeSeries' index. If a pandas Timestamp is passed, the TimeSeries will have a pandas
        DatetimeIndex. If an integer is passed, the TimeSeries will have a pandas RangeIndex index. Works only with
        either `length` or `end`.
    end
        Optionally, the end of the returned index. Works only with either `start` or `length`. If `start` is
        set, `end` must be of same type as `start`. Else, it can be either a pandas Timestamp or an integer.
    length
        Optionally, the length of the returned index. Works only with either `start` or `end`.
    freq
        The time difference between two adjacent entries in the returned index. In case `start` is a timestamp,
        a DateOffset alias is expected; see
        `docs <https://pandas.pydata.org/docs/user_guide/timeseries.html#dateoffset-objects>`__.
        By default, "D" (daily) is used.
        If `start` is an integer, `freq` will be interpreted as the step size in the underlying RangeIndex.
        The freq is optional for generating an integer index (if not specified, 1 is used).
    column_name
        Optionally, the name of the value column for the returned TimeSeries
    dtype
        The desired NumPy dtype (np.float32 or np.float64) for the resulting series

    Returns
    -------
    TimeSeries
        A white noise TimeSeries created as indicated above.
    """

    index = generate_index(
        start=start, end=end, freq=freq, length=length, name=TIMES_NAME
    )
    n = len(index)
    if isinstance(mean, np.ndarray):
        if mean.shape != (n,):
            raise_log(
                ValueError(
                    "If a vector of means is provided, "
                    "it requires the same length as the TimeSeries."
                ),
            )
    if isinstance(std, np.ndarray):
        if std.shape != (n, n):
            raise_log(
                ValueError(
                    "If a matrix of standard deviations is provided, "
                    "its shape has to match the length of the TimeSeries."
                ),
            )

    if isinstance(std, np.ndarray):
        # `std` is a covariance matrix: sample all steps jointly
        mean = np.broadcast_to(mean, (len(index),))
        values = np.random.multivariate_normal(mean, std).astype(dtype)
    else:
        values = np.random.normal(mean, std, size=len(index)).astype(dtype)
    return TimeSeries(
        times=index,
        values=values,
        components=pd.Index([column_name]),
        copy=False,
    )


def random_walk_timeseries(
    mean: float = 0.0,
    std: float = 1.0,
    start: IntoTimeStamp | None = "2000-01-01",
    end: IntoTimeStamp | None = None,
    length: int | None = None,
    freq: IntoFrequency | None = None,
    column_name: str | None = "random_walk",
    dtype: np.typing.DTypeLike = np.float64,
) -> TimeSeries:
    """
    Creates a random walk univariate TimeSeries, where each step is obtained by sampling a gaussian distribution
    with mean `mean` and standard deviation `std`.

    Parameters
    ----------
    mean
        The mean of the gaussian distribution that is sampled at each step.
    std
        The standard deviation of the gaussian distribution that is sampled at each step.
    start
        The start of the returned TimeSeries' index. If a pandas Timestamp is passed, the TimeSeries will have a pandas
        DatetimeIndex. If an integer is passed, the TimeSeries will have a pandas RangeIndex index. Works only with
        either `length` or `end`.
    end
        Optionally, the end of the returned index. Works only with either `start` or `length`. If `start` is
        set, `end` must be of same type as `start`. Else, it can be either a pandas Timestamp or an integer.
    length
        Optionally, the length of the returned index. Works only with either `start` or `end`.
    freq
        The time difference between two adjacent entries in the returned index. In case `start` is a timestamp,
        a DateOffset alias is expected; see
        `docs <https://pandas.pydata.org/docs/user_guide/timeseries.html#dateoffset-objects>`__.
        By default, "D" (daily) is used.
        If `start` is an integer, `freq` will be interpreted as the step size in the underlying RangeIndex.
        The freq is optional for generating an integer index (if not specified, 1 is used).
    column_name
        Optionally, the name of the value column for the returned TimeSeries
    dtype
        The desired NumPy dtype (np.float32 or np.float64) for the resulting series

    Returns
    -------
    TimeSeries
        A random walk TimeSeries created as indicated above.
    """

    index = generate_index(
        start=start, end=end, freq=freq, length=length, name=TIMES_NAME
    )
    values = np.cumsum(np.random.normal(mean, std, size=len(index)), dtype=dtype)
    return TimeSeries(
        times=index,
        values=values,
        components=pd.Index([column_name]),
        copy=False,
    )


def autoregressive_timeseries(
    coef: Sequence[float],
    start_values: Sequence[float] | None = None,
    start: IntoTimeStamp | None = "2000-01-01",
    end: IntoTimeStamp | None = None,
    length: int | None = None,
    freq: IntoFrequency | None = None,
    column_name: str | None = "autoregressive",
    dtype: np.typing.DTypeLike = np.float64,
) -> TimeSeries:
    """
    Creates a univariate, autoregressive TimeSeries whose values are calculated using specified coefficients `coef` and
    starting values `start_values`.

    Parameters
    ----------
    coef
        The autoregressive coefficients used for calculating the next time step.
        series[t] = coef[-1] * series[t-1] + coef[-2] * series[t-2] + ... + coef[0] * series[t-len(coef)]
    start_values
        The starting values used for calculating the first few values for which no lags exist yet.
        series[0] = coef[-1] * starting_values[-1] + coef[-2] * starting_values[-2] + ... + coef[0] * starting_values[0]
    start
        The start of the returned TimeSeries' index. If a pandas Timestamp is passed, the TimeSeries will have a pandas
        DatetimeIndex. If an integer is passed, the TimeSeries will have a pandas RangeIndex index. Works only with
        either `length` or `end`.
    end
        Optionally, the end of the returned index. Works only with either `start` or `length`. If `start` is
        set, `end` must be of same type as `start`. Else, it can be either a pandas Timestamp or an integer.
    length
        Optionally, the length of the returned index. Works only with either `start` or `end`.
    freq
        The time difference between two adjacent entries in the returned index. In case `start` is a timestamp,
        a DateOffset alias is expected; see
        `docs <https://pandas.pydata.org/docs/user_guide/timeseries.html#dateoffset-objects>`__.
        By default, "D" (daily) is used.
        If `start` is an integer, `freq` will be interpreted as the step size in the underlying RangeIndex.
        The freq is optional for generating an integer index (if not specified, 1 is used).
    column_name
        Optionally, the name of the value column for the returned TimeSeries
    dtype
        The desired NumPy dtype (np.float32 or np.float64) for the resulting series

    Returns
    -------
    TimeSeries
        An autoregressive TimeSeries created as indicated above.
    """

    # if no start values specified default to a list of 1s
    if start_values is None:
        start_values = np.ones(len(coef), dtype=dtype)
    else:
        if len(start_values) != len(coef):
            raise_log(ValueError("start_values must have same length as coef."))

    index = generate_index(
        start=start, end=end, freq=freq, length=length, name=TIMES_NAME
    )

    values = np.empty(len(coef) + len(index), dtype=dtype)
    values[: len(coef)] = start_values

    for i in range(len(coef), len(coef) + len(index)):
        # calculate next time step as dot product of coefs with previous len(coef) time steps
        values[i] = np.dot(values[i - len(coef) : i], coef)
    return TimeSeries(
        times=index,
        values=values[len(coef) :],
        components=pd.Index([column_name]),
        copy=False,
    )


def _extend_time_index_until(
    time_index: TimeIndex,
    until: IntoTimeStamp | None,
    add_length: int,
    name,
) -> pd.DatetimeIndex:
    if not add_length and not until:
        return time_index

    if bool(add_length) and bool(until):
        raise_log(ValueError("set only one of `add_length` and `until`."))

    datetime_index = isinstance(time_index, pd.DatetimeIndex)

    if add_length:
        length = len(time_index) + add_length
        end = None
    else:
        length = None
        end = pd.Timestamp(until) if isinstance(until, str) else until

    new_time_index = generate_index(
        start=time_index[0],
        freq=time_index.freq if datetime_index else time_index.freq,
        length=length,
        end=end,
        name=name,
    )

    if new_time_index[-1] < time_index[-1]:
        raise_log(
            ValueError(
                f"`until={end}` must lie further ahead in the future than the end of time index {time_index[-1]}"
            ),
        )
    return new_time_index


def holidays_timeseries(
    time_index: TimeSeries | pd.DatetimeIndex,
    country_code: str,
    prov: str | None = None,
    state: str | None = None,
    column_name: str | None = "holidays",
    until: IntoTimeStamp | None = None,
    add_length: int = 0,
    dtype: np.typing.DTypeLike = np.float64,
    tz: TimeZone = None,
) -> TimeSeries:
    """
    Creates a binary univariate TimeSeries with index `time_index` that equals 1 at every index that lies within
    (or equals) a selected country's holiday, and 0 otherwise.

    Available countries can be found `here <https://holidays.readthedocs.io/en/latest/#available-countries>`__.

    Parameters
    ----------
    time_index
        Either a `pd.DatetimeIndex` or a `TimeSeries` for which to generate the holidays.
    country_code
        The country ISO code.
    prov
        The province.
    state
        The state.
    until
        Extend the time_index up until timestamp for datetime indexed series
        and int for range indexed series, should match or exceed forecasting window.
    add_length
        Extend the time_index by add_length, should match or exceed forecasting window.
        Set only one of until and add_length.
    column_name
        Optionally, the name of the value column for the returned TimeSeries.
    dtype
        The desired NumPy dtype (np.float32 or np.float64) for the resulting series.
    tz
        Optionally, a time zone to convert the time index before computing attributes.
        Supports any type handled by pandas
        `tz_convert <https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.tz_convert.html>`__.

    Returns
    -------
    TimeSeries
        A new binary holiday TimeSeries instance.
    """
    time_index_ts, time_index = _process_time_index(
        time_index=time_index,
        tz=tz,
        until=until,
        add_length=add_length,
    )

    scope = range(time_index[0].year, (time_index[-1] + pd.Timedelta(days=1)).year)
    country_holidays = holidays.country_holidays(
        country_code, prov=prov, state=state, years=scope
    )
    index_series = pd.Series(time_index, index=time_index)
    values = index_series.apply(lambda x: x in country_holidays).astype(dtype)
    return TimeSeries(
        times=time_index_ts,
        values=values,
        components=pd.Index([column_name]),
        copy=False,
    )


def datetime_attribute_timeseries(
    time_index: pd.DatetimeIndex | TimeSeries,
    attribute: str,
    one_hot: bool = False,
    cyclic: bool = False,
    until: IntoTimeStamp | None = None,
    add_length: int = 0,
    dtype=np.float64,
    with_columns: list[str] | str | None = None,
    tz: TimeZone = None,
) -> TimeSeries:
    """
    Returns a new TimeSeries with index `time_index` and one or more dimensions containing
    (optionally one-hot encoded or cyclic encoded) pd.DatatimeIndex attribute information derived from the index.

    1-indexed attributes are shifted to enforce 0-indexing across all the encodings.

    Parameters
    ----------
    time_index
        Either a `pd.DatetimeIndex` attribute which will serve as the basis of the new column(s), or
        a `TimeSeries` whose time axis will serve this purpose.
    attribute
        An attribute of `pd.DatetimeIndex`, or `week` / `weekofyear` / `week_of_year` - e.g. "month", "day_of_week",
        "day", "hour", "minute", "second". See all available attributes `here
        <https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html>`__.
    one_hot
        Boolean value indicating whether to add the specified attribute as a one hot encoding
        (results in more columns).
    cyclic
        Boolean value indicating whether to add the specified attribute as a cyclic encoding.
        Alternative to one_hot encoding, enable only one of the two.
        (adds 2 columns, corresponding to sin and cos transformation)
    until
        Extend the time_index up until timestamp for datetime indexed series
        and int for range indexed series, should match or exceed forecasting window.
    add_length
        Extend the time_index by add_length, should match or exceed forecasting window.
        Set only one of until and add_length.
    dtype
        The desired NumPy dtype (np.float32 or np.float64) for the resulting series
    with_columns
        Optionally, specify the output component names.

        - If `one_hot` and `cyclic` are ``False``, must be a string
        - If `cyclic` is ``True``, must be a list of two strings. The first string for the sine, the second for the
          cosine component name.
        - If `one_hot` is ``True``, must be a list of strings of the same length as the generated one hot encoded
          features.
    tz
        Optionally, a time zone to convert the time index before computing attributes.
        Supports any type handled by pandas
        `tz_convert <https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.tz_convert.html>`__.

    Returns
    -------
    TimeSeries
        New datetime attribute TimeSeries instance.
    """

    time_index_ts, time_index = _process_time_index(
        time_index=time_index,
        tz=tz,
        until=until,
        add_length=add_length,
    )

    if not (
        hasattr(pd.DatetimeIndex, attribute)
        or (attribute in ["week", "weekofyear", "week_of_year"])
    ):
        raise_log(
            ValueError(
                f"attribute `{attribute}` needs to be an attribute of pd.DatetimeIndex. "
                "See all available attributes in "
                "https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html"
            ),
        )

    if one_hot and cyclic:
        raise_log(ValueError("set only one of one_hot or cyclic to true"))

    num_values_dict = {
        "month": 12,
        "day": 31,
        "weekday": 7,
        "dayofweek": 7,
        "day_of_week": 7,
        "hour": 24,
        "minute": 60,
        "second": 60,
        "microsecond": 1000000,
        "nanosecond": 1000,
        "quarter": 4,
        "dayofyear": 365,
        "day_of_year": 365,
        "week": 52,
        "weekofyear": 52,
        "week_of_year": 52,
    }

    if attribute not in ["week", "weekofyear", "week_of_year"]:
        values = getattr(time_index, attribute)
    else:
        values = (
            time_index.isocalendar()
            .set_index("week")
            .index.astype("int64")
            .rename("time")
        )

    # shift 1-indexed datetime attributes
    if attribute in ONE_INDEXED_FREQS:
        values -= 1

    # leap years insert an additional day on the 29th of February
    if attribute in {"dayofyear", "day_of_year"} and any(time_index.is_leap_year):
        num_values_dict[attribute] += 1

    # years contain an additional week if they are :
    # - a regular year starting on a thursday
    # - a leap year starting on a wednesday
    if attribute in {"week", "weekofyear", "week_of_year"}:
        years = time_index.year.unique()
        # check if year respect properties
        additional_week_year = any(
            ((not first_day.is_leap_year) and first_day.day_name() == "Thursday")
            or (first_day.is_leap_year and first_day.day_name() == "Wednesday")
            for first_day in [pd.Timestamp(f"{year}-01-01") for year in years]
        )
        # check if time index actually include the additional week
        additional_week_in_index = time_index[-1] - time_index[0] + pd.Timedelta(
            days=1
        ) >= pd.Timedelta(days=365)

        if additional_week_year and additional_week_in_index:
            num_values_dict[attribute] += 1

    if one_hot or cyclic:
        if attribute not in num_values_dict:
            raise_log(
                ValueError(
                    f"Given datetime attribute `{attribute}` not supported with one-hot or cyclical encoding. "
                    f"Supported datetime attribute: {list(num_values_dict.keys())}."
                ),
            )

    if one_hot:
        values_df = pd.get_dummies(values)
        # fill missing columns (in case not all values appear in time_index)
        attribute_range = np.arange(num_values_dict[attribute])
        is_missing = np.isin(attribute_range, values_df.columns.values, invert=True)
        # if there are attribute_range columns that are
        # not in values_df.columns.values
        if is_missing.any():
            dict_0 = {i: False for i in attribute_range[is_missing]}
            # Make a dataframe from the dictionary and concatenate it
            # to the values values_df  in which the existing columns
            values_df = pd.concat(
                [values_df, pd.DataFrame(dict_0, index=values_df.index)], axis=1
            ).sort_index(axis=1)
        else:
            values_df = values_df[attribute_range]

        if with_columns is None:
            with_columns = [
                attribute + "_" + str(column_name) for column_name in values_df.columns
            ]

        if len(with_columns) != len(values_df.columns):
            raise_log(
                ValueError(
                    "For the given case with `one_hot=True`,`with_columns` must be a list of strings of length "
                    f"{values_df.columns}."
                ),
            )

        values_df.columns = with_columns
    else:
        if cyclic:
            if attribute == "day":
                periods = time_index.days_in_month.values
                freq = 2 * np.pi * np.reciprocal(periods.astype(dtype))
            else:
                period = num_values_dict[attribute]
                freq = 2 * np.pi / period

            if with_columns is None:
                with_columns = [attribute + "_sin", attribute + "_cos"]

            if len(with_columns) != 2:
                raise_log(
                    ValueError(
                        "`with_columns` must be a list of two strings when `cyclic=True`. "
                        "The first string for the sine component name, the second for the cosine component name."
                    ),
                )
            values_df = pd.DataFrame({
                with_columns[0]: np.sin(freq * values),
                with_columns[1]: np.cos(freq * values),
            })
        else:
            if with_columns is None:
                with_columns = attribute
            if not isinstance(with_columns, str):
                raise_log(
                    ValueError(
                        "`with_columns` must be a string specifying the output component name."
                    ),
                )
            values_df = pd.DataFrame({with_columns: values})
    return TimeSeries(
        times=time_index_ts,
        values=values_df.values.astype(dtype),
        components=values_df.columns,
        copy=False,
    )


def _repeat_static_covariates(
    static_covariates: pd.DataFrame | None,
    n_repeats: int | Sequence[int],
) -> pd.DataFrame | None:
    """
    Maps the static covariates of a target series to the predicted likelihood parameters.

    The likelihood parameters are grouped by target component (`[comp1_param_1, ..., comp1_param_n, ...]`).
    Component-specific static covariates are repeated accordingly, so that each parameter gets the static covariates
    of the component it describes. Single-row static covariates apply to all parameters and are not repeated.

    Parameters
    ----------
    static_covariates
        The static covariates of the target series.
    n_repeats
        The number of likelihood parameters per target component. Either an integer if it is the same for all
        components, or a sequence with one value per component.
    """
    if static_covariates is None:
        return None
    if len(static_covariates) == 1:
        # `TimeSeries` overwrites the index; copy to not mutate the static covariates of the target series
        return static_covariates.copy()
    return static_covariates.iloc[
        np.repeat(np.arange(len(static_covariates)), n_repeats)
    ]


def _build_forecast_series(
    points_preds: np.ndarray | Sequence[np.ndarray],
    input_series: TimeSeries,
    custom_columns: list[str] | None = None,
    with_static_covs: bool = True,
    with_hierarchy: bool = True,
    pred_start: TimeStamp | None = None,
    time_index: TimeIndex | None = None,
    copy: bool = False,
    n_params_per_component: int | Sequence[int] | None = None,
) -> TimeSeries:
    """
    Builds a forecast time series starting after the end of an input time series, with the
    correct time index (or after the end of the input series, if specified).

    Parameters
    ----------
    points_preds
        Forecasted values, can be either the target(s) or parameters of the likelihood model
    input_series
        TimeSeries used as input for the prediction
    custom_columns
        New names for the forecast TimeSeries, used when the number of components changes
    with_static_covs
        If set to `False`, do not copy the input_series `static_covariates` attribute
    with_hierarchy
        If set to `False`, do not copy the input_series `hierarchy` attribute
    pred_start
        Optionally, give a custom prediction start point. Only effective if `time_index` is `None`.
    time_index
        Optionally, the index to use for the forecast time series.
    copy
        If set to `True`, a copy of the input series is made. Otherwise, the input series is used as a view.
    n_params_per_component
        Optionally, the number of likelihood parameters per component of `input_series`. Must be given if
        `points_preds` are likelihood parameters, to map the static covariates to the parameters.

    Returns
    -------
    TimeSeries
        New TimeSeries instance starting after the input series
    """
    if time_index is None:
        time_index_length = (
            len(points_preds)
            if isinstance(points_preds, np.ndarray)
            else len(points_preds[0])
        )
        time_index = _generate_new_dates(
            time_index_length,
            input_series=input_series,
            start=pred_start,
        )
    values = (
        points_preds
        if isinstance(points_preds, np.ndarray)
        else np.stack(points_preds, axis=2)
    )
    values = _maybe_cast_array_dtype(values, input_series.dtype)
    static_covariates = input_series.static_covariates if with_static_covs else None
    if n_params_per_component is not None:
        static_covariates = _repeat_static_covariates(
            static_covariates, n_repeats=n_params_per_component
        )
    return TimeSeries(
        times=time_index,
        values=values,
        freq=input_series.freq_str,
        components=input_series.columns if custom_columns is None else custom_columns,
        static_covariates=static_covariates,
        hierarchy=input_series.hierarchy if with_hierarchy else None,
        metadata=input_series.metadata,
        copy=copy,
    )


def _build_forecast_series_from_schema(
    values: np.ndarray,
    schema: dict[str, Any],
    pred_start: TimeStamp,
    predict_likelihood_parameters: bool,
    likelihood_component_names_fn: Callable | None = None,
    copy: bool = False,
) -> TimeSeries:
    """
    Builds a forecast time series from predicted values and `TimeSeries` schema starting at `pred_start`.

    Parameters
    ----------
    values
        Forecasted values, can be either the target(s) or parameters of the likelihood model
    schema
        Schema of the predicted target `TimeSeries`.
    pred_start
        The prediction start time.
    predict_likelihood_parameters
        Whether the values represent predicted likelihood parameters.
    likelihood_component_names_fn
        A function to compute the likelihood parameter component names. Only effective when
        `predict_likelihood_parameters=True`.
    copy
        If set to `True`, a copy of the input series is made. Otherwise, the input series is used as a view.

    Returns
    -------
    TimeSeries
        A new TimeSeries instance.
    """
    time_index = generate_index(
        start=pred_start,
        freq=schema["time_freq"],
        length=len(values),
        name=schema["time_name"],
    )
    if predict_likelihood_parameters:
        if likelihood_component_names_fn is None:
            raise_log(
                ValueError(
                    "Must pass `likelihood_component_names_fn` with "
                    "`predict_likelihood_parameters=True`"
                ),
            )
        columns = likelihood_component_names_fn(components=schema["columns"])
        # torch models predict the same number of parameters for each component
        static_covariates = _repeat_static_covariates(
            schema[STATIC_COV_TAG], n_repeats=len(columns) // len(schema["columns"])
        )
        hierarchy = None
    else:
        columns = schema["columns"]
        static_covariates = schema[STATIC_COV_TAG]
        hierarchy = schema[HIERARCHY_TAG]

    # only torch models use this helper, we do not cast the data type to the input series' type
    # since we support custom model precision
    return TimeSeries(
        times=time_index,
        values=values,
        components=columns,
        static_covariates=static_covariates,
        hierarchy=hierarchy,
        metadata=schema[METADATA_TAG],
        copy=copy,
    )


def _generate_new_dates(
    n: int, input_series: TimeSeries, start: TimeStamp | None = None
) -> TimeIndex:
    """
    Generates `n` new dates after the end of the specified series
    """
    if start is None:
        last = input_series.end_time()
        start = last + input_series.freq
    return generate_index(
        start=start,
        freq=input_series.freq,
        length=n,
        name=input_series._time_index.name,
    )


def _process_time_index(
    time_index: TimeSeries | pd.DatetimeIndex,
    tz: TimeZone = None,
    until: IntoTimeStamp | None = None,
    add_length: int = 0,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """
    Extracts the time index, and optionally adds some time steps after the end of the index, and/or converts the
    index to another time zone.

    Returns a tuple of pd.DatetimeIndex with the first being the naive time index for generating a new TimeSeries,
    and the second being the one used for generating datetime attributes and holidays in a potentially different
    time zone.
    """
    if isinstance(time_index, TimeSeries):
        time_index = time_index.time_index

    if not isinstance(time_index, pd.DatetimeIndex):
        raise_log(
            ValueError(
                "`time_index` must be a pandas `DatetimeIndex` or a `TimeSeries` indexed with a `DatetimeIndex`."
            ),
        )
    if time_index.tz is not None:
        raise_log(
            ValueError("`time_index` must be time zone naive."),
        )
    time_index = _extend_time_index_until(
        time_index, until, add_length, time_index.name
    )

    # convert to another time zone
    if tz is not None:
        time_index_ = time_index.tz_localize("UTC").tz_convert(tz)
    else:
        time_index_ = time_index
    return time_index, time_index_
