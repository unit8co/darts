from datetime import UTC
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from darts import TimeSeries
from darts.tests.parametrize_helpers import param_product
from darts.utils.timeseries_generation import (
    ONE_INDEXED_FREQS,
    _build_forecast_series,
    _build_forecast_series_from_schema,
    autoregressive_timeseries,
    constant_timeseries,
    datetime_attribute_timeseries,
    gaussian_timeseries,
    generate_index,
    holidays_timeseries,
    linear_timeseries,
    random_walk_timeseries,
    sine_timeseries,
)


class TestTimeSeriesGeneration:
    def test_constant_timeseries(self):
        # testing parameters
        value = 5

        def test_routine(start, end=None, length=None):
            # testing for constant value
            constant_ts = constant_timeseries(
                start=start, end=end, value=value, length=length
            )
            value_set = set(constant_ts.values().flatten())
            assert len(value_set) == 1
            assert len(constant_ts) == length_assert

        for length_assert in [1, 2, 5, 10, 100]:
            test_routine(start=0, length=length_assert)
            test_routine(start=0, end=length_assert - 1)
            test_routine(start=pd.Timestamp("2000-01-01"), length=length_assert)
            end_date = generate_index(
                start=pd.Timestamp("2000-01-01"), length=length_assert
            )[-1]
            test_routine(start=pd.Timestamp("2000-01-01"), end=end_date)

    def test_linear_timeseries(self):
        # testing parameters
        start_value = 5
        end_value = 12

        def test_routine(start, end=None, length=None):
            # testing for start value, end value and delta between two adjacent entries
            linear_ts = linear_timeseries(
                start=start,
                end=end,
                length=length,
                start_value=start_value,
                end_value=end_value,
            )
            assert linear_ts.values()[0][0] == start_value
            assert linear_ts.values()[-1][0] == end_value
            assert (
                round(
                    abs(
                        linear_ts.values()[-1][0]
                        - linear_ts.values()[-2][0]
                        - (end_value - start_value) / (length_assert - 1)
                    ),
                    7,
                )
                == 0
            )
            assert len(linear_ts) == length_assert

        for length_assert in [2, 5, 10, 100]:
            test_routine(start=0, length=length_assert)
            test_routine(start=0, end=length_assert - 1)
            test_routine(start=pd.Timestamp("2000-01-01"), length=length_assert)
            end_date = generate_index(
                start=pd.Timestamp("2000-01-01"), length=length_assert
            )[-1]
            test_routine(start=pd.Timestamp("2000-01-01"), end=end_date)

    def test_sine_timeseries(self):
        # testing parameters
        value_amplitude = 5
        value_y_offset = -3

        def test_routine(start, end=None, length=None):
            # testing for correct value range
            sine_ts = sine_timeseries(
                start=start,
                end=end,
                length=length,
                value_amplitude=value_amplitude,
                value_y_offset=value_y_offset,
            )
            assert (sine_ts <= value_y_offset + value_amplitude).all()
            assert (sine_ts >= value_y_offset - value_amplitude).all()
            assert len(sine_ts) == length_assert

        for length_assert in [1, 2, 5, 10, 100]:
            test_routine(start=0, length=length_assert)
            test_routine(start=0, end=length_assert - 1)
            test_routine(start=pd.Timestamp("2000-01-01"), length=length_assert)
            end_date = generate_index(
                start=pd.Timestamp("2000-01-01"), length=length_assert
            )[-1]
            test_routine(start=pd.Timestamp("2000-01-01"), end=end_date)

    def test_gaussian_timeseries(self):
        # testing for correct length
        def test_routine(start, end=None, length=None):
            gaussian_ts = gaussian_timeseries(start=start, end=end, length=length)
            assert len(gaussian_ts) == length_assert

        for length_assert in [1, 2, 5, 10, 100]:
            test_routine(start=0, length=length_assert)
            test_routine(start=0, end=length_assert - 1)
            test_routine(start=pd.Timestamp("2000-01-01"), length=length_assert)
            end_date = generate_index(
                start=pd.Timestamp("2000-01-01"), length=length_assert
            )[-1]
            test_routine(start=pd.Timestamp("2000-01-01"), end=end_date)

    def test_random_walk_timeseries(self):
        # testing for correct length
        def test_routine(start, end=None, length=None):
            random_walk_ts = random_walk_timeseries(start=start, end=end, length=length)
            assert len(random_walk_ts) == length_assert

        for length_assert in [1, 2, 5, 10, 100]:
            test_routine(start=0, length=length_assert)
            test_routine(start=0, end=length_assert - 1)
            test_routine(start=pd.Timestamp("2000-01-01"), length=length_assert)
            end_date = generate_index(
                start=pd.Timestamp("2000-01-01"), length=length_assert
            )[-1]
            test_routine(start=pd.Timestamp("2000-01-01"), end=end_date)

    def test_holidays_timeseries(self):
        time_index_1 = pd.date_range(
            periods=365 * 3, freq="D", start=pd.Timestamp("2012-01-01")
        )
        time_index_2 = pd.date_range(
            periods=365 * 3, freq="D", start=pd.Timestamp("2014-12-24")
        )
        time_index_3 = pd.date_range(
            periods=10, freq="YE", start=pd.Timestamp("1960-01-01")
        ) + pd.Timedelta(days=1)

        # testing we have at least one holiday flag in each year
        def test_routine(
            time_index,
            country_code,
            until: int | pd.Timestamp | str = 0,
            add_length=0,
        ):
            ts = holidays_timeseries(
                time_index, country_code, until=until, add_length=add_length
            )
            assert all(ts.to_dataframe().groupby(pd.Grouper(freq="YE")).sum().values)

        for time_index in [time_index_1, time_index_2, time_index_3]:
            for country_code in ["US", "CH", "AR"]:
                test_routine(time_index, country_code)

        # test extend time index
        test_routine(time_index_1, "US", add_length=365)
        test_routine(time_index_1, "CH", until="2016-01-01")
        test_routine(time_index_1, "CH", until="20160101")
        test_routine(time_index_1, "AR", until=pd.Timestamp("2016-01-01"))

        # test overflow
        with pytest.raises(pd.errors.OutOfBoundsDatetime):
            holidays_timeseries(time_index_1, "US", add_length=int(1e9))

        # test date is too short
        with pytest.raises(ValueError):
            holidays_timeseries(time_index_2, "US", until="2016-01-01")

        # test wrong timestamp
        with pytest.raises(ValueError):
            holidays_timeseries(time_index_3, "US", until=163)

        # test non time zone-naive
        with pytest.raises(ValueError):
            holidays_timeseries(time_index_3.tz_localize("UTC"), "US", until=163)

        # test holiday with and without time zone, 1st of August is national holiday in Switzerland
        # time zone naive (e.g. in UTC)
        idx = generate_index(
            start=pd.Timestamp("2000-07-31 22:00:00"), length=3, freq="h"
        )
        ts = holidays_timeseries(idx, country_code="CH")
        np.testing.assert_array_almost_equal(ts.values()[:, 0], np.array([0, 0, 1]))

        # Europe/Berlin shifts local midnight vs UTC (summer index → +2 h vs UTC)
        ts = holidays_timeseries(idx, country_code="CH", tz="Europe/Berlin")
        np.testing.assert_array_almost_equal(ts.values()[:, 0], np.array([1, 1, 1]))

        # check same from TimeSeries
        series = TimeSeries.from_times_and_values(times=idx, values=np.arange(len(idx)))
        ts = holidays_timeseries(series, country_code="CH", tz="Europe/Berlin")
        np.testing.assert_array_almost_equal(ts.values()[:, 0], np.array([1, 1, 1]))

    def test_generate_index(self):
        def test_routine(
            expected_length,
            expected_start,
            expected_end,
            start,
            end=None,
            length=None,
            freq=None,
        ):
            index = generate_index(start=start, end=end, length=length, freq=freq)
            assert len(index) == expected_length
            assert index[0] == expected_start
            assert index[-1] == expected_end

        for length in [1, 2, 5, 50]:
            for start in [0, 1, 9]:
                # test pd.RangeIndex with varying step sizes
                for step in [1, 2, 4]:
                    expected_start = start
                    expected_end = start + (length - 1) * step
                    freq = None if step == 1 else step
                    test_routine(
                        expected_length=length,
                        expected_start=expected_start,
                        expected_end=expected_end,
                        start=start,
                        length=length,
                        freq=freq,
                    )

                    test_routine(
                        expected_length=length,
                        expected_start=expected_start,
                        expected_end=expected_end,
                        start=start,
                        end=expected_end,
                        freq=step,
                    )

                    test_routine(
                        expected_length=length,
                        expected_start=expected_start,
                        expected_end=expected_end,
                        start=None,
                        end=expected_end,
                        length=length,
                        freq=step,
                    )

                    if start == 0:
                        continue

                    # test pd.DatetimeIndex with a start date within 01 and 09
                    start_date = pd.Timestamp(f"2000-01-0{start}")
                    dates = generate_index(
                        start=start_date,
                        length=length,
                        freq="D" if step == 1 else f"{step}D",
                    )
                    start_assert, end_assert = dates[0], dates[-1]
                    test_routine(
                        expected_length=length,
                        expected_start=start_assert,
                        expected_end=end_assert,
                        start=start_assert,
                        length=length,
                        freq="D" if step == 1 else f"{step}D",
                    )
                    test_routine(
                        expected_length=length,
                        expected_start=start_assert,
                        expected_end=end_assert,
                        start=start_assert,
                        end=end_assert,
                        freq="D" if step == 1 else f"{step}D",
                    )
                    test_routine(
                        expected_length=length,
                        expected_start=start_assert,
                        expected_end=end_assert,
                        start=None,
                        end=end_assert,
                        length=length,
                        freq="D" if step == 1 else f"{step}D",
                    )

        # `start`, `end` and `length` cannot both be set simultaneously
        with pytest.raises(ValueError):
            generate_index(start=0, end=9, length=10)
        # same as above but `start` defaults to timestamp '2000-01-01' in all timeseries generation functions
        with pytest.raises(ValueError):
            linear_timeseries(end=9, length=10)

        # exactly two of [`start`, `end`, `length`] must be set
        with pytest.raises(ValueError):
            generate_index(start=0)
        with pytest.raises(ValueError):
            generate_index(start=None, end=1)
        with pytest.raises(ValueError):
            generate_index(start=None, end=None, length=10)

        # `start` and `end` must have same type
        with pytest.raises(ValueError):
            generate_index(start=0, end=pd.Timestamp("2000-01-01"))
        with pytest.raises(ValueError):
            generate_index(start=pd.Timestamp("2000-01-01"), end=10)

    def test_autoregressive_timeseries(self):
        # testing for correct length
        def test_length(start, end=None, length=None):
            autoregressive_ts = autoregressive_timeseries(
                coef=[-1, 1.618], start=start, end=end, length=length
            )
            assert len(autoregressive_ts) == length_assert

        # testing for correct calculation
        def test_calculation(coef):
            autoregressive_values = autoregressive_timeseries(
                coef=coef, length=10
            ).values()
            for idx, val in enumerate(autoregressive_values[len(coef) :]):
                assert val == np.dot(
                    coef, autoregressive_values[idx : idx + len(coef)].ravel()
                )

        for length_assert in [1, 2, 5, 10]:
            test_length(start=0, length=length_assert)
            test_length(start=0, end=length_assert - 1)
            test_length(start=pd.Timestamp("2000-01-01"), length=length_assert)
            end_date = generate_index(
                start=pd.Timestamp("2000-01-01"), length=length_assert
            )[-1]
            test_length(start=pd.Timestamp("2000-01-01"), end=end_date)

        for coef_assert in [[-1], [-1, 1.618], [1, 2, 3]]:
            test_calculation(coef=coef_assert)

    @staticmethod
    def helper_routine(idx, attr, vals_exp, **kwargs):
        ts = datetime_attribute_timeseries(idx, attribute=attr, **kwargs)
        vals_exp = np.array(vals_exp, dtype=ts.dtype)
        if len(vals_exp.shape) == 1:
            vals_act = ts.values()[:, 0]
        else:
            vals_act = ts.values()
        np.testing.assert_array_almost_equal(vals_act, vals_exp)

    def test_datetime_attribute_timeseries_wrong_args(self):
        idx = generate_index(start=pd.Timestamp("2000-01-01"), length=48, freq="h")
        # no pd.DatetimeIndex
        with pytest.raises(ValueError) as err:
            self.helper_routine(
                pd.RangeIndex(start=0, stop=len(idx)),
                "h",
                vals_exp=np.arange(len(idx)),
            )
        assert str(err.value).startswith(
            "`time_index` must be a pandas `DatetimeIndex`"
        )

        # invalid attribute
        with pytest.raises(ValueError) as err:
            self.helper_routine(idx, "h", vals_exp=np.arange(len(idx)))
        assert str(err.value).startswith(
            f"attribute `{'h'}` needs to be an attribute of pd.DatetimeIndex."
        )

        # no time zone aware index
        with pytest.raises(ValueError) as err:
            self.helper_routine(
                idx.tz_localize("UTC"), "h", vals_exp=np.arange(len(idx))
            )
        assert "`time_index` must be time zone naive." == str(err.value)

    def test_datetime_attribute_timeseries(self):
        idx = generate_index(start=pd.Timestamp("2000-01-01"), length=48, freq="h")
        # ===> datetime attribute
        # hour
        vals = [i for i in range(24)] * 2
        self.helper_routine(idx, "hour", vals_exp=vals)

        # hour from TimeSeries
        self.helper_routine(
            TimeSeries.from_times_and_values(times=idx, values=np.arange(len(idx))),
            "hour",
            vals_exp=vals,
        )

        # tz=timezone.utc is the same as tz=None
        self.helper_routine(idx, "hour", vals_exp=vals, tz=UTC)

        # tz="Europe/Berlin" is +1 hour to UTC
        vals = vals[1:] + [0]
        self.helper_routine(idx, "hour", vals_exp=vals, tz="Europe/Berlin")

        # tz=ZoneInfo("Europe/Berlin") is the same as tz="Europe/Berlin"
        self.helper_routine(idx, "hour", vals_exp=vals, tz=ZoneInfo("Europe/Berlin"))

        # day, 0-indexed
        vals = [0] * 24 + [1] * 24
        self.helper_routine(idx, "day", vals_exp=vals)

        # dayofweek
        vals = [5] * 24 + [6] * 24
        self.helper_routine(idx, "dayofweek", vals_exp=vals)

        # month, 0-indexed
        vals = [0] * 48
        self.helper_routine(idx, "month", vals_exp=vals)

    @pytest.mark.parametrize(
        "config",
        [
            ("ME", "month", 12),
            ("h", "hour", 24),
            ("D", "weekday", 7),
            ("s", "second", 60),
            ("W", "weekofyear", 52),
            ("D", "dayofyear", 365),
            ("QE", "quarter", 4),
        ],
    )
    def test_datetime_attribute_timeseries_indexing_shift(self, config):
        """Check that the original indexing of the attribute is properly shifted to obtain 0-indexing when
        the start timestamp of the index is the first possible value of the attribute

        Note: 2001 is neither leap year nor a year with 53 weeks
        """
        (
            base_freq,
            attribute_freq,
            period,
        ) = config
        start_timestamp = "2001-01-01 00:00:00"

        idx = generate_index(
            start=pd.Timestamp(start_timestamp), length=1, freq=base_freq
        )

        # default encoding should be 0
        vals_exp = np.zeros((1, 1))
        self.helper_routine(
            idx, attribute_freq, vals_exp=vals_exp, one_hot=False, cyclic=False
        )

        # one-hot encoding must be 1 in the first column
        vals_exp = np.zeros((1, period))
        vals_exp[0, 0] = 1
        self.helper_routine(idx, attribute_freq, vals_exp=vals_exp, one_hot=True)

        # cyclic encoding must start at t=0
        vals_exp = np.array([[np.sin(0), np.cos(0)]])
        self.helper_routine(idx, attribute_freq, vals_exp=vals_exp, cyclic=True)

    @pytest.mark.parametrize(
        "config",
        [
            ("ME", "month", 12),
            ("h", "hour", 24),
            ("D", "weekday", 7),
            ("s", "second", 60),
            ("W", "weekofyear", 52),
            ("QE", "quarter", 4),
            ("D", "dayofyear", 365),
        ],
    )
    def test_datetime_attribute_timeseries_one_hot(self, config):
        """Verifying that proper one hot encoding is generated (not leap year)"""
        base_freq, attribute_freq, period = config
        # first quarter/year, month/year, week/year, day/year, day/week, hour/day, second/hour
        simple_start = pd.Timestamp("2001-01-01 00:00:00")
        idx = generate_index(start=simple_start, length=period, freq=base_freq)
        vals = np.eye(period)

        # simple start
        self.helper_routine(idx, attribute_freq, vals_exp=vals, one_hot=True)
        # with time-zone
        if attribute_freq == "hour":
            # shift to mimic conversion from UTC to Europe/Berlin
            vals = np.roll(vals, shift=-1, axis=0)
        self.helper_routine(
            idx, attribute_freq, vals_exp=vals, tz="Europe/Berlin", one_hot=True
        )

        # missing values
        cut_period = period // 3
        idx = generate_index(start=simple_start, length=cut_period, freq=base_freq)
        vals = np.eye(period)
        # removing missing rows
        vals = vals[:cut_period]
        # mask missing attribute values
        vals[:, cut_period:] = 0

        self.helper_routine(idx, attribute_freq, vals_exp=vals, one_hot=True)

        # shifted time index
        shifted_start = pd.Timestamp("2001-05-05 05:00:05")
        # 5th month/year, day/week, hour/day, second/hour
        shift = 5
        # 125th day of year
        if attribute_freq == "dayofyear":
            shift = 125
        # 18th week of year
        if attribute_freq == "weekofyear":
            shift = 18
        # 2nd quarter of the year
        elif attribute_freq == "quarter":
            shift = 2

        # account for 1-indexing of the attribute
        if attribute_freq in ONE_INDEXED_FREQS:
            shift -= 1

        idx = generate_index(start=shifted_start, length=period, freq=base_freq)
        vals = np.eye(period)
        # shift values
        vals = np.roll(vals, shift=-shift, axis=0)

        self.helper_routine(idx, attribute_freq, vals_exp=vals, one_hot=True)

    @pytest.mark.parametrize("config", [("h", "hour", 24), ("ME", "month", 12)])
    def test_datetime_attribute_timeseries_cyclic(self, config):
        base_freq, attribute_freq, period = config
        idx = generate_index(
            start=pd.Timestamp("2000-01-01"), length=2 * period, freq=base_freq
        )

        freq = 2 * np.pi / period
        vals_dta = [i for i in range(period)] * 2
        vals = np.array(vals_dta)
        sin_vals = np.sin(freq * vals)[:, None]
        cos_vals = np.cos(freq * vals)[:, None]
        vals_exp = np.concatenate([sin_vals, cos_vals], axis=1)
        self.helper_routine(idx, attribute_freq, vals_exp=vals_exp, cyclic=True)

        # with time-zone conversion
        if attribute_freq == "hour":
            # UTC to Europe/Berlin shift by 1 hour
            vals = np.array(vals_dta[1:] + vals_dta[0:1])
        sin_vals = np.sin(freq * vals)[:, None]
        cos_vals = np.cos(freq * vals)[:, None]
        vals_exp = np.concatenate([sin_vals, cos_vals], axis=1)
        self.helper_routine(
            idx, attribute_freq, vals_exp=vals_exp, tz="Europe/Berlin", cyclic=True
        )

    def test_datetime_attribute_timeseries_leap_years(self):
        """Check that the additional day of leap years is properly handled"""
        days_leap_year = 366
        # 2000 is a leap year, contains 366 days
        index = pd.date_range(
            start=pd.Timestamp("2000-01-01"), end=pd.Timestamp("2000-12-31"), freq="D"
        )
        assert len(index) == days_leap_year
        vals_exp = np.arange(days_leap_year)
        self.helper_routine(index, "day_of_year", vals_exp=vals_exp)
        # full leap year, the encoding is a diagonal matrix
        vals_exp = np.eye(days_leap_year)
        self.helper_routine(index, "day_of_year", vals_exp=vals_exp, one_hot=True)

        # partial leap year, the encoding should still contain 366 columns
        index_partial = index[30:72]
        # remove the missing rows
        vals_exp = vals_exp[30:72]
        # mask the missing dates
        vals_exp[:, :30] = 0
        vals_exp[:, 73:] = 0
        self.helper_routine(
            index_partial, "day_of_year", vals_exp=vals_exp, one_hot=True
        )

        # index containing both a regular year and leap year, for a total of 731 days
        index_long = pd.date_range(
            start=pd.Timestamp("1999-01-01"), end=pd.Timestamp("2000-12-31"), freq="D"
        )
        assert len(index_long) == 731
        # leap year encoding is a diagonal matrix
        leap_year_oh = np.eye(days_leap_year)
        # regular year drops the last day row
        regular_year_oh = np.eye(days_leap_year)
        regular_year_oh = regular_year_oh[:-1]
        vals_exp = np.concatenate([regular_year_oh, leap_year_oh])
        self.helper_routine(index_long, "day_of_year", vals_exp=vals_exp, one_hot=True)

    @pytest.mark.parametrize("year", [1998, 2020])
    def test_datetime_attribute_timeseries_special_years(self, year):
        """Check that years with 53 weeks are is properly handled:
        - 1998 is a regular year starting on a thursday
        - 2020 is a leap year starting on a wednesday
        """

        start_date = pd.Timestamp(f"{year}-01-01")
        end_date = pd.Timestamp(f"{year}-12-31")

        # the 53th week appear when created with freq="D"
        weeks_special_year = 53
        index = pd.date_range(start=start_date, end=end_date, freq="D")
        assert index[-1].week == weeks_special_year
        vals_exp = np.zeros((len(index), weeks_special_year))
        # first week is incomplete, its length depend on the first day of the year
        week_shift = index[0].weekday()
        for week_index in range(weeks_special_year):
            week_start = max(7 * week_index - week_shift, 0)
            week_end = 7 * (week_index + 1) - week_shift
            vals_exp[week_start:week_end, week_index] = 1
        self.helper_routine(index, "week_of_year", vals_exp=vals_exp, one_hot=True)

        # the 53th week is omitted from index when created with freq="W"
        index_weeks = pd.date_range(start=start_date, end=end_date, freq="W")
        assert len(index_weeks) == weeks_special_year - 1
        # and 53th week properly excluded from the encoding
        vals_exp = np.eye(weeks_special_year - 1)[: len(index_weeks)]
        assert vals_exp.shape[1] == weeks_special_year - 1
        self.helper_routine(
            index_weeks, "week_of_year", vals_exp=vals_exp, one_hot=True
        )

        # extending the time index with the days missing from the incomplete first week
        index_weeks_ext = pd.date_range(
            start=start_date, end=end_date + pd.Timedelta(days=6 - week_shift), freq="W"
        )
        assert len(index_weeks_ext) == weeks_special_year
        # the 53th week is properly appearing in the encoding
        vals_exp = np.eye(weeks_special_year)
        assert vals_exp.shape[1] == weeks_special_year
        self.helper_routine(
            index_weeks_ext, "week_of_year", vals_exp=vals_exp, one_hot=True
        )

    @pytest.mark.parametrize("is_dt", [True, False])
    def test_build_forecast_series_from_schema(self, is_dt):
        components = ["total", "b"]
        if is_dt:
            idx = pd.date_range("2000-01-01", freq="d", periods=3)
        else:
            idx = pd.RangeIndex(start=0, stop=3, step=1)
        vals = np.zeros((len(idx), len(components)))
        static_covs = pd.DataFrame({"sc1": [1.0]})
        series = TimeSeries.from_times_and_values(
            times=idx,
            values=vals,
            columns=components,
            static_covariates=static_covs,
            metadata={"md1": "dummy1"},
            hierarchy={"b": ["total"]},
        )

        # building a forecast series from values, schema and start being the same, yields identical `TimeSeries`
        series_new = _build_forecast_series_from_schema(
            values=vals,
            schema=series.schema(),
            pred_start=series.start_time(),
            predict_likelihood_parameters=False,
        )

        assert series_new == series

        # `predict_likelihood_parameters` requires a function to generate the component names
        with pytest.raises(ValueError) as exc:
            _build_forecast_series_from_schema(
                values=vals,
                schema=series.schema(),
                pred_start=series.start_time(),
                predict_likelihood_parameters=True,
                likelihood_component_names_fn=None,
            )
        assert str(exc.value) == (
            "Must pass `likelihood_component_names_fn` with `predict_likelihood_parameters=True`"
        )

        # creating some dummy likelihood parameter names should be represented as columns in the new series
        def components_f(*args, **kwargs):
            return ["new1", "new2"]

        series_new = _build_forecast_series_from_schema(
            values=vals,
            schema=series.schema(),
            pred_start=series.start_time(),
            predict_likelihood_parameters=True,
            likelihood_component_names_fn=components_f,
        )
        series_renamed = series.with_columns_renamed(["total", "b"], ["new1", "new2"])
        # hierarchy is not transferred due to `components_f`
        assert series_new.hierarchy is None
        assert series_new.static_covariates.equals(series.static_covariates)
        assert series_new != series_renamed

        # adding information back yields equality
        series_new = series_new.with_hierarchy({"new2": ["new1"]})
        assert series_new == series_renamed

    @pytest.mark.parametrize(
        "config",
        [
            # (static covariate values, n parameters per component, expected values)
            ([1.0], 2, [1.0]),
            ([1.0, 2.0], 2, [1.0, 1.0, 2.0, 2.0]),
            ([1.0, 2.0], [1, 3], [1.0, 2.0, 2.0, 2.0]),
        ],
    )
    def test_build_forecast_series_likelihood_parameters_static_covs(self, config):
        """Static covariates are mapped from the target components to their likelihood parameters."""
        sc_vals, n_params, sc_vals_expected = config
        series = TimeSeries.from_values(
            np.zeros((3, 2)),
            columns=["a", "b"],
            static_covariates=pd.DataFrame({"sc1": sc_vals}),
        )
        static_covs = series.static_covariates.copy()
        names = ["p0", "p1", "p2", "p3"]

        preds = [
            _build_forecast_series(
                points_preds=np.zeros((2, 4, 1)),
                input_series=series,
                custom_columns=names,
                with_hierarchy=False,
                n_params_per_component=n_params,
            )
        ]
        if isinstance(n_params, int):
            preds.append(
                _build_forecast_series_from_schema(
                    values=np.zeros((2, 4, 1)),
                    schema=series.schema(copy=False),
                    pred_start=series.end_time() + series.freq,
                    predict_likelihood_parameters=True,
                    likelihood_component_names_fn=lambda components: names,
                )
            )
        for pred in preds:
            assert pred.static_covariates["sc1"].tolist() == sc_vals_expected
            if len(sc_vals) > 1:
                assert pred.static_covariates.index.tolist() == names
        # the static covariates of the input series were not mutated
        pd.testing.assert_frame_equal(series.static_covariates, static_covs)

    @pytest.mark.parametrize(
        "config",
        param_product(
            [np.float32, np.float64],
            [
                (autoregressive_timeseries, {"coef": [1.0]}, False),
                (constant_timeseries, {}, False),
                (datetime_attribute_timeseries, {"attribute": "dayofweek"}, True),
                (gaussian_timeseries, {}, False),
                (holidays_timeseries, {"country_code": "CH"}, True),
                (linear_timeseries, {}, False),
                (random_walk_timeseries, {}, False),
                (sine_timeseries, {}, False),
            ],
        ),
    )
    def test_generation_dtype(self, config):
        dtype, (gen_func, gen_kwargs, requires_idx) = config

        if requires_idx:
            gen_kwargs["time_index"] = generate_index(
                start="2000-01-01", length=10, freq="D"
            )
        else:
            gen_kwargs["length"] = 10

        # generate a TimeSeries with the specified dtype
        ts = gen_func(dtype=dtype, **gen_kwargs)

        # check that the dtype of the values is as expected
        assert ts.dtype == dtype


class TestTimeSeriesGenerationInputValidation:
    def test_gaussian_timeseries_wrong_mean_shape(self):
        with pytest.raises(ValueError, match="vector of means"):
            gaussian_timeseries(length=10, mean=np.ones(5))

    def test_gaussian_timeseries_wrong_std_shape(self):
        with pytest.raises(ValueError, match="matrix of standard deviations"):
            gaussian_timeseries(length=10, std=np.ones((5, 5)))
        with pytest.raises(ValueError, match="matrix of standard deviations"):
            gaussian_timeseries(start=0, end=9, std=np.ones((5, 5)))

    @pytest.mark.parametrize(
        "index_kwargs",
        [
            {"length": 10},
            {"start": 0, "end": 9},
            {"start": pd.Timestamp("2000-01-01"), "end": pd.Timestamp("2000-01-10")},
        ],
    )
    def test_gaussian_timeseries_covariance_matrix(self, index_kwargs):
        mean = np.arange(10, dtype=float)

        # a zero covariance matrix returns exactly the mean
        ts = gaussian_timeseries(mean=mean, std=np.zeros((10, 10)), **index_kwargs)
        assert len(ts) == 10
        np.testing.assert_array_equal(ts.values().flatten(), mean)

        ts = gaussian_timeseries(mean=mean, std=np.eye(10), **index_kwargs)
        assert len(ts) == 10

    def test_autoregressive_timeseries_start_values_length(self):
        with pytest.raises(ValueError, match="start_values must have same length"):
            autoregressive_timeseries(coef=[1.0, 0.5], start_values=[1.0], length=10)

    def test_extend_time_index_until_both_set(self):
        from darts.utils.timeseries_generation import _extend_time_index_until

        idx = generate_index(start="2000-01-01", length=10, freq="D")
        with pytest.raises(ValueError, match="set only one of"):
            _extend_time_index_until(
                idx, until=pd.Timestamp("2001-01-01"), add_length=5, name="test"
            )

    def test_datetime_attribute_one_hot_and_cyclic(self):
        idx = generate_index(start="2000-01-01", length=10, freq="D")
        with pytest.raises(ValueError, match="set only one of one_hot or cyclic"):
            datetime_attribute_timeseries(
                idx, attribute="month", one_hot=True, cyclic=True
            )

    def test_datetime_attribute_with_columns_one_hot_wrong_length(self):
        idx = generate_index(start="2000-01-01", length=365, freq="D")
        with pytest.raises(ValueError, match="with_columns.*must be a list of strings"):
            datetime_attribute_timeseries(
                idx, attribute="month", one_hot=True, with_columns=["a", "b"]
            )

    def test_datetime_attribute_with_columns_cyclic_wrong_length(self):
        idx = generate_index(start="2000-01-01", length=10, freq="D")
        with pytest.raises(ValueError, match="must be a list of two strings"):
            datetime_attribute_timeseries(
                idx, attribute="month", cyclic=True, with_columns=["a"]
            )

    def test_datetime_attribute_with_columns_plain_not_string(self):
        idx = generate_index(start="2000-01-01", length=10, freq="D")
        with pytest.raises(ValueError, match="must be a string"):
            datetime_attribute_timeseries(idx, attribute="month", with_columns=["a"])
