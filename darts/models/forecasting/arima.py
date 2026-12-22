"""
ARIMA
-----

Models for ARIMA (Autoregressive integrated moving average) [1]_.
The implementations is wrapped around `statsmodels <https://github.com/statsmodels/statsmodels>`__.

References
----------
.. [1] https://wikipedia.org/wiki/Autoregressive_integrated_moving_average
"""

import inspect
from collections.abc import Sequence
from typing import Literal, TypeAlias

from sklearn.utils import check_random_state
from statsmodels.tsa.arima.model import ARIMA as staARIMA

from darts import TimeSeries
from darts.logging import get_logger, raise_log
from darts.models.forecasting.forecasting_model import (
    TransferableFutureCovariatesLocalForecastingModel,
)
from darts.utils._statsmodels_utils import SM_RNG_KWARG
from darts.utils.utils import random_method

logger = get_logger(__name__)


IntOrIntSequence: TypeAlias = int | Sequence[int]

# arguments of statsmodels' `ARIMA` that Darts sets itself and therefore cannot be passed by the user
_DARTS_SET_STATSMODELS_ARGS = frozenset({
    "endog",
    "exog",
    "order",
    "seasonal_order",
    "trend",
})


def _validate_model_kwargs(model_kwargs: dict) -> dict:
    """Checks that all `model_kwargs` are accepted by statsmodels' `ARIMA` and not set by Darts."""
    allowed = set(inspect.signature(staARIMA.__init__).parameters) - {"self"}
    reserved = model_kwargs.keys() & _DARTS_SET_STATSMODELS_ARGS
    if reserved:
        raise_log(
            ValueError(
                f"`{sorted(reserved)}` are set by Darts and cannot be passed to `ARIMA`."
            )
        )
    unknown = model_kwargs.keys() - allowed
    if unknown:
        raise_log(
            ValueError(
                f"Unknown arguments for `ARIMA`: {sorted(unknown)}. Accepted arguments are the "
                f"statsmodels `ARIMA` arguments: {sorted(allowed - _DARTS_SET_STATSMODELS_ARGS)}."
            )
        )
    return dict(model_kwargs)


class ARIMA(TransferableFutureCovariatesLocalForecastingModel):
    @random_method
    def __init__(
        self,
        p: IntOrIntSequence = 12,
        d: int = 1,
        q: IntOrIntSequence = 0,
        seasonal_order: tuple[int, IntOrIntSequence, IntOrIntSequence, int] = (
            0,
            0,
            0,
            0,
        ),
        trend: Literal["n", "c", "t", "ct"] | list[int] | None = None,
        random_state: int | None = None,
        add_encoders: dict | None = None,
        min_train_length: int | None = None,
        **model_kwargs,
    ):
        """ARIMA
        ARIMA-type models extensible with exogenous variables (future covariates)
        and seasonal components.

        Parameters
        ----------
        p : int | Sequence[int]
            Order (number of time lags) of the autoregressive model (AR).
            If a sequence of integers, specifies the exact lags to include.
        d : int
            The order of differentiation; i.e., the number of times the data
            have had past values subtracted (I).
        q : int | Sequence[int]
            The size of the moving average window (MA).
            If a sequence of integers, specifies the exact lags to include in the window.
        seasonal_order: Tuple[int | Sequence[int], int, int | Sequence[int], int]
            The (P,D,Q,s) order of the seasonal component for the AR parameters (P),
            differences (D), MA parameters (Q) and periodicity (s). D and s are always integers,
            while P and Q may either be integers or sequence of positive integers
            specifying exactly which lag orders are included.
        trend: Literal['n', 'c', 't', 'ct'] | list[int], optional
            Parameter controlling the deterministic trend. Either a string or list of integers.
            If a string, can be 'n' for no trend, 'c' for a constant term, 't' for a linear trend in time,
            and 'ct' for a constant term and linear trend.
            If a list of integers, defines a polynomial according to `numpy.poly1d` [1]_. E.g., `[1,1,0,1]` would
            translate to :math:`a + bt + ct^3`.
            Trend term of lower order than `d + D` cannot be as they would be eliminated due to the differencing
            operation.
            Default is 'c' for models without integration, and 'n' for models with integration.
        add_encoders
            A large number of future covariates can be automatically generated with `add_encoders`.
            This can be done by adding multiple pre-defined index encoders and/or custom user-made functions that
            will be used as index encoders. Additionally, a transformer such as Darts' :class:`Scaler` can be added to
            transform the generated covariates. This happens all under one hood and only needs to be specified at
            model creation.
            Read :meth:`SequentialEncoder <darts.dataprocessing.encoders.SequentialEncoder>` to find out more about
            ``add_encoders``. Default: ``None``. An example showing some of ``add_encoders`` features:

            .. highlight:: python
            .. code-block:: python

                def encode_year(idx):
                    return (idx.year - 1950) / 50

                add_encoders={
                    'cyclic': {'future': ['month']},
                    'datetime_attribute': {'future': ['hour', 'day_of_week']},
                    'position': {'future': ['relative']},
                    'custom': {'future': [encode_year]},
                    'transformer': Scaler(),
                    'tz': 'Europe/Berlin'
                }
            ..
        random_state: int or None
            Controls the randomness for reproducible forecasting.
        min_train_length
            Optionally, set a custom minimum required training series length for this model to allow training on
            shorter input series. By default, Darts sets a conservative minimum length to avoid downstream issues.
            Changing this value might lead to such downstream issues. Default: ``None`` (keeps the default requirement).
        **model_kwargs
            Additional keyword arguments passed to statsmodels' `ARIMA` (e.g. ``enforce_stationarity``,
            ``enforce_invertibility``, ``concentrate_scale``). Unknown names raise a ``ValueError``. The arguments
            ``endog``, ``exog``, ``order``, ``seasonal_order`` and ``trend`` are set by Darts and cannot be passed.

        Examples
        --------
        >>> from darts.datasets import AirPassengersDataset
        >>> from darts.models import ARIMA
        >>> from darts.utils.timeseries_generation import datetime_attribute_timeseries
        >>> series = AirPassengersDataset().load()
        >>> # optionally, use some future covariates; e.g. the value of the month encoded as a sine and cosine series
        >>> future_cov = datetime_attribute_timeseries(series, "month", cyclic=True, add_length=6)
        >>> # define ARIMA parameters
        >>> model = ARIMA(p=12, d=1, q=2)
        >>> model.fit(series, future_covariates=future_cov)
        >>> pred = model.predict(6, future_covariates=future_cov)
        >>> print(pred.values())
        [[451.36482652]
         [416.8895219 ]
         [443.10517554]
         [481.07884246]
         [502.11278494]
         [555.5014505 ]]

        References
        ----------
        .. [1] https://numpy.org/doc/stable/reference/generated/numpy.poly1d.html
        """
        super().__init__(add_encoders=add_encoders, min_train_length=min_train_length)
        self.order = p, d, q
        self.seasonal_order = seasonal_order
        self.trend = trend
        self.model_kwargs = _validate_model_kwargs(model_kwargs)
        self.model = None

    @property
    def supports_multivariate(self) -> bool:
        return False

    def _fit(
        self,
        series: TimeSeries,
        future_covariates: TimeSeries | None = None,
        verbose: bool | None = None,
    ):
        super()._fit(series, future_covariates, verbose=verbose)

        self._assert_univariate(series)

        # storing to restore the statsmodels model results object
        self.training_historic_future_covariates = future_covariates

        m = staARIMA(
            series.values(copy=False),
            exog=future_covariates.values(copy=False) if future_covariates else None,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self.trend,
            **self.model_kwargs,
        )
        self.model = m.fit()

        return self

    @random_method
    def _predict(
        self,
        n: int,
        series: TimeSeries | None = None,
        historic_future_covariates: TimeSeries | None = None,
        future_covariates: TimeSeries | None = None,
        num_samples: int = 1,
        predict_likelihood_parameters: bool = False,
        verbose: bool = False,
        random_state: int | None = None,
    ) -> TimeSeries:
        if num_samples > 1 and self.trend:
            logger.warning(
                "Trends are not well supported yet for getting probabilistic forecasts with ARIMA."
                "If you run into issues, try calling fit() with num_samples=1 or removing the trend from"
                "your model."
            )

        super()._predict(
            n=n,
            series=series,
            historic_future_covariates=historic_future_covariates,
            future_covariates=future_covariates,
            num_samples=num_samples,
            random_state=random_state,
            verbose=verbose,
        )

        # updating statsmodels results object state with the new ts and covariates
        if series is not None:
            self.model = self.model.apply(
                series.values(copy=False),
                exog=(
                    historic_future_covariates.values(copy=False)
                    if historic_future_covariates
                    else None
                ),
            )

        if num_samples == 1:
            forecast = self.model.forecast(
                steps=n,
                exog=(
                    future_covariates.values(copy=False) if future_covariates else None
                ),
            )
        else:
            rng = check_random_state(random_state)

            forecast = self.model.simulate(
                nsimulations=n,
                repetitions=num_samples,
                initial_state=self.model.states.predicted[-1, :],
                anchor="end",
                exog=(
                    future_covariates.values(copy=False) if future_covariates else None
                ),
                **{SM_RNG_KWARG: rng},
            )

        # restoring statsmodels results object state
        if series is not None:
            self.model = self.model.apply(
                self._orig_training_series.values(copy=False),
                exog=(
                    self.training_historic_future_covariates.values(copy=False)
                    if self.training_historic_future_covariates
                    else None
                ),
            )

        return self._build_forecast_series(forecast)

    @property
    def supports_probabilistic_prediction(self) -> bool:
        return True

    @property
    def _target_window_lengths(self) -> tuple[int, int]:
        return self._min_train_input_length(30), 0
