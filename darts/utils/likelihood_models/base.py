"""
Base Likelihood Model
---------------------
"""

from collections.abc import Sequence
from enum import Enum

import pandas as pd

from darts import TimeSeries
from darts.logging import raise_log


class LikelihoodType(Enum):
    Gaussian = "gaussian"
    Poisson = "poisson"
    NegativeBinomial = "negativebinomial"
    Bernoulli = "bernoulli"
    Beta = "beta"
    Cauchy = "cauchy"
    ContinuousBernoulli = "continuousbernoulli"
    Dirichlet = "dirichlet"
    Exponential = "exponential"
    Gamma = "gamma"
    Geometric = "geometric"
    Gumbel = "gumbel"
    HalfNormal = "halfnormal"
    Laplace = "laplace"
    LogNormal = "lognormal"
    Weibull = "weibull"
    ZeroInflated = "zeroinflated"
    Quantile = "quantile"
    MultiQuantile = "multiquantile"
    ClassProbability = "classprobability"


class Likelihood:
    def __init__(
        self,
        likelihood_type: LikelihoodType,
        parameter_names: list[str],
    ):
        """
        Base class for all likelihoods.

        * likelihoods for torch models
        * likelihoods for sklearn-like models (e.g. SKLearnModel subclasses)

        Parameters
        ----------
        likelihood_type
            A pre-defined `LikelihoodType`.
        parameter_names
            The likelihood (distribution) parameter names.
        """
        self._likelihood_type = likelihood_type
        self._parameter_names = parameter_names

        # used for equality operator between likelihood objects
        self.ignore_attrs_equality = [
            "_likelihood_type",
            "_parameter_names",
            "ignore_attrs_equality",
        ]

    def fit(self, model):
        """Fits the likelihood to the model."""
        return self

    def component_names(
        self,
        series: TimeSeries | None = None,
        components: Sequence | None = None,
    ) -> list[str]:
        """Generates names for the parameters of the Likelihood."""
        if (series is not None) == (components is not None):
            raise_log(
                ValueError("Only one of `series` or `components` must be specified."),
            )
        if series is not None:
            components = series.components

        # format: <component_name>_<parameter_name>
        return likelihood_component_names(
            components=components, parameter_names=self.parameter_names
        )

    @property
    def type(self) -> LikelihoodType:
        """Returns the likelihood type."""
        return self._likelihood_type

    @property
    def parameter_names(self) -> list[str]:
        """Returns the likelihood parameter names."""
        return self._parameter_names

    @property
    def num_parameters(self) -> int:
        """Returns the number of distribution parameters for a single target value."""
        return len(self.parameter_names)

    @property
    def num_parameters_per_component(self) -> int | list[int]:
        """Returns the number of parameters per target component.

        An integer if it is the same for all components, otherwise a list with one value per component.
        """
        return self.num_parameters

    @staticmethod
    def _get_equality_attrs(likelihood, ignore_attrs):
        # ignore the attributes listed in `ignore_attrs_equality`
        return {k: v for k, v in likelihood.__dict__.items() if k not in ignore_attrs}

    def __eq__(self, other: "Likelihood") -> bool:
        """Defines (in)equality between two likelihood objects."""
        # ignore the attributes listed in `ignore_attrs_equality`
        if type(other) is type(self):
            other_state = self._get_equality_attrs(other, self.ignore_attrs_equality)
            self_state = self._get_equality_attrs(self, self.ignore_attrs_equality)
            return other_state == self_state
        else:
            return False

    def __repr__(self):
        attrs = ", ".join(
            f"{k}={v}"
            for k, v in self._get_equality_attrs(
                self, self.ignore_attrs_equality
            ).items()
        )
        return f"{self.__class__.__name__}({attrs})"


def likelihood_component_names(
    components: pd.Index | list[str], parameter_names: list[str]
):
    """Generates formatted likelihood parameter names for components and parameter names.

    The order of the returned names is: `[comp1_param_1, ... comp1_param_n, ..., comp_n_param_n]`.

    Parameters
    ----------
    components
        A sequence of component names to add to the beginning of the returned names.
    parameter_names
        A sequence of likelihood parameter names to add to the end of the returned names.
    """
    return [
        f"{tgt_name}_{param_n}"
        for tgt_name in components
        for param_n in parameter_names
    ]


def quantile_names(q: float | list[float], component: str | None = None):
    """Generates formatted quantile names, optionally added to a component name.

    Parameters
    ----------
    q
        A float or list of floats with the quantiles to generate the names for.
    component
        Optionally, a component name to add to the beginning of the quantile names.
    """
    # predicted quantile text format
    comp = f"{component}_" if component is not None else ""
    if isinstance(q, float):
        return f"{comp}q{q:.3f}"
    else:
        return [f"{comp}q{q_i:.3f}" for q_i in q]


def quantile_interval_names(
    q_interval: tuple[float, float] | Sequence[tuple[float, float]],
    component: str | None = None,
):
    """Generates formatted quantile interval names, optionally added to a component name.

    Parameters
    ----------
    q_interval
        A tuple or multiple tuples with the (lower bound, upper bound) of the quantile intervals.
    component
        Optionally, a component name to add to the beginning of the quantile names.
    """
    # predicted quantile text format
    comp = f"{component}_" if component is not None else ""
    if isinstance(q_interval, tuple):
        return f"{comp}q{q_interval[0]:.3f}_q{q_interval[1]:.3f}"
    else:
        return [f"{comp}q{q_lo:.3f}_q{q_hi:.3f}" for q_lo, q_hi in q_interval]
