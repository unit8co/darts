"""
Likelihoods for TorchForecastingModel
-------------------------------------

The likelihood models contain all the logic needed to train and use Darts' neural network models in
a probabilistic way. This essentially means computing an appropriate training loss and sample from the
distribution, given the parameters of the distribution.

By default, all versions will be trained using their negative log likelihood as a loss function
(hence performing maximum likelihood estimation when training the model).
However, most likelihoods also optionally support specifying time-independent "prior"
beliefs about the distribution parameters.
In such cases, the KL-divergence term is added to the loss in order to regularise it in the
direction of the specified prior distribution. (Note that this is technically not purely
a Bayesian approach as the priors are actual parameters values, and not distributions).
The parameter `prior_strength` controls the strength of the "prior" regularisation on the loss.

Some distributions (such as ``GaussianLikelihood``, and ``PoissonLikelihood``) are univariate,
in which case they are applied to model each component of multivariate series independently.
Some other distributions (such as ``DirichletLikelihood``) are multivariate,
in which case they will model all components of multivariate time series jointly.

Univariate likelihoods can be wrapped with ``ZeroInflatedLikelihood`` to model targets with excess zeros
(e.g. intermittent demand), such as a zero-inflated Poisson or negative binomial distribution.

Univariate likelihoods accept either scalar or array-like values for the optional prior parameters.
If a scalar is provided, it is used as a prior for all components of the series. If an array-like is provided,
the i-th value will be used as a prior for the i-th component of the series. Multivariate likelihoods
require array-like objects when specifying priors.

The target series used for training must always lie within the distribution's support, otherwise
an informative error is raised during training. You can refer to the individual likelihoods' documentation
to see what is the support. Similarly, the prior parameters also have to lie in some pre-defined domains.

The likelihood computations (loss, sampling, and parameter prediction) are performed in at least 32-bit
precision. For models trained with 16-bit precision (e.g. ``"bf16-mixed"``), the model outputs are upcast
to ``float32`` before computing the likelihood, and the samples and parameters are cast back to the
model's output dtype.
"""

import collections.abc
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli as _Bernoulli
from torch.distributions import Beta as _Beta
from torch.distributions import Cauchy as _Cauchy
from torch.distributions import ContinuousBernoulli as _ContinuousBernoulli
from torch.distributions import Dirichlet as _Dirichlet
from torch.distributions import Exponential as _Exponential
from torch.distributions import Gamma as _Gamma
from torch.distributions import Geometric as _Geometric
from torch.distributions import Gumbel as _Gumbel
from torch.distributions import HalfNormal as _HalfNormal
from torch.distributions import Laplace as _Laplace
from torch.distributions import LogNormal as _LogNormal
from torch.distributions import NegativeBinomial as _NegativeBinomial
from torch.distributions import Normal as _Normal
from torch.distributions import Poisson as _Poisson
from torch.distributions import Weibull as _Weibull
from torch.distributions import constraints
from torch.distributions.kl import kl_divergence

from darts.logging import raise_log
from darts.utils.likelihood_models.base import (
    Likelihood,
    LikelihoodType,
    quantile_names,
)

# TODO: Table on README listing distribution, possible priors and wiki article
from darts.utils.utils import (
    _check_quantiles,
)


# Some utils for checking parameters' domains
def _check(param, predicate, param_name, condition_str):
    if param is None:
        return
    if isinstance(param, collections.abc.Sequence | np.ndarray):
        if not all(predicate(p) for p in param):
            raise_log(
                ValueError(
                    f"All provided parameters {param_name} must be {condition_str}."
                ),
            )
    else:
        if not predicate(param):
            raise_log(
                ValueError(f"The parameter {param_name} must be {condition_str}."),
            )


def _check_strict_positive(param, param_name=""):
    _check(param, lambda p: p > 0, param_name, "strictly positive")


def _check_in_open_0_1_intvl(param, param_name=""):
    _check(param, lambda p: 0 < p < 1, param_name, "in the open interval (0, 1)")


def _upcast(x: torch.Tensor | None) -> torch.Tensor | None:
    """Casts floating point tensors with less than 32-bit precision (e.g. float16, bfloat16) to float32.

    Likelihood computations (special functions, exponentials, and samplers) are not accurate, or not even
    implemented, in 16-bit precision. Tensors with 32-bit or 64-bit precision are returned as is (no copy).
    """
    if x is None or not x.is_floating_point():
        return x
    return x.to(torch.promote_types(x.dtype, torch.float32))


def _softplus_positive(x: torch.Tensor) -> torch.Tensor:
    """Maps raw model outputs to a strictly positive distribution parameter (scale, rate, concentration, ...).

    The softplus underflows to exactly 0 for very negative outputs (below ~-104 in float32), which is outside the
    domain of the parameter. The output is floored at the machine epsilon of the dtype. Above the floor, values
    are identical to the softplus. Below it, the softplus gradient is negligible (smaller than epsilon) anyway.
    """
    return F.softplus(x).clamp_min(torch.finfo(x.dtype).eps)


def _prior_logits(prior_p) -> np.ndarray | None:
    """Converts prior probabilities to logits, for likelihoods parameterized with logits."""
    if prior_p is None:
        return None
    prior_p = np.asarray(prior_p, dtype=float)
    return np.log(prior_p) - np.log1p(-prior_p)


class _OpenInterval(constraints.Constraint):
    """Constrains values to the open interval `(lower_bound, upper_bound)`."""

    def __init__(self, lower_bound: float, upper_bound: float):
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        super().__init__()

    def check(self, value: torch.Tensor) -> torch.Tensor:
        return (self.lower_bound < value) & (value < self.upper_bound)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__[1:]}(lower_bound={self.lower_bound}, upper_bound={self.upper_bound})"


class _OpenSimplex(constraints.Constraint):
    """Constrains vectors (along the last dimension) to the interior of the unit simplex: all values are strictly
    positive and sum to one.

    The tolerance on the sum accounts for the precision of the values (e.g. targets in 16-bit precision).
    """

    event_dim = 1

    def check(self, value: torch.Tensor) -> torch.Tensor:
        tol = max(1e-6, value.shape[-1] * torch.finfo(value.dtype).eps)
        return (value > 0).all(dim=-1) & ((value.sum(dim=-1) - 1).abs() <= tol)

    def __repr__(self) -> str:
        return self.__class__.__name__[1:] + "()"


class _ZeroOr(constraints.Constraint):
    """Constrains values to be either zero or within the `base` constraint."""

    def __init__(self, base: constraints.Constraint):
        self.base = base
        super().__init__()

    def check(self, value: torch.Tensor) -> torch.Tensor:
        return (value == 0) | self.base.check(value)

    def __repr__(self) -> str:
        return f"ZeroOr({self.base})"


class _StableWeibull(_Weibull):
    """Weibull distribution with a closed-form log-probability computed in log space.

    PyTorch implements the Weibull as a transformed exponential distribution. Its `log_prob()` computes
    `(x / scale) ** concentration`, which underflows or overflows for large concentrations, giving infinite or NaN
    log-probabilities although the density is well-defined.
    """

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        if self._validate_args:
            self._validate_sample(value)
        log_scale = torch.log(self.scale)
        log_ratio = torch.log(value) - log_scale  # log(x / scale)
        return (
            torch.log(self.concentration)
            - log_scale
            + (self.concentration - 1) * log_ratio
            - torch.exp(self.concentration * log_ratio)
        )


class _LogitGeometric(_Geometric):
    """Geometric distribution with a log-probability computed from the logits.

    PyTorch's `log_prob()` is computed from the probabilities, which round to 0 or 1 for large absolute logits
    (e.g. from ~17 in float32), giving infinite log-probabilities and NaN gradients.
    """

    def __init__(self, logits: torch.Tensor, validate_args: bool | None = None):
        super().__init__(logits=logits, validate_args=validate_args)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        if self._validate_args:
            self._validate_sample(value)
        # log(p) = logsigmoid(logits), log(1 - p) = logsigmoid(-logits)
        return value * F.logsigmoid(-self.logits) + F.logsigmoid(self.logits)


def _invalid_target_message(
    likelihood, target: torch.Tensor, invalid: torch.Tensor
) -> str:
    """Builds an error message naming the target values outside the support and their positions."""
    n_invalid, n_total = int(invalid.sum()), invalid.numel()
    # for multivariate distributions, the mask has no component dimension and the values are vectors
    position_names = ("sample", "time", "component")[: invalid.ndim]
    examples = ", ".join(
        f"{tuple(pos)} -> {value}"
        for pos, value in zip(
            torch.nonzero(invalid)[:5].tolist(), target[invalid][:5].tolist()
        )
    )
    return (
        f"`{type(likelihood).__name__}` requires target values within the support of the distribution "
        f"`{likelihood._target_support}`, but found {n_invalid} out of {n_total} invalid target values "
        f"({n_invalid / n_total:.2%}). Examples ({', '.join(position_names)}) -> value: {examples}. "
        f"Make sure that the target series values are within the support (see the documentation of the "
        f"likelihood), for example by transforming the series or by using another likelihood."
    )


class TorchLikelihood(Likelihood, ABC):
    # the support of the target values, or `None` to skip the target check; see `_check_target()`
    _target_support: constraints.Constraint | None = None

    def __init__(
        self,
        likelihood_type: LikelihoodType,
        parameter_names: list[str],
        prior_strength=1.0,
    ):
        """Abstract class for torch likelihood models.

        Parameters
        ----------
        likelihood_type
            A pre-defined `LikelihoodType`.
        parameter_names
            The likelihood (distribution) parameter names.
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_strength = prior_strength
        super().__init__(
            likelihood_type=likelihood_type,
            parameter_names=parameter_names,
        )

    def compute_loss(
        self,
        model_output: torch.Tensor,
        target: torch.Tensor,
        sample_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes a loss from a `model_output`, which represents the parameters of a given probability
        distribution for every ground truth value in `target`, and the `target` itself.

        Raises a ``ValueError`` if some `target` values lie outside the support of the distribution.
        """
        # check the targets in their original precision, before upcasting
        self._check_target(target)
        model_output, target, sample_weight = (
            _upcast(model_output),
            _upcast(target),
            _upcast(sample_weight),
        )
        params_out = self._params_from_output(model_output)
        loss = self._nllloss(params_out, target, sample_weight)

        prior_params = self._prior_params
        use_prior = prior_params is not None and any(
            p is not None for p in prior_params
        )
        if use_prior:
            out_distr = self._distr_from_params(params_out)
            dtype, device = params_out[0].dtype, params_out[0].device
            prior_params = tuple(
                # use model output as "prior" for parameters not specified as prior
                (
                    torch.as_tensor(prior_params[i], dtype=dtype, device=device)
                    if prior_params[i] is not None
                    else params_out[i]
                )
                for i in range(len(prior_params))
            )
            prior_distr = self._distr_from_params(prior_params)

            # Loss regularization using the prior distribution
            loss += self.prior_strength * torch.mean(
                kl_divergence(prior_distr, out_distr)
            )

        return loss

    def _nllloss(
        self,
        params_out: tuple[torch.Tensor, ...],
        target: torch.Tensor,
        sample_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        This is the basic way to compute the NLL loss. It can be overwritten by likelihoods for which
        PyTorch proposes a numerically better NLL loss.
        """
        out_distr = self._distr_from_params(params_out)
        return self._reduce(-out_distr.log_prob(target), sample_weight)

    @staticmethod
    def _reduce(loss: torch.Tensor, sample_weight: torch.Tensor | None) -> torch.Tensor:
        """Returns the (optionally weighted) mean of the element-wise losses.

        For multivariate distributions modeling all components jointly (e.g. Dirichlet), the loss has no
        component dimension. The weight of each joint observation is then the mean of its component weights.
        """
        if sample_weight is not None:
            if sample_weight.ndim > loss.ndim:
                sample_weight = sample_weight.mean(dim=-1)
            loss = loss * sample_weight
        return loss.mean()

    def _check_target(self, target: torch.Tensor) -> None:
        """Raises a ``ValueError`` if some `target` values lie outside the support of the distribution."""
        if self._target_support is None:
            return
        invalid = ~self._target_support.check(target)
        if bool(invalid.any()):
            raise_log(
                ValueError(_invalid_target_message(self, target, invalid)),
            )

    @property
    def _prior_params(self) -> tuple[torch.Tensor, ...] | None:
        """
        Has to be overwritten by the Likelihood objects supporting specifying a prior distribution on the
        outputs. If it returns None, no prior will be used and the model will be trained with plain maximum likelihood.
        """
        return None

    @abstractmethod
    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        """
        Returns a torch distribution built with the specified params
        """

    @abstractmethod
    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """
        Returns the distribution parameters, obtained from the raw model outputs
        (e.g. applies softplus or sigmoids to get parameters in the expected domains).
        """

    def _public_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        """
        Maps the distribution parameters from `_params_from_output()` to the parameters returned by
        `predict_likelihood_parameters()` (and named by `parameter_names`). Has to be overwritten by likelihoods
        that use a different parameterization internally (e.g. logits instead of probabilities).
        """
        return params

    def sample(self, model_output: torch.Tensor) -> torch.Tensor:
        """
        Samples a prediction from the likelihood distribution and the predicted parameters.
        """
        params = self._params_from_output(_upcast(model_output))
        return self._sample(params).to(model_output.dtype)

    def _sample(self, params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Samples from the distribution with parameters `params`."""
        return self._distr_from_params(params).sample()

    def predict_likelihood_parameters(self, model_output: torch.Tensor) -> torch.Tensor:
        """
        Returns the distribution parameters as a single Tensor, extracted from the raw model outputs.
        """
        params = self._public_params(self._params_from_output(_upcast(model_output)))
        if len(params) == 1:
            out = params[0].to(model_output.dtype)
        else:
            # interleave the predicted parameters to group them by input series component
            num_samples, n_times, n_components, n_params = model_output.shape
            out = torch.stack(params, dim=3).reshape((
                num_samples,
                n_times,
                n_components * n_params,
            ))
        return out.to(model_output.dtype)

    @staticmethod
    def _get_equality_attrs(likelihood, ignore_attrs):
        # ignore the attributes listed in `ignore_attrs_equality` or inheriting from torch.nn.Module
        return {
            k: v
            for k, v in likelihood.__dict__.items()
            if k not in ignore_attrs and not isinstance(v, nn.Module)
        }


class GaussianLikelihood(TorchLikelihood):
    _target_support = constraints.real

    def __init__(
        self, prior_mu=None, prior_sigma=None, prior_strength=1.0, beta_nll=0.0
    ):
        """
        Univariate Gaussian distribution.

        https://en.wikipedia.org/wiki/Normal_distribution

        Instead of the pure negative log likelihood (NLL) loss, the loss function used
        is the :math:`\\beta`-NLL loss [1]_, parameterized by ``beta_nll`` in (0, 1).
        For ``beta_nll=0`` it is equivalent to NLL, however larger values of ``beta_nll`` can
        mitigate issues with NLL causing effective under-sampling of poorly fit regions
        during training. ``beta_nll=1`` provides the same gradient for the mean as the MSE loss.

        - Univariate continuous distribution.
        - Support: :math:`\\mathbb{R}`.
        - Parameters: mean :math:`\\mu \\in \\mathbb{R}`, standard deviation :math:`\\sigma > 0`.

        Parameters
        ----------
        prior_mu
            mean of the prior Gaussian distribution (default: None).
        prior_sigma
            standard deviation (or scale) of the prior Gaussian distribution (default: None)
        prior_strength
            strength of the loss regularisation induced by the prior
        beta_nll
            The parameter :math:`0 \\leq \\beta \\leq 1` of the :math:`\\beta`-NLL loss [1]_.
            Default: 0. (equivalent to NLL)

        References
        ----------
        .. [1] Seitzer et al.,
               "On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks"
               https://arxiv.org/abs/2203.09168
        """
        self.prior_mu = prior_mu
        self.prior_sigma = prior_sigma
        self.beta_nll = beta_nll
        _check_strict_positive(self.prior_sigma, "sigma")

        self.nllloss = nn.GaussianNLLLoss(full=True, reduction="none")
        self.softplus = nn.Softplus()

        super().__init__(
            likelihood_type=LikelihoodType.Gaussian,
            parameter_names=["mu", "sigma"],
            prior_strength=prior_strength,
        )

    def _nllloss(
        self,
        params_out: tuple[torch.Tensor, ...],
        target: torch.Tensor,
        sample_weight: torch.Tensor,
    ) -> torch.Tensor:
        means_out, sigmas_out = params_out
        # Note: GaussianNLLLoss expects variance (and not stdev)
        cont_var = sigmas_out.contiguous() ** 2
        loss = self.nllloss(means_out.contiguous(), target.contiguous(), cont_var)
        # apply Beta-NLL
        if self.beta_nll > 0.0:
            # Note: there is no mean reduction if beta_nll > 0, so we compute it here
            loss = loss * (cont_var.detach() ** self.beta_nll)
        return self._reduce(loss, sample_weight)

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return self.prior_mu, self.prior_sigma

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        mu, sigma = params
        return _Normal(mu, sigma)

    def _sample(self, params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        # `torch.normal()` accepts a zero standard deviation (e.g. from a softplus underflow), `_Normal` does not
        mu, sigma = params
        return torch.normal(mu, sigma)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        mu = model_output[:, :, :, 0]
        sigma = self.softplus(model_output[:, :, :, 1])
        return mu, sigma


class PoissonLikelihood(TorchLikelihood):
    _target_support = constraints.nonnegative

    def __init__(self, prior_lambda=None, prior_strength=1.0):
        """
        Poisson distribution. Can typically be used to model event counts during time intervals, when the events
        happen independently of the time since the last event.

        https://en.wikipedia.org/wiki/Poisson_distribution

        - Univariate discrete distribution
        - Support: :math:`\\mathbb{N}_0` (natural numbers including 0).
        - Parameter: rate :math:`\\lambda > 0`.

        Parameters
        ----------
        prior_lambda
            rate :math:`\\lambda` of the prior Poisson distribution (default: None)
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_lambda = prior_lambda
        _check_strict_positive(self.prior_lambda, "lambda")

        self.nllloss = nn.PoissonNLLLoss(log_input=False, full=True, reduction="none")
        self.softplus = nn.Softplus()
        super().__init__(
            likelihood_type=LikelihoodType.Poisson,
            parameter_names=["lambda"],
            prior_strength=prior_strength,
        )

    def _nllloss(
        self,
        params_out: tuple[torch.Tensor, ...],
        target: torch.Tensor,
        sample_weight: torch.Tensor,
    ) -> torch.Tensor:
        (lambda_out,) = params_out
        return self._reduce(self.nllloss(lambda_out, target), sample_weight)

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return (self.prior_lambda,)

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        (lmbda,) = params
        return _Poisson(lmbda)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        lmbda = self.softplus(model_output.squeeze(dim=-1))
        return (lmbda,)


class NegativeBinomialLikelihood(TorchLikelihood):
    _target_support = constraints.nonnegative_integer

    def __init__(self):
        """
        Negative Binomial distribution.

        https://en.wikipedia.org/wiki/Negative_binomial_distribution

        It does not support priors.

        - Univariate discrete distribution.
        - Support: :math:`\\mathbb{N}_0` (natural numbers including 0).
        - Parameters: number of failures :math:`r > 0`, success probability :math:`p \\in (0, 1)`.

        Behind the scenes the network outputs the mean :math:`\\mu > 0` and the dispersion :math:`\\alpha > 0`
        (variance :math:`\\mu + \\alpha \\mu^2`), which are mapped to :math:`r = 1 / \\alpha` and
        :math:`p = \\mu / (\\mu + r)`. The returned :math:`p` follows PyTorch's convention (mean
        :math:`r p / (1 - p)`).
        """
        super().__init__(
            likelihood_type=LikelihoodType.NegativeBinomial,
            parameter_names=["r", "p"],
            prior_strength=1.0,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return None

    @staticmethod
    def _get_r_and_logits_from_mu_and_alpha(
        mu: torch.Tensor, alpha: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # See https://en.wikipedia.org/wiki/Negative_binomial_distribution for the different parametrizations.
        # With r = 1 / alpha, the mean r * p / (1 - p) equals mu for p = mu / (mu + r), i.e.
        # logits = log(p / (1 - p)) = log(mu * alpha). Using logits keeps the log-likelihood stable when p -> 1.
        r = 1.0 / alpha
        logits = torch.log(mu) + torch.log(alpha)
        return r, logits

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        mu, alpha = params
        r, logits = self._get_r_and_logits_from_mu_and_alpha(mu, alpha)
        return _NegativeBinomial(total_count=r, logits=logits)

    def _public_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        r, logits = self._get_r_and_logits_from_mu_and_alpha(*params)
        return r, torch.sigmoid(logits)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        mu = _softplus_positive(model_output[:, :, :, 0])
        alpha = _softplus_positive(model_output[:, :, :, 1])
        return mu, alpha


class BernoulliLikelihood(TorchLikelihood):
    _target_support = constraints.boolean

    def __init__(self, prior_p=None, prior_strength=1.0):
        """
        Bernoulli distribution.

        https://en.wikipedia.org/wiki/Bernoulli_distribution

        - Univariate discrete distribution.
        - Support: :math:`\\{0, 1\\}`.
        - Parameter: probability :math:`p \\in (0, 1)`.

        Parameters
        ----------
        prior_p
            probability :math:`p` of the prior Bernoulli distribution (default: None)
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_p = prior_p
        _check_in_open_0_1_intvl(self.prior_p, "p")

        super().__init__(
            likelihood_type=LikelihoodType.Bernoulli,
            parameter_names=["p"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return (_prior_logits(self.prior_p),)

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        (logits,) = params
        return _Bernoulli(logits=logits)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        # logits keep the NLL and its gradients accurate when the probability is close to 0 or 1
        logits = model_output.squeeze(dim=-1)
        return (logits,)

    def _public_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        (logits,) = params
        return (torch.sigmoid(logits),)


class BetaLikelihood(TorchLikelihood):
    _target_support = _OpenInterval(0.0, 1.0)

    def __init__(self, prior_alpha=None, prior_beta=None, prior_strength=1.0):
        """
        Beta distribution.

        https://en.wikipedia.org/wiki/Beta_distribution

        - Univariate continuous distribution.
        - Support: open interval :math:`(0,1)`
        - Parameters: shape parameters :math:`\\alpha > 0` and :math:`\\beta > 0`.

        Parameters
        ----------
        prior_alpha
            shape parameter :math:`\\alpha` of the Beta distribution, strictly positive (default: None)
        prior_beta
            shape parameter :math:`\\beta` distribution, strictly positive (default: None)
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        _check_strict_positive(self.prior_alpha, "alpha")
        _check_strict_positive(self.prior_beta, "beta")

        super().__init__(
            likelihood_type=LikelihoodType.Beta,
            parameter_names=["alpha", "beta"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return self.prior_alpha, self.prior_beta

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        alpha, beta = params
        return _Beta(alpha, beta)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        alpha = _softplus_positive(model_output[:, :, :, 0])
        beta = _softplus_positive(model_output[:, :, :, 1])
        return alpha, beta


class CauchyLikelihood(TorchLikelihood):
    _target_support = constraints.real

    def __init__(self, prior_xzero=None, prior_gamma=None, prior_strength=1.0):
        """
        Cauchy Distribution.

        https://en.wikipedia.org/wiki/Cauchy_distribution

        - Univariate continuous distribution.
        - Support: :math:`\\mathbb{R}`.
        - Parameters: location :math:`x_0 \\in \\mathbb{R}`, scale :math:`\\gamma > 0`.

        Due to its fat tails, this distribution is typically harder to estimate,
        and your mileage may vary. Also be aware that it typically
        requires a large value for `num_samples` for sampling predictions.

        Parameters
        ----------
        prior_xzero
            location parameter :math:`x_0` of the Cauchy distribution (default: None)
        prior_gamma
            scale parameter :math:`\\gamma` of the Cauchy distribution, strictly positive (default: None)
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_xzero = prior_xzero
        self.prior_gamma = prior_gamma
        _check_strict_positive(self.prior_gamma, "gamma")

        super().__init__(
            likelihood_type=LikelihoodType.Cauchy,
            parameter_names=["xzero", "gamma"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return self.prior_xzero, self.prior_gamma

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        xzero, gamma = params
        return _Cauchy(xzero, gamma)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        xzero = model_output[:, :, :, 0]
        gamma = _softplus_positive(model_output[:, :, :, 1])
        return xzero, gamma


class ContinuousBernoulliLikelihood(TorchLikelihood):
    _target_support = constraints.unit_interval

    def __init__(self, prior_lambda=None, prior_strength=1.0):
        """
        Continuous Bernoulli distribution.

        https://en.wikipedia.org/wiki/Continuous_Bernoulli_distribution

        - Univariate continuous distribution.
        - Support: closed interval :math:`[0, 1]`.
        - Parameter: shape :math:`\\lambda \\in (0,1)`

        Parameters
        ----------
        prior_lambda
            shape :math:`\\lambda` of the prior Continuous Bernoulli distribution (default: None)
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_lambda = prior_lambda
        _check_in_open_0_1_intvl(self.prior_lambda, "lambda")

        super().__init__(
            likelihood_type=LikelihoodType.ContinuousBernoulli,
            parameter_names=["lambda"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return (_prior_logits(self.prior_lambda),)

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        (logits,) = params
        return _ContinuousBernoulli(logits=logits)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        # logits keep the NLL and its gradients accurate when the shape is close to 0 or 1
        logits = model_output.squeeze(dim=-1)
        return (logits,)

    def _public_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        (logits,) = params
        return (torch.sigmoid(logits),)


class DirichletLikelihood(TorchLikelihood):
    _target_support = _OpenSimplex()

    def __init__(self, prior_alphas=None, prior_strength=1.0):
        """
        Dirichlet distribution.

        https://en.wikipedia.org/wiki/Dirichlet_distribution

        - Multivariate continuous distribution, modeling all components of a time series jointly.
        - Support: The :math:`K`-dimensional simplex for series of dimension :math:`K`, i.e.,
          :math:`x_1, ..., x_K \\text{ with } x_i \\in (0,1),\\; \\sum_i^K{x_i}=1`.
        - Parameter: concentrations :math:`\\alpha_1, ..., \\alpha_K` with :math:`\\alpha_i > 0`.

        Since the components are modeled jointly, the loss has one term per time step. When training with
        component-specific sample weights, the weight of a time step is the mean of its component weights.

        Parameters
        ----------
        prior_alphas
            concentrations parameters :math:`\\alpha` of the prior Dirichlet distribution.
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_alphas = prior_alphas
        _check_strict_positive(self.prior_alphas)
        super().__init__(
            likelihood_type=LikelihoodType.Dirichlet,
            parameter_names=["alpha"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return (self.prior_alphas,)

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        (alphas,) = params
        return _Dirichlet(alphas)

    def _nllloss(
        self,
        params_out: tuple[torch.Tensor, ...],
        target: torch.Tensor,
        sample_weight: torch.Tensor,
    ) -> torch.Tensor:
        # project the targets onto the simplex: targets from 16-bit precision (upcast for the computation) only
        # sum to one within their precision
        target = target / target.sum(dim=-1, keepdim=True)
        return super()._nllloss(params_out, target, sample_weight)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        alphas = _softplus_positive(model_output.squeeze(dim=-1))
        return (alphas,)


class ExponentialLikelihood(TorchLikelihood):
    _target_support = constraints.nonnegative

    def __init__(self, prior_lambda=None, prior_strength=1.0):
        """
        Exponential distribution.

        https://en.wikipedia.org/wiki/Exponential_distribution

        - Univariate continuous distribution.
        - Support: :math:`\\mathbb{R}_{\\geq 0}`.
        - Parameter: rate :math:`\\lambda > 0`.

        Parameters
        ----------
        prior_lambda
            rate :math:`\\lambda` of the prior exponential distribution (default: None).
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_lambda = prior_lambda
        _check_strict_positive(self.prior_lambda, "lambda")
        super().__init__(
            likelihood_type=LikelihoodType.Exponential,
            parameter_names=["lambda"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return (self.prior_lambda,)

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        (lmbda,) = params
        return _Exponential(lmbda)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        lmbda = _softplus_positive(model_output.squeeze(dim=-1))
        return (lmbda,)


class GammaLikelihood(TorchLikelihood):
    _target_support = constraints.positive

    def __init__(self, prior_alpha=None, prior_beta=None, prior_strength=1.0):
        """
        Gamma distribution.

        https://en.wikipedia.org/wiki/Gamma_distribution

        - Univariate continuous distribution
        - Support: :math:`\\mathbb{R}_{>0}`.
        - Parameters: shape :math:`\\alpha > 0` and rate :math:`\\beta > 0`.

        Parameters
        ----------
        prior_alpha
            shape :math:`\\alpha` of the prior gamma distribution (default: None).
        prior_beta
            rate :math:`\\beta` of the prior gamma distribution (default: None).
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        _check_strict_positive(self.prior_alpha, "alpha")
        _check_strict_positive(self.prior_beta, "beta")
        super().__init__(
            likelihood_type=LikelihoodType.Gamma,
            parameter_names=["alpha", "beta"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return self.prior_alpha, self.prior_beta

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        alpha, beta = params
        return _Gamma(alpha, beta)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        alpha = _softplus_positive(model_output[:, :, :, 0])
        beta = _softplus_positive(model_output[:, :, :, 1])
        return alpha, beta


class GeometricLikelihood(TorchLikelihood):
    _target_support = constraints.nonnegative_integer

    def __init__(self, prior_p=None, prior_strength=1.0):
        """
        Geometric distribution.

        https://en.wikipedia.org/wiki/Geometric_distribution

        - Univariate discrete distribution
        - Support: :math:`\\mathbb{N}_0` (natural numbers including 0).
        - Parameter: success probability :math:`p \\in (0, 1)`.

        Parameters
        ----------
        prior_p
            success probability :math:`p` of the prior geometric distribution (default: None)
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_p = prior_p
        _check_in_open_0_1_intvl(self.prior_p, "p")
        super().__init__(
            likelihood_type=LikelihoodType.Geometric,
            parameter_names=["p"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return (_prior_logits(self.prior_p),)

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        (logits,) = params
        return _LogitGeometric(logits)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        # logits keep the NLL and its gradients accurate when the probability is close to 0 or 1
        logits = model_output.squeeze(dim=-1)
        return (logits,)

    def _public_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        (logits,) = params
        return (torch.sigmoid(logits),)


class GumbelLikelihood(TorchLikelihood):
    _target_support = constraints.real

    def __init__(self, prior_mu=None, prior_beta=None, prior_strength=1.0):
        """
        Gumbel distribution.

        https://en.wikipedia.org/wiki/Gumbel_distribution

        - Univariate continuous distribution
        - Support: :math:`\\mathbb{R}`.
        - Parameters: location :math:`\\mu \\in \\mathbb{R}` and scale :math:`\\beta > 0`.

        Parameters
        ----------
        prior_mu
            location :math:`\\mu` of the prior Gumbel distribution (default: None).
        prior_beta
            scale :math:`\\beta` of the prior Gumbel distribution (default: None).
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_mu = prior_mu
        self.prior_beta = prior_beta
        _check_strict_positive(self.prior_beta)
        super().__init__(
            likelihood_type=LikelihoodType.Gumbel,
            parameter_names=["mu", "beta"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return self.prior_mu, self.prior_beta

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        mu, beta = params
        return _Gumbel(mu, beta)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        mu = model_output[:, :, :, 0]
        beta = _softplus_positive(model_output[:, :, :, 1])
        return mu, beta


class HalfNormalLikelihood(TorchLikelihood):
    _target_support = constraints.nonnegative

    def __init__(self, prior_sigma=None, prior_strength=1.0):
        """
        Half-normal distribution.

        https://en.wikipedia.org/wiki/Half-normal_distribution

        - Univariate continuous distribution.
        - Support: :math:`\\mathbb{R}_{\\geq 0}`.
        - Parameter: rate :math:`\\sigma > 0`.

        Parameters
        ----------
        prior_sigma
            standard deviation :math:`\\sigma` of the prior half-normal distribution (default: None).
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_sigma = prior_sigma
        _check_strict_positive(self.prior_sigma, "sigma")
        super().__init__(
            likelihood_type=LikelihoodType.HalfNormal,
            parameter_names=["sigma"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return (self.prior_sigma,)

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        (sigma,) = params
        return _HalfNormal(sigma)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        sigma = _softplus_positive(model_output.squeeze(dim=-1))
        return (sigma,)


class LaplaceLikelihood(TorchLikelihood):
    _target_support = constraints.real

    def __init__(self, prior_mu=None, prior_b=None, prior_strength=1.0):
        """
        Laplace distribution.

        https://en.wikipedia.org/wiki/Laplace_distribution

        - Univariate continuous distribution
        - Support: :math:`\\mathbb{R}`.
        - Parameters: location :math:`\\mu \\in \\mathbb{R}` and scale :math:`b > 0`.

        Parameters
        ----------
        prior_mu
            location :math:`\\mu` of the prior Laplace distribution (default: None).
        prior_b
            scale :math:`b` of the prior Laplace distribution (default: None).
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_mu = prior_mu
        self.prior_b = prior_b
        _check_strict_positive(self.prior_b)
        super().__init__(
            likelihood_type=LikelihoodType.Laplace,
            parameter_names=["mu", "b"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return self.prior_mu, self.prior_b

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        mu, b = params
        return _Laplace(mu, b)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        mu = model_output[:, :, :, 0]
        b = _softplus_positive(model_output[:, :, :, 1])
        return mu, b


class LogNormalLikelihood(TorchLikelihood):
    _target_support = constraints.positive

    def __init__(self, prior_mu=None, prior_sigma=None, prior_strength=1.0):
        """
        Log-normal distribution.

        https://en.wikipedia.org/wiki/Log-normal_distribution

        - Univariate continuous distribution.
        - Support: :math:`\\mathbb{R}_{>0}`.
        - Parameters: :math:`\\mu \\in \\mathbb{R}` and :math:`\\sigma > 0`.

        Parameters
        ----------
        prior_mu
            parameter :math:`\\mu` of the prior log-normal distribution (default: None).
        prior_sigma
            parameter :math:`\\sigma` of the prior log-normal distribution (default: None)
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        self.prior_mu = prior_mu
        self.prior_sigma = prior_sigma
        _check_strict_positive(self.prior_sigma, "sigma")
        super().__init__(
            likelihood_type=LikelihoodType.LogNormal,
            parameter_names=["mu", "sigma"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return self.prior_mu, self.prior_sigma

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        mu, sigma = params
        return _LogNormal(mu, sigma)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        mu = model_output[:, :, :, 0]
        sigma = _softplus_positive(model_output[:, :, :, 1])
        return mu, sigma


class WeibullLikelihood(TorchLikelihood):
    _target_support = constraints.positive

    def __init__(self, prior_strength=1.0):
        """
        Weibull distribution.

        https://en.wikipedia.org/wiki/Weibull_distribution

        - Univariate continuous distribution
        - Support: :math:`\\mathbb{R}_{>0}`.
        - Parameters: scale :math:`\\lambda > 0` and concentration :math:`k > 0`.

        It does not support priors.

        Parameters
        ----------
        prior_strength
            strength of the loss regularisation induced by the prior
        """
        super().__init__(
            likelihood_type=LikelihoodType.Weibull,
            parameter_names=["lambda", "k"],
            prior_strength=prior_strength,
        )

    @property
    def _prior_params(self) -> tuple[Any, ...] | None:
        return None

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        lmba, k = params
        return _StableWeibull(lmba, k)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        lmbda = _softplus_positive(model_output[:, :, :, 0])
        k = _softplus_positive(model_output[:, :, :, 1])
        return lmbda, k


class QuantileRegression(TorchLikelihood):
    def __init__(self, quantiles: list[float] | None = None):
        """
        The "likelihood" corresponding to quantile regression.
        It uses the Quantile Loss Metric for custom quantiles centered around q=0.5.

        This class can be used as any other Likelihood objects even though it is not
        representing the likelihood of a well defined distribution.

        Parameters
        ----------
        quantiles
            list of quantiles
        """
        if quantiles is None:
            self.quantiles = [
                0.01,
                0.05,
                0.1,
                0.15,
                0.2,
                0.25,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.75,
                0.8,
                0.85,
                0.9,
                0.95,
                0.99,
            ]
        else:
            self.quantiles = sorted(quantiles)
        _check_quantiles(self.quantiles)
        self._median_idx = self.quantiles.index(0.5)
        self.first = True
        self.quantiles_tensor = None

        super().__init__(
            likelihood_type=LikelihoodType.Quantile,
            parameter_names=quantile_names(self.quantiles),
            prior_strength=1.0,
        )
        # ignore additional attributes
        self.ignore_attrs_equality += ["_median_idx", "first", "quantiles_tensor"]

    def sample(self, model_output: torch.Tensor) -> torch.Tensor:
        """
        Sample uniformly between [0, 1] (for each batch example) and return the linear interpolation between the fitted
        quantiles closest to the sampled value.

        model_output is of shape (batch_size, n_timesteps, n_components, n_quantiles)
        """
        device = model_output.device
        num_samples, n_timesteps, n_components, n_quantiles = model_output.shape

        # obtain samples
        probs = torch.rand(
            size=(
                num_samples,
                n_timesteps,
                n_components,
                1,
            )
        ).to(device)
        # add dummy dim
        probas = probs.unsqueeze(-2)

        # tile and transpose
        p = torch.tile(probas, (1, 1, 1, n_quantiles, 1)).transpose(4, 3)

        # prepare quantiles
        tquantiles = torch.tensor(self.quantiles).reshape((1, 1, 1, -1)).to(device)

        # calculate index of biggest quantile smaller than the sampled value
        left_idx = torch.sum(p > tquantiles, dim=-1)

        # obtain index of smallest quantile bigger than sampled value
        right_idx = left_idx + 1

        # repeat the model output on the edges
        repeat_count = [1] * n_quantiles
        repeat_count[0] += 1
        repeat_count[-1] += 1
        repeat_count = torch.tensor(repeat_count).to(device)
        shifted_output = torch.repeat_interleave(model_output, repeat_count, dim=-1)

        # obtain model output values corresponding to the quantiles left and right of the sampled value
        left_value = torch.gather(shifted_output, index=left_idx, dim=-1)
        right_value = torch.gather(shifted_output, index=right_idx, dim=-1)

        # add 0 and 1 to quantiles
        ext_quantiles = [0.0] + self.quantiles + [1.0]
        expanded_q = torch.tile(torch.tensor(ext_quantiles), left_idx.shape).to(device)

        # calculate closest quantiles to the sampled value
        left_q = torch.gather(expanded_q, index=left_idx, dim=-1)
        right_q = torch.gather(expanded_q, index=right_idx, dim=-1)

        # linear interpolation
        weights = (probs - left_q) / (right_q - left_q)
        inter = left_value + weights * (right_value - left_value)

        return inter.squeeze(-1)

    def predict_likelihood_parameters(self, model_output: torch.Tensor) -> torch.Tensor:
        """Overwrite parent method since QuantileRegression is not a Likelihood per-se and
        parameters must be extracted differently."""
        num_samples, n_timesteps, n_components, n_quantiles = model_output.shape
        params = model_output.reshape(
            num_samples, n_timesteps, n_components * n_quantiles
        )
        return params

    def compute_loss(
        self,
        model_output: torch.Tensor,
        target: torch.Tensor,
        sample_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        We are re-defining a custom loss (which is not a likelihood loss) compared to Likelihood

        Parameters
        ----------
        model_output
            must be of shape (batch_size, n_timesteps, n_target_variables, n_quantiles)
        target
            must be of shape (n_samples, n_timesteps, n_target_variables)
        sample_weight
            must be of shape (n_samples, n_timesteps, n_target_variables)
        """
        dim_q = 3
        device = model_output.device

        # test if torch model forward produces correct output and store quantiles tensor
        if self.first:
            if not (
                len(model_output.shape) == 4
                and len(target.shape) == 3
                and model_output.shape[:2] == target.shape[:2]
            ):
                raise_log(
                    ValueError("mismatch between predicted and target shape."),
                )
            if model_output.shape[dim_q] != len(self.quantiles):
                raise_log(
                    ValueError(
                        "mismatch between number of predicted quantiles and target quantiles."
                    ),
                )
            self.quantiles_tensor = torch.tensor(self.quantiles).to(device)
            self.first = False

        errors = target.unsqueeze(-1) - model_output
        losses = torch.max(
            (self.quantiles_tensor - 1) * errors, self.quantiles_tensor * errors
        ).sum(dim=dim_q)

        if sample_weight is not None:
            losses = losses * sample_weight
        return losses.mean()

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> torch.distributions.Distribution:
        raise NotImplementedError(
            "`_distr_from_params` is not implemented for `QuantileRegression`."
        )

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        raise NotImplementedError(
            "`_params_from_output` is not implemented for `QuantileRegression`."
        )


class _ZeroInflatedDistribution(torch.distributions.Distribution):
    arg_constraints = {}
    has_rsample = False

    def __init__(
        self,
        base_distr: torch.distributions.Distribution,
        gate_logits: torch.Tensor,
    ):
        """Zero-inflated version of a univariate distribution `base_distr`.

        With probability `gate = sigmoid(gate_logits)`, the value is zero, otherwise it is drawn from `base_distr`.
        For discrete distributions, zeros can come from both components. For continuous distributions, zeros only
        come from the gate (hurdle model), and `log_prob()` combines the probability mass at zero with the density
        elsewhere. The log-probabilities of the gate are computed from the logits, which keeps them and their
        gradients accurate when the gate probability is close to 0 or 1.
        """
        self.base_distr = base_distr
        self.gate_logits = gate_logits
        super().__init__(batch_shape=base_distr.batch_shape, validate_args=False)

    @property
    def gate(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_logits)

    @property
    def mean(self) -> torch.Tensor:
        return (1.0 - self.gate) * self.base_distr.mean

    def sample(self, sample_shape=torch.Size()) -> torch.Tensor:
        with torch.no_grad():
            base_sample = self.base_distr.sample(sample_shape)
            is_zero = torch.bernoulli(self.gate.expand(base_sample.shape)).bool()
            return torch.where(is_zero, torch.zeros_like(base_sample), base_sample)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        # log(gate) and log(1 - gate)
        log_gate = F.logsigmoid(self.gate_logits)
        log_not_gate = F.logsigmoid(-self.gate_logits)
        is_zero = value == 0
        if self.base_distr.support.is_discrete:
            log_prob_base = self.base_distr.log_prob(value)
            log_prob_zero = torch.logaddexp(log_gate, log_not_gate + log_prob_base)
        else:
            # keep the unused branch finite when zero is outside the base support (e.g. Gamma or LogNormal)
            fill = torch.nan_to_num(
                self.base_distr.mean.detach(), nan=1.0, posinf=1.0, neginf=1.0
            )
            log_prob_base = self.base_distr.log_prob(torch.where(is_zero, fill, value))
            log_prob_zero = log_gate
        return torch.where(is_zero, log_prob_zero, log_not_gate + log_prob_base)


class ZeroInflatedLikelihood(TorchLikelihood):
    def __init__(self, likelihood: TorchLikelihood):
        """
        Zero-inflated version of a univariate likelihood.

        https://en.wikipedia.org/wiki/Zero-inflated_model

        Adds a zero-inflation probability :math:`\\pi` per target component to the wrapped `likelihood`.
        With probability :math:`\\pi` the target is zero, otherwise it follows the wrapped distribution.

        - For discrete distributions (e.g. ``PoissonLikelihood``, ``NegativeBinomialLikelihood``), zeros can come
          from both components: :math:`P(y = 0) = \\pi + (1 - \\pi) P_{base}(0)` and
          :math:`P(y) = (1 - \\pi) P_{base}(y)` for :math:`y > 0`. The target must contain integer values only.
        - For continuous distributions (e.g. ``GammaLikelihood``, ``LogNormalLikelihood``), zeros only come from the
          zero-inflation component (hurdle model): :math:`P(y = 0) = \\pi` and the density is
          :math:`(1 - \\pi) f_{base}(y)` for :math:`y \\neq 0`, so strictly positive distributions can be
          used for targets that contain zeros.
        - Parameters: the parameters of the wrapped likelihood, and the zero-inflation probability
          :math:`\\pi \\in (0, 1)` (named ``zi_p``).

        Priors are not supported (the KL divergence between zero-inflated distributions has no closed form), so the
        wrapped likelihood must be created without priors.

        Parameters
        ----------
        likelihood
            The univariate torch likelihood to zero-inflate. ``QuantileRegression``, ``DirichletLikelihood`` and
            ``BernoulliLikelihood`` (already a distribution over zeros and ones) are not supported.

        Examples
        --------
        >>> from darts.models import TiDEModel
        >>> from darts.utils.likelihood_models import (
        ...     NegativeBinomialLikelihood,
        ...     ZeroInflatedLikelihood,
        ... )
        >>> model = TiDEModel(
        ...     input_chunk_length=12,
        ...     output_chunk_length=6,
        ...     likelihood=ZeroInflatedLikelihood(NegativeBinomialLikelihood()),
        ... )
        """
        unsupported = (
            QuantileRegression,
            DirichletLikelihood,
            BernoulliLikelihood,
            ZeroInflatedLikelihood,
        )
        if not isinstance(likelihood, TorchLikelihood) or isinstance(
            likelihood, unsupported
        ):
            raise_log(
                ValueError(
                    f"`ZeroInflatedLikelihood` does not support "
                    f"`{getattr(likelihood, '__name__', type(likelihood).__name__)}`. "
                    f"It requires a univariate torch likelihood instance other than `QuantileRegression`, "
                    f"`DirichletLikelihood`, `BernoulliLikelihood` or `ZeroInflatedLikelihood`."
                )
            )
        prior_params = likelihood._prior_params
        if prior_params is not None and any(p is not None for p in prior_params):
            raise_log(
                ValueError(
                    "`ZeroInflatedLikelihood` does not support likelihoods with priors."
                )
            )
        if isinstance(likelihood, GaussianLikelihood) and likelihood.beta_nll > 0.0:
            raise_log(
                ValueError(
                    "`ZeroInflatedLikelihood` does not support `GaussianLikelihood` with `beta_nll > 0`."
                )
            )

        self.likelihood = likelihood
        super().__init__(
            likelihood_type=LikelihoodType.ZeroInflated,
            parameter_names=likelihood.parameter_names + ["zi_p"],
        )

    @property
    def _target_support(self) -> constraints.Constraint | None:
        base_support = self.likelihood._target_support
        return None if base_support is None else _ZeroOr(base_support)

    def _params_from_output(
        self, model_output: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        params = self.likelihood._params_from_output(model_output[:, :, :, :-1])
        gate_logits = model_output[:, :, :, -1]
        return *params, gate_logits

    def _public_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        *base_params, gate_logits = params
        base_params = self.likelihood._public_params(tuple(base_params))
        return *base_params, torch.sigmoid(gate_logits)

    def _distr_from_params(
        self, params: tuple[torch.Tensor, ...]
    ) -> _ZeroInflatedDistribution:
        *base_params, gate_logits = params
        base_distr = self.likelihood._distr_from_params(tuple(base_params))
        return _ZeroInflatedDistribution(base_distr, gate_logits)

    def _sample(self, params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        *base_params, gate_logits = params
        base_sample = self.likelihood._sample(tuple(base_params))
        is_zero = torch.bernoulli(torch.sigmoid(gate_logits)).bool()
        return torch.where(is_zero, torch.zeros_like(base_sample), base_sample)


""" TODO
To make it work, we'll have to change our models so they optionally accept an absolute
number of parameters, instead of num_parameters per component.

from torch.distributions import MultivariateNormal as _MultivariateNormal
    class MultivariateNormal(Likelihood):
        def __init__(
            self, dim: int, prior_mu=None, prior_covmat=None, prior_strength=1.0
        ):
            self.dim = dim
            self.prior_mu = prior_mu
            self.prior_covmat = prior_covmat
            if self.prior_mu is not None:
                if len(self.prior_mu) != self.dim:
                    raise_log(
                        ValueError(
                            "The provided prior_mu must have a size matching the "
                            "provided dimension."
                        ),
                    )
            if self.prior_covmat is not None:
                if self.prior_covmat.shape != (self.dim, self.dim):
                    raise_log(
                        ValueError(
                            "The provided prior on the covariaance "
                            "matrix must have size (dim, dim)."
                        ),
                    )
                _check_strict_positive(self.prior_covmat.flatten(), "covariance matrix")

            self.softplus = nn.Softplus()
            super().__init__(prior_strength)

        @property
        def _prior_params(self) -> tuple[Any, ...] | None:
            return self.prior_mu, self.prior_covmat

        def _distr_from_params(self, params: tuple[torch.Tensor, ...]) -> torch.distributions.Distribution:
            mu, covmat = params
            return _MultivariateNormal(mu, covmat)

        def sample(self, model_output: torch.Tensor) -> torch.Tensor:
            mu, covmat = self._params_from_output(model_output)
            distr = _MultivariateNormal(mu, covmat)
            return distr.sample()

        @property
        def num_parameters(self) -> int:
            return int(self.dim + (self.dim ** 2 - self.dim) / 2)

        def _params_from_output(self, model_output: torch.Tensor) -> tuple[torch.Tensor, ...]:
            device = model_output.device
            mu = model_output[:, :, : self.dim]
            covmat_coefs = self.softplus(model_output[:, :, self.dim :])

            print("model output: {}".format(model_output.shape))

            # build covariance matrix
            covmat = torch.zeros(
                (model_output.shape[0], model_output.shape[1], self.dim, self.dim)
            ).to(device)
            tril_indices = torch.tril_indices(
                row=self.dim, col=self.dim, offset=1, device=device
            )
            covmat[tril_indices[0], tril_indices[1]] = covmat_coefs
            covmat[tril_indices[1], tril_indices[0]] = covmat_coefs
            covmat[range(self.dim), range(self.dim)] = 1.0
"""
