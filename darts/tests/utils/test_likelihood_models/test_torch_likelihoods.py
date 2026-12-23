from itertools import combinations

import pytest

from darts.tests.conftest import TORCH_AVAILABLE

if not TORCH_AVAILABLE:
    pytest.skip(
        f"Torch not available. {__name__} tests will be skipped.",
        allow_module_level=True,
    )
import numpy as np
import torch
from scipy import stats

from darts.utils.likelihood_models.torch import (
    BernoulliLikelihood,
    BetaLikelihood,
    CauchyLikelihood,
    ContinuousBernoulliLikelihood,
    DirichletLikelihood,
    ExponentialLikelihood,
    GammaLikelihood,
    GaussianLikelihood,
    GeometricLikelihood,
    GumbelLikelihood,
    HalfNormalLikelihood,
    LaplaceLikelihood,
    LogNormalLikelihood,
    NegativeBinomialLikelihood,
    PoissonLikelihood,
    QuantileRegression,
    WeibullLikelihood,
    ZeroInflatedLikelihood,
    _LogitGeometric,
    _StableWeibull,
    _ZeroInflatedDistribution,
)

# equality between likelihoods is only dependent on the main distribution parameters
likelihood_models = {
    "quantile": [QuantileRegression(), QuantileRegression([0.25, 0.5, 0.75])],
    "gaussian": [
        GaussianLikelihood(prior_mu=0, prior_sigma=1),
        GaussianLikelihood(prior_mu=10, prior_sigma=1),
    ],
    "exponential": [
        ExponentialLikelihood(prior_lambda=0.1),
        ExponentialLikelihood(prior_lambda=0.5),
    ],
    "poisson": [
        PoissonLikelihood(prior_lambda=2),
        PoissonLikelihood(prior_lambda=5),
    ],
    "cauchy": [
        CauchyLikelihood(prior_xzero=-0.4, prior_gamma=2),
        CauchyLikelihood(prior_xzero=3, prior_gamma=2),
    ],
    "weibull": [
        WeibullLikelihood(prior_strength=1.0),
        WeibullLikelihood(prior_strength=0.8),
    ],
    "beta": [
        BetaLikelihood(prior_alpha=0.2, prior_beta=0.4, prior_strength=0.3),
        BetaLikelihood(prior_alpha=0.2, prior_beta=0.4, prior_strength=0.6),
    ],
}


class TestTorchLikelihoodModel:
    @pytest.mark.parametrize("quantiles", [[0.5], [0.1, 0.5, 0.9]])
    def test_quantile_sampling(self, quantiles, monkeypatch):
        likelihood = QuantileRegression(quantiles=quantiles)
        probs = torch.linspace(0, 1, 12).reshape(2, 3, 2, 1)
        monkeypatch.setattr(torch, "rand", lambda size: probs)
        offsets = torch.arange(12).reshape(2, 3, 2, 1)
        model_output = offsets + 10 * torch.tensor(quantiles)

        samples = likelihood.sample(model_output)

        expected = offsets.squeeze(-1) + 10 * probs.squeeze(-1).clamp(
            quantiles[0], quantiles[-1]
        )
        assert samples.shape == (2, 3, 2)
        torch.testing.assert_close(samples, expected)

    def test_intra_class_equality(self):
        for _, model_pair in likelihood_models.items():
            assert model_pair[0] == model_pair[0]
            assert model_pair[1] == model_pair[1]
            assert model_pair[0] != model_pair[1]

    def test_inter_class_equality(self):
        model_combinations = combinations(likelihood_models.keys(), 2)
        for first_model_name, second_model_name in model_combinations:
            assert (
                likelihood_models[first_model_name][0]
                != likelihood_models[second_model_name][0]
            )

    @pytest.mark.parametrize(
        "likelihood",
        [
            BernoulliLikelihood(),
            BernoulliLikelihood(prior_p=0.5),
            BetaLikelihood(),
            CauchyLikelihood(),
            ContinuousBernoulliLikelihood(),
            DirichletLikelihood(),
            DirichletLikelihood(prior_alphas=[1.0, 2.0]),
            ExponentialLikelihood(),
            ExponentialLikelihood(prior_lambda=0.5),
            GammaLikelihood(),
            GaussianLikelihood(),
            GaussianLikelihood(prior_mu=0.0, prior_sigma=1.0),
            GeometricLikelihood(),
            GumbelLikelihood(),
            HalfNormalLikelihood(),
            LaplaceLikelihood(),
            LogNormalLikelihood(),
            NegativeBinomialLikelihood(),
            PoissonLikelihood(),
            PoissonLikelihood(prior_lambda=2.0),
            QuantileRegression([0.1, 0.5, 0.9]),
            WeibullLikelihood(),
        ],
    )
    def test_compute_loss_uses_all_samples(self, likelihood):
        # the loss of a batch must be the average of the losses of its individual samples
        np.random.seed(0)
        torch.manual_seed(42)
        batch_size, n_times, n_components = 4, 3, 2
        model_output = torch.randn(
            batch_size, n_times, n_components, likelihood.num_parameters
        )
        if isinstance(likelihood, QuantileRegression):
            target = torch.randn(batch_size, n_times, n_components)
        else:
            params = likelihood._params_from_output(model_output)
            target = likelihood._distr_from_params(params).sample()

        loss = likelihood.compute_loss(model_output, target, None)
        loss_per_sample = torch.stack([
            likelihood.compute_loss(model_output[i : i + 1], target[i : i + 1], None)
            for i in range(batch_size)
        ])
        assert torch.allclose(loss, loss_per_sample.mean(), rtol=1e-03)

    @pytest.mark.parametrize(
        "likelihood",
        [
            BernoulliLikelihood(),
            BetaLikelihood(),
            CauchyLikelihood(),
            ContinuousBernoulliLikelihood(),
            ExponentialLikelihood(),
            GammaLikelihood(),
            GaussianLikelihood(),
            GeometricLikelihood(),
            GumbelLikelihood(),
            HalfNormalLikelihood(),
            LaplaceLikelihood(),
            LogNormalLikelihood(),
            NegativeBinomialLikelihood(),
            PoissonLikelihood(),
            QuantileRegression([0.1, 0.5, 0.9]),
            WeibullLikelihood(),
            ZeroInflatedLikelihood(ExponentialLikelihood()),
            ZeroInflatedLikelihood(GaussianLikelihood()),
            ZeroInflatedLikelihood(NegativeBinomialLikelihood()),
        ],
    )
    def test_predict_likelihood_parameters_component_order(self, likelihood):
        # parameters must be grouped by component, in the same order as `component_names()`
        # (<comp_0>_<param_0>, <comp_0>_<param_1>, ..., <comp_1>_<param_0>, ...)
        torch.manual_seed(42)
        n_components = 3
        model_output = torch.randn(2, 4, n_components, likelihood.num_parameters)

        params = likelihood.predict_likelihood_parameters(model_output)
        params_per_component = torch.cat(
            [
                likelihood.predict_likelihood_parameters(model_output[:, :, i : i + 1])
                for i in range(n_components)
            ],
            dim=-1,
        )
        assert params.shape == (2, 4, n_components * likelihood.num_parameters)
        assert torch.allclose(params, params_per_component)

    def test_negative_binomial_mean_and_variance(self):
        # the network outputs `mu` (mean) and `alpha` (dispersion): mean = mu, var = mu + alpha * mu**2
        likelihood = NegativeBinomialLikelihood()
        mu = torch.tensor([0.5, 3.0, 50.0, 1e4], dtype=torch.float64)
        alpha = torch.tensor([0.1, 0.2, 0.5, 2.0], dtype=torch.float64)
        distr = likelihood._distr_from_params((mu, alpha))
        assert torch.allclose(distr.mean, mu)
        assert torch.allclose(distr.variance, mu + alpha * mu**2)

        # the returned parameters `r` and `p` describe the same distribution
        model_output = torch.stack([mu, alpha], dim=-1).reshape(1, 1, 4, 2)
        # inverse of softplus
        model_output = model_output + torch.log(-torch.expm1(-model_output))
        params = likelihood.predict_likelihood_parameters(model_output).reshape(4, 2)
        r, p = params[:, 0], params[:, 1]
        assert torch.allclose(r, 1 / alpha)
        assert torch.allclose(r * p / (1 - p), mu)

        # loss stays finite for large means and small dispersion
        target = torch.tensor([0.0, 3.0, 60.0, 2e4], dtype=torch.float64)
        assert torch.isfinite(distr.log_prob(target)).all()

    def test_dirichlet_learns_concentration(self):
        likelihood = DirichletLikelihood()
        expected_alphas = torch.tensor(
            [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]],
            dtype=torch.float64,
        )
        model_output = torch.log(torch.expm1(expected_alphas)).reshape(2, 1, 3, 1)

        (alphas,) = likelihood._params_from_output(model_output)
        alphas = alphas[:, 0]
        torch.testing.assert_close(alphas, expected_alphas)

        means = alphas / alphas.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(means[0], means[1])

        distribution = likelihood._distr_from_params((alphas,))
        assert torch.all(distribution.variance[1] < distribution.variance[0])

        extreme_output = torch.tensor([-50.0, 0.0, 50.0], dtype=torch.float64).reshape(
            1, 1, 3, 1
        )
        (extreme_alphas,) = likelihood._params_from_output(extreme_output)
        assert torch.all(extreme_alphas > 0)
        assert torch.isfinite(extreme_alphas).all()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        "raw_mu,raw_alpha", [(-1000.0, 1.0), (1.0, -1000.0), (-1000.0, -1000.0)]
    )
    def test_negative_binomial_softplus_underflow(self, dtype, raw_mu, raw_alpha):
        # softplus underflows to 0 for raw outputs this negative; training must not get a NaN loss or gradient
        likelihood = NegativeBinomialLikelihood()
        model_output = torch.tensor([raw_mu, raw_alpha], dtype=dtype).repeat(1, 3, 1, 1)
        model_output.requires_grad_()
        target = torch.tensor([0.0, 1.0, 3000.0], dtype=dtype).reshape(1, 3, 1)

        loss = likelihood.compute_loss(model_output, target, None)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(model_output.grad).all()
        assert torch.isfinite(likelihood.sample(model_output.detach())).all()


def _target_in_support(likelihood, shape=(2, 4, 1), dtype=torch.float32):
    """Returns targets inside the support of `likelihood`, drawn from moderate distribution parameters."""
    torch.manual_seed(0)
    if isinstance(likelihood, DirichletLikelihood):
        return torch.distributions.Dirichlet(torch.ones(3)).sample(shape[:2]).to(dtype)
    n_params = len(likelihood.parameter_names)
    target = likelihood.sample(torch.zeros(shape + (n_params,))).reshape(shape)
    if isinstance(likelihood, ZeroInflatedLikelihood):
        target[0, 0, 0] = 0.0
    if isinstance(
        likelihood,
        BetaLikelihood | GammaLikelihood | LogNormalLikelihood | WeibullLikelihood,
    ):
        # keep targets away from the boundary of the support
        target = target.clamp(
            1e-3, 1 - 1e-3 if isinstance(likelihood, BetaLikelihood) else None
        )
    return target.to(dtype)


# likelihoods with strictly positive parameters mapped with a floored softplus
floored_likelihoods = [
    NegativeBinomialLikelihood(),
    BetaLikelihood(),
    CauchyLikelihood(),
    DirichletLikelihood(),
    ExponentialLikelihood(),
    GammaLikelihood(),
    GumbelLikelihood(),
    HalfNormalLikelihood(),
    LaplaceLikelihood(),
    LogNormalLikelihood(),
    WeibullLikelihood(),
]

distribution_likelihoods = floored_likelihoods + [
    GaussianLikelihood(),
    PoissonLikelihood(),
    BernoulliLikelihood(),
    ContinuousBernoulliLikelihood(),
    GeometricLikelihood(),
    ZeroInflatedLikelihood(PoissonLikelihood()),
    ZeroInflatedLikelihood(GammaLikelihood()),
]


class TestTorchLikelihoodNumerics:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("likelihood", floored_likelihoods)
    def test_positive_params_do_not_underflow(self, likelihood, dtype):
        # softplus underflows to 0 for very negative raw outputs (around -104 in float32), which is outside the
        # domain of positive parameters; the parameters are floored at the machine epsilon instead
        n_comp = 3 if isinstance(likelihood, DirichletLikelihood) else 1
        n_params = len(likelihood.parameter_names)
        model_output = torch.full((2, 4, n_comp, n_params), -120.0, dtype=dtype)
        model_output.requires_grad_()
        params = likelihood._params_from_output(model_output)
        # the distribution validates its parameters
        likelihood._distr_from_params(params)

        target = _target_in_support(likelihood, shape=(2, 4, 1), dtype=dtype)
        loss = likelihood.compute_loss(model_output, target, None)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(model_output.grad).all()

    def test_weibull_log_prob(self):
        # matches the reference density in float64
        scale, concentration = 1.7, 2.3
        values = np.array([0.05, 0.5, 1.0, 3.0, 10.0])
        likelihood = WeibullLikelihood()
        distr = likelihood._distr_from_params((
            torch.tensor(scale, dtype=torch.float64),
            torch.tensor(concentration, dtype=torch.float64),
        ))
        np.testing.assert_allclose(
            distr.log_prob(torch.tensor(values)).numpy(),
            stats.weibull_min.logpdf(values, concentration, scale=scale),
            rtol=1e-10,
        )

        # torch's transform-based Weibull underflows to an infinite log-probability in float32
        scale, concentration, value = (
            torch.tensor(10.0),
            torch.tensor(30.0),
            torch.tensor(0.34),
        )
        assert torch.isinf(
            torch.distributions.Weibull(scale, concentration).log_prob(value)
        )
        log_prob = likelihood._distr_from_params((scale, concentration)).log_prob(value)
        expected = stats.weibull_min.logpdf(0.34, 30.0, scale=10.0)
        np.testing.assert_allclose(log_prob.item(), expected, rtol=1e-5)

    @pytest.mark.parametrize(
        "likelihood,base_output,logit,target,dtype,rtol",
        [
            (BernoulliLikelihood(), [], 20.0, 0.0, torch.float32, 1e-3),
            (BernoulliLikelihood(), [], -20.0, 1.0, torch.float32, 1e-3),
            (BernoulliLikelihood(), [], 6.0, 0.0, torch.bfloat16, 1e-3),
            # torch approximates the normalizing constant near logit 0 and for large logits in float32
            (ContinuousBernoulliLikelihood(), [], 20.0, 0.1, torch.float32, 0.1),
            (GeometricLikelihood(), [], 20.0, 3.0, torch.float32, 1e-3),
            (GeometricLikelihood(), [], 6.0, 3.0, torch.bfloat16, 1e-3),
            (
                ZeroInflatedLikelihood(PoissonLikelihood()),
                [4.0],
                20.0,
                1.0,
                torch.float32,
                1e-3,
            ),
            (
                ZeroInflatedLikelihood(PoissonLikelihood()),
                [4.0],
                6.0,
                1.0,
                torch.bfloat16,
                1e-3,
            ),
            (
                ZeroInflatedLikelihood(PoissonLikelihood()),
                [4.0],
                -5.0,
                0.0,
                torch.bfloat16,
                1e-3,
            ),
        ],
    )
    def test_probabilities_from_logits(
        self, likelihood, base_output, logit, target, dtype, rtol
    ):
        # probabilities are parameterized with logits: when the predicted probability rounds to 0 or 1, the loss
        # stays exact and the gradient does not vanish (it did with a probability clamped to [eps, 1 - eps])
        def loss_and_grad(lkl, out_dtype):
            output = torch.tensor(base_output + [logit], dtype=out_dtype).reshape(
                1, 1, 1, -1
            )
            output.requires_grad_()
            loss = lkl.compute_loss(
                output, torch.tensor(target, dtype=out_dtype).reshape(1, 1, 1), None
            )
            loss.backward()
            return loss.double(), output.grad[..., -1].double()

        loss, grad = loss_and_grad(likelihood, dtype)
        assert loss.dtype == torch.float64 and torch.isfinite(loss)
        # reference: the same computation in float64 (where the probabilities do not round to 0 or 1)
        loss_ref, grad_ref = loss_and_grad(likelihood, torch.float64)
        assert abs(grad_ref.item()) > 0.1
        np.testing.assert_allclose(loss.item(), loss_ref.item(), rtol=rtol)
        np.testing.assert_allclose(grad.item(), grad_ref.item(), rtol=max(rtol, 1e-2))
        # gradient descent moves the logit towards the observation
        assert torch.sign(grad) == torch.sign(grad_ref)

    def test_geometric_and_zero_inflated_reference_loss(self):
        # the closed-form logit-based losses against scipy in float64
        logit, rate_output = 1.3, 0.7
        p, rate = 1 / (1 + np.exp(-logit)), np.log1p(np.exp(rate_output))
        values = np.array([0.0, 1.0, 4.0])
        geometric = GeometricLikelihood()
        output = torch.full((1, 3, 1, 1), logit, dtype=torch.float64)
        loss = geometric.compute_loss(
            output, torch.tensor(values).reshape(1, 3, 1), None
        )
        # torch counts failures before the first success (scipy counts trials)
        np.testing.assert_allclose(
            loss.item(), -stats.geom.logpmf(values + 1, p).mean()
        )

        zi = ZeroInflatedLikelihood(PoissonLikelihood())
        output = torch.tensor([rate_output, logit], dtype=torch.float64).expand(
            1, 3, 1, 2
        )
        loss = zi.compute_loss(output, torch.tensor(values).reshape(1, 3, 1), None)
        expected = np.where(
            values == 0,
            np.log(p + (1 - p) * np.exp(-rate)),
            np.log(1 - p) + stats.poisson.logpmf(values, rate),
        )
        np.testing.assert_allclose(loss.item(), -expected.mean())

    @pytest.mark.parametrize(
        "likelihood,expected",
        [
            (BernoulliLikelihood(), lambda x: torch.sigmoid(x)),
            (ContinuousBernoulliLikelihood(), lambda x: torch.sigmoid(x)),
            (GeometricLikelihood(), lambda x: torch.sigmoid(x)),
        ],
    )
    def test_predict_likelihood_parameters_are_probabilities(
        self, likelihood, expected
    ):
        model_output = torch.linspace(-3, 3, 6).reshape(1, 3, 2, 1)
        params = likelihood.predict_likelihood_parameters(model_output)
        assert params.shape == (1, 3, 2)
        torch.testing.assert_close(params, expected(model_output[..., 0]))

    def test_bernoulli_prior(self):
        # the prior is a probability, the model output a logit
        prior_p, prior_strength, logit = 0.3, 0.5, 1.2
        likelihood = BernoulliLikelihood(prior_p=prior_p, prior_strength=prior_strength)
        model_output = torch.full((1, 2, 1, 1), logit, dtype=torch.float64)
        target = torch.tensor([0.0, 1.0], dtype=torch.float64).reshape(1, 2, 1)
        loss = likelihood.compute_loss(model_output, target, None)

        p = 1 / (1 + np.exp(-logit))
        nll = -stats.bernoulli.logpmf([0, 1], p).mean()
        kl = prior_p * np.log(prior_p / p) + (1 - prior_p) * np.log(
            (1 - prior_p) / (1 - p)
        )
        np.testing.assert_allclose(loss.item(), nll + prior_strength * kl)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("likelihood", distribution_likelihoods)
    def test_low_precision(self, likelihood, dtype):
        # the likelihood is computed in float32; samples and parameters are returned in the model output dtype
        n_comp = 3 if isinstance(likelihood, DirichletLikelihood) else 1
        n_params = len(likelihood.parameter_names)
        model_output = (0.1 * torch.randn((2, 4, n_comp, n_params))).to(dtype)
        model_output.requires_grad_()
        target = _target_in_support(likelihood, shape=(2, 4, 1), dtype=dtype)

        loss = likelihood.compute_loss(model_output, target, None)
        loss.backward()
        assert loss.dtype == torch.float32
        assert torch.isfinite(loss)
        assert torch.isfinite(model_output.grad).all()

        sample = likelihood.sample(model_output.detach())
        assert sample.dtype == dtype
        assert sample.shape == (2, 4, n_comp)
        assert torch.isfinite(sample).all()

        params = likelihood.predict_likelihood_parameters(model_output.detach())
        assert params.dtype == dtype
        assert params.shape == (2, 4, n_comp * n_params)

    def test_dirichlet_sample_weight(self):
        # Dirichlet has one joint loss per (sample, time); each one is weighted by the mean of its component weights
        likelihood = DirichletLikelihood()
        torch.manual_seed(0)
        model_output = torch.randn(
            (2, 2, 3, 1), dtype=torch.float64, requires_grad=True
        )
        target = torch.distributions.Dirichlet(
            torch.ones(3, dtype=torch.float64)
        ).sample((2, 2))
        weight = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.float64)

        alphas = torch.nn.functional.softplus(model_output[..., 0])
        per_obs = -torch.distributions.Dirichlet(alphas).log_prob(target)
        expected = (per_obs * weight).mean()

        # shared weights, as a single component or repeated for all components
        for sample_weight in [weight[..., None], weight[..., None].expand(2, 2, 3)]:
            loss = likelihood.compute_loss(model_output, target, sample_weight)
            torch.testing.assert_close(loss, expected)
            (grad,) = torch.autograd.grad(loss, model_output)
            # zero-weighted observations do not contribute to the gradient
            assert torch.all(grad[0] == 0)
            assert torch.all(grad[1] != 0)

        # component-specific weights: the mean of the component weights
        component_weight = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64).expand(
            2, 2, 3
        )
        loss = likelihood.compute_loss(model_output, target, component_weight)
        torch.testing.assert_close(loss, per_obs.mean())

    @pytest.mark.parametrize(
        "likelihood,invalid_value",
        [
            (GaussianLikelihood(), float("nan")),
            (PoissonLikelihood(), -1.0),
            (NegativeBinomialLikelihood(), 2.5),
            (BernoulliLikelihood(), 2.0),
            (BetaLikelihood(), 0.0),
            (BetaLikelihood(), 1.0),
            (ContinuousBernoulliLikelihood(), 1.5),
            (ExponentialLikelihood(), -1.0),
            (GammaLikelihood(), 0.0),
            (GeometricLikelihood(), 1.5),
            (HalfNormalLikelihood(), -1.0),
            (LogNormalLikelihood(), 0.0),
            (WeibullLikelihood(), 0.0),
            (ZeroInflatedLikelihood(GammaLikelihood()), -1.0),
        ],
    )
    def test_invalid_targets(self, likelihood, invalid_value):
        n_params = len(likelihood.parameter_names)
        target = _target_in_support(likelihood)
        target[1, 2, 0] = invalid_value
        with pytest.raises(ValueError) as exc:
            likelihood.compute_loss(torch.zeros((2, 4, 1, n_params)), target, None)
        msg = str(exc.value)
        assert (
            f"`{type(likelihood).__name__}` requires target values within the support"
            in msg
        )
        assert f"some examples: [{invalid_value}]" in msg

    @pytest.mark.parametrize(
        "likelihood,valid_value",
        [
            (
                PoissonLikelihood(),
                2.5,
            ),  # the Poisson NLL loss accepts non-integer targets
            (ContinuousBernoulliLikelihood(), 0.0),
            (ContinuousBernoulliLikelihood(), 1.0),
            (ExponentialLikelihood(), 0.0),
            (HalfNormalLikelihood(), 0.0),
            (ZeroInflatedLikelihood(GammaLikelihood()), 0.0),
            (ZeroInflatedLikelihood(PoissonLikelihood()), 0.0),
        ],
    )
    def test_valid_boundary_targets(self, likelihood, valid_value):
        n_params = len(likelihood.parameter_names)
        target = _target_in_support(likelihood)
        target[1, 2, 0] = valid_value
        loss = likelihood.compute_loss(torch.zeros((2, 4, 1, n_params)), target, None)
        assert torch.isfinite(loss)

    def test_invalid_dirichlet_targets(self):
        likelihood = DirichletLikelihood()
        target = _target_in_support(likelihood)
        target[1, 2] = torch.tensor([0.5, 0.5, 0.5])
        with pytest.raises(ValueError) as exc:
            likelihood.compute_loss(torch.zeros((2, 4, 3, 1)), target, None)
        msg = str(exc.value)
        assert "the current batch contains invalid target values" in msg
        assert "some examples: [[0.5, 0.5, 0.5]]" in msg

    def test_explicit_validate_args(self):
        # the sample validation is opt-in per distribution and does not depend on the global default
        weibull = _StableWeibull(torch.ones(1), torch.ones(1), validate_args=True)
        with pytest.raises(ValueError):
            weibull.log_prob(torch.tensor([-1.0]))

        geometric = _LogitGeometric(torch.zeros(1), validate_args=True)
        with pytest.raises(ValueError):
            geometric.log_prob(torch.tensor([1.5]))

        unchecked = _LogitGeometric(torch.zeros(1), validate_args=False)
        assert torch.isfinite(unchecked.log_prob(torch.tensor([1.5])))

    def test_gaussian_beta_nll_reference_loss(self):
        # beta-NLL weights each element's NLL by sigma^(2 * beta), with the weight detached
        beta = 0.5
        likelihood = GaussianLikelihood(beta_nll=beta)
        output = torch.randn((2, 4, 1, 2), dtype=torch.float64)
        target = torch.randn((2, 4, 1), dtype=torch.float64)

        mu, sigma = likelihood._params_from_output(output)
        nll = -torch.distributions.Normal(mu, sigma).log_prob(target)
        expected = (nll * sigma.detach() ** (2 * beta)).mean()

        loss = likelihood.compute_loss(output, target, None)
        torch.testing.assert_close(loss, expected)

    def test_no_target_check_without_support(self, monkeypatch):
        # a likelihood without a known target support skips the target check
        likelihood = GaussianLikelihood()
        target = torch.full((2, 4, 1), float("nan"))
        with pytest.raises(ValueError):
            likelihood.compute_loss(torch.zeros((2, 4, 1, 2)), target, None)

        monkeypatch.setattr(likelihood, "_target_support", None)
        loss = likelihood.compute_loss(torch.zeros((2, 4, 1, 2)), target, None)
        assert torch.isnan(loss)


class TestTorchLikelihoodInputValidation:
    def test_gaussian_negative_prior_mu(self):
        with pytest.raises(ValueError, match="strictly positive"):
            GaussianLikelihood(prior_sigma=-1.0)

    def test_exponential_negative_lmbda(self):
        with pytest.raises(ValueError, match="strictly positive"):
            ExponentialLikelihood(prior_lambda=-0.5)

    def test_beta_invalid_prior(self):
        with pytest.raises(ValueError, match="strictly positive"):
            BetaLikelihood(prior_alpha=-1.0)

    def test_gaussian_negative_prior_sigma_sequence(self):
        with pytest.raises(
            ValueError, match="All provided parameters.*strictly positive"
        ):
            GaussianLikelihood(prior_sigma=[-1.0, 1.0])

    def test_quantile_input_tensors(self):
        qs = [0.1, 0.5, 0.9]
        lkl = QuantileRegression(qs)

        output_shape = (4, 3, 2, len(qs))
        target_shape = (4, 3, 2)
        with pytest.raises(
            ValueError, match="mismatch between predicted and target shape."
        ):
            lkl.compute_loss(
                model_output=torch.zeros(output_shape[:-1]),
                target=torch.zeros(target_shape),
                sample_weight=torch.zeros(target_shape),
            )

        with pytest.raises(
            ValueError, match="mismatch between number of predicted quantiles."
        ):
            lkl.compute_loss(
                model_output=torch.zeros(output_shape[:-1] + (len(qs) - 1,)),
                target=torch.zeros(target_shape),
                sample_weight=torch.zeros(target_shape),
            )


def _float64(value):
    return torch.tensor(value, dtype=torch.float64)


class TestZeroInflatedDistribution:
    @pytest.mark.parametrize(
        "base_distr,ref_log_prob,values",
        [
            (
                torch.distributions.Poisson(_float64(2.5)),
                lambda y: stats.poisson.logpmf(y, 2.5),
                [0.0, 1.0, 3.0, 7.0],
            ),
            (
                # torch's `probs` is the success probability; scipy's `p` is the failure probability
                torch.distributions.NegativeBinomial(_float64(2.0), _float64(0.4)),
                lambda y: stats.nbinom.logpmf(y, 2.0, 0.6),
                [0.0, 1.0, 3.0, 7.0],
            ),
            (
                torch.distributions.Gamma(_float64(2.0), _float64(1.5)),
                lambda y: stats.gamma.logpdf(y, 2.0, scale=1 / 1.5),
                [0.0, 0.3, 1.0, 4.0],
            ),
            (
                torch.distributions.LogNormal(_float64(0.5), _float64(0.8)),
                lambda y: stats.lognorm.logpdf(y, 0.8, scale=np.exp(0.5)),
                [0.0, 0.3, 1.0, 4.0],
            ),
            (
                torch.distributions.Normal(_float64(1.0), _float64(2.0)),
                lambda y: stats.norm.logpdf(y, 1.0, 2.0),
                [0.0, -1.5, 0.3, 4.0],
            ),
        ],
    )
    def test_log_prob(self, base_distr, ref_log_prob, values):
        gate = 0.3
        distr = _ZeroInflatedDistribution(base_distr, torch.logit(_float64(gate)))
        expected = []
        for y in values:
            if y != 0:
                expected.append(np.log(1 - gate) + ref_log_prob(y))
            elif base_distr.support.is_discrete:
                expected.append(np.log(gate + (1 - gate) * np.exp(ref_log_prob(0.0))))
            else:
                expected.append(np.log(gate))
        np.testing.assert_allclose(
            distr.log_prob(_float64(values)).numpy(), expected, rtol=1e-6
        )

    def test_mean(self):
        base = torch.distributions.Poisson(torch.tensor([2.0, 5.0]))
        distr = _ZeroInflatedDistribution(base, torch.logit(torch.tensor([0.25, 0.5])))
        assert torch.allclose(distr.mean, torch.tensor([1.5, 2.5]))

    def test_sample_zero_fraction(self):
        torch.manual_seed(42)
        p_0, lmbda = 0.5, 3.0
        rate = torch.full((20000,), lmbda)
        distr = _ZeroInflatedDistribution(
            torch.distributions.Poisson(rate), torch.logit(torch.full((20000,), p_0))
        )
        zero_fraction = (distr.sample() == 0).float().mean()
        # ZI-poisson: zero probability = p_0 + (1 - p_0) e**(-lamdba)
        expected = p_0 + p_0 * torch.exp(torch.tensor(-lmbda))
        assert abs(zero_fraction - expected) < 0.01


class TestZeroInflatedLikelihood:
    @pytest.mark.parametrize(
        "likelihood",
        [
            QuantileRegression(),
            DirichletLikelihood(),
            BernoulliLikelihood(),
            ZeroInflatedLikelihood(PoissonLikelihood()),
            PoissonLikelihood(prior_lambda=2.0),
            GaussianLikelihood(prior_mu=0.0),
            GaussianLikelihood(beta_nll=0.5),
        ],
    )
    def test_unsupported_likelihoods(self, likelihood):
        with pytest.raises(ValueError, match="does not support"):
            ZeroInflatedLikelihood(likelihood)

    def test_parameter_names(self):
        likelihood = ZeroInflatedLikelihood(NegativeBinomialLikelihood())
        assert likelihood.num_parameters == 3
        assert likelihood.component_names(components=["a", "b"]) == [
            "a_r",
            "a_p",
            "a_zi_p",
            "b_r",
            "b_p",
            "b_zi_p",
        ]

    def test_equality(self):
        assert ZeroInflatedLikelihood(PoissonLikelihood()) == ZeroInflatedLikelihood(
            PoissonLikelihood()
        )
        assert ZeroInflatedLikelihood(PoissonLikelihood()) != ZeroInflatedLikelihood(
            GammaLikelihood()
        )
        assert ZeroInflatedLikelihood(PoissonLikelihood()) != PoissonLikelihood()

    def test_predict_likelihood_parameters(self):
        torch.manual_seed(42)
        likelihood = ZeroInflatedLikelihood(NegativeBinomialLikelihood())
        model_output = torch.randn(2, 4, 3, 3)
        params = likelihood.predict_likelihood_parameters(model_output)

        base_params = NegativeBinomialLikelihood().predict_likelihood_parameters(
            model_output[..., :2]
        )
        gate = torch.sigmoid(model_output[..., 2:])
        expected = torch.cat([base_params.reshape(2, 4, 3, 2), gate], dim=3)
        assert torch.allclose(params, expected.reshape(2, 4, 9))

    def test_sample(self):
        torch.manual_seed(42)
        likelihood = ZeroInflatedLikelihood(PoissonLikelihood())
        # gate logit 0 -> zi_p = 0.5; base rate softplus(3) ~ 3.05
        model_output = torch.zeros(20000, 1, 1, 2)
        model_output[..., 0] = 3.0
        samples = likelihood.sample(model_output)
        assert samples.shape == (20000, 1, 1)
        rate = torch.nn.functional.softplus(torch.tensor(3.0))
        expected = 0.5 + 0.5 * torch.exp(-rate)
        assert abs((samples == 0).float().mean() - expected) < 0.01

    @pytest.mark.parametrize(
        "base_likelihood",
        [
            BetaLikelihood(),
            CauchyLikelihood(),
            ContinuousBernoulliLikelihood(),
            ExponentialLikelihood(),
            GammaLikelihood(),
            GaussianLikelihood(),
            GeometricLikelihood(),
            GumbelLikelihood(),
            HalfNormalLikelihood(),
            LaplaceLikelihood(),
            LogNormalLikelihood(),
            NegativeBinomialLikelihood(),
            PoissonLikelihood(),
            WeibullLikelihood(),
        ],
    )
    def test_loss_with_zero_targets(self, base_likelihood):
        torch.manual_seed(42)
        likelihood = ZeroInflatedLikelihood(base_likelihood)
        model_output = torch.randn(
            4, 3, 2, likelihood.num_parameters, requires_grad=True
        )
        with torch.no_grad():
            params = likelihood._params_from_output(model_output)
            target = likelihood._distr_from_params(params).sample()
        target[:, 0, 0] = 0.0

        loss = likelihood.compute_loss(model_output, target, None)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(model_output.grad).all()
        # every sample of the batch contributes to the gradient
        assert (model_output.grad.abs().sum(dim=(1, 2, 3)) > 0).all()
