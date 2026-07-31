# -*- coding: utf-8 -*-
"""
Two-limit censored normal likelihood with an identity link.

The model follows the two-limit Tobit specification used for a proportion by
Burkey and Harris (2003). A latent response follows a normal distribution.
Latent values at or below the lower limit are observed at the lower limit,
values between the limits are observed unchanged, and values at or above the
upper limit are observed at the upper limit.

For limits 0 and 1, the observation likelihood is:

    P(Y = 0)   = Phi((0 - eta) / sigma)
    f(Y = y)   = Normal(y | eta, sigma^2), 0 < y < 1
    P(Y = 1)   = 1 - Phi((1 - eta) / sigma)

References
----------
Burkey, M. L. and Harris, T. R. (2003). Modeling a share or proportion with
logit or Tobit: The effect of outcommuting on retail sales leakages. The Review
of Regional Studies, 33(3), 328-342.

Maddala, G. S. (1983). Limited-Dependent and Qualitative Variables in
Econometrics. Cambridge University Press.
"""

import numpy as np
import scipy


class TwoLimitCensoredNormalLikelihood:

    # Initialise a two-limit censored normal likelihood
    def __init__(self, variance=None, lower_limit=0.0, upper_limit=1.0, obs_prec_shape=1.0, obs_prec_rate=0.00005):
        if upper_limit <= lower_limit:
            raise ValueError("upper_limit must be greater than lower_limit")
        if variance is not None and variance <= 0.0:
            raise ValueError("variance must be greater than zero")

        self.lower_limit = float(lower_limit)
        self.upper_limit = float(upper_limit)
        self.fixed_variance = None if variance is None else float(variance)
        self.fixed_obs_tau = None if variance is None else float(1.0 / variance)
        self.obs_prec_shape = float(obs_prec_shape)
        self.obs_prec_rate = float(obs_prec_rate)
        self.last_hyper = self.fixed_obs_tau
        self.initial_intercept = None
        return

    # Convert inputs into numpy arrays using the array interface
    def to_numpy(self, values):
        return np.asarray(values, dtype=float)

    # Return the active observation precision
    def observation_precision(self, hyper=None):
        if self.fixed_obs_tau is not None:
            return self.fixed_obs_tau
        if hyper is not None:
            return self.to_numpy(hyper)
        if self.last_hyper is None:
            raise ValueError("Likelihood precision has not been initialised")
        return self.last_hyper

    # Return the active observation standard deviation
    def observation_sd(self, hyper=None):
        return np.sqrt(1.0 / self.observation_precision(hyper))

    # Identify lower-limit, interior and upper-limit observations
    def response_masks(self, response_vals):
        response_np = self.to_numpy(response_vals)
        lower_mask = response_np <= self.lower_limit
        upper_mask = response_np >= self.upper_limit
        interior_mask = (~lower_mask) & (~upper_mask)
        invalid_mask = (response_np < self.lower_limit) | (response_np > self.upper_limit)
        return lower_mask, interior_mask, upper_mask, invalid_mask

    # Compute the log likelihood for a supplied latent mean and precision
    def censored_loglik(self, response_vals, latent_mean, obs_tau):
        response_np, mean_np = np.broadcast_arrays(self.to_numpy(response_vals), self.to_numpy(latent_mean))
        tau_np = self.to_numpy(obs_tau)
        sd_np = np.sqrt(1.0 / tau_np)
        lower_mask, interior_mask, upper_mask, invalid_mask = self.response_masks(response_np)
        log_vals = np.empty(response_np.shape, dtype=float)

        lower_z = (self.lower_limit - mean_np) / sd_np
        upper_z = (self.upper_limit - mean_np) / sd_np
        log_vals[lower_mask] = scipy.special.log_ndtr(lower_z[lower_mask])

        if np.any(interior_mask):
            residual = response_np[interior_mask] - mean_np[interior_mask]
            tau_interior = np.broadcast_to(tau_np, response_np.shape)[interior_mask]
            log_vals[interior_mask] = (
                0.5 * np.log(tau_interior)
                - 0.5 * np.log(2.0 * np.pi)
                - 0.5 * np.square(residual) * tau_interior
            )

        log_vals[upper_mask] = scipy.special.log_ndtr(-upper_z[upper_mask])
        log_vals[invalid_mask] = -np.inf
        return log_vals

    # Estimate an intercept-only censored normal model for initial values
    def intercept_only_initial_values(self, response_vals):
        response_np = self.to_numpy(response_vals)
        if np.any((response_np < self.lower_limit) | (response_np > self.upper_limit)):
            raise ValueError("Responses must lie between the censoring limits")

        observed_mean = float(np.mean(response_np))
        observed_sd = max(float(np.std(response_np, ddof=1)), 1e-6)

        if self.fixed_obs_tau is not None:
            def objective(mean_value):
                return -float(np.sum(self.censored_loglik(response_np, mean_value, self.fixed_obs_tau)))

            span = self.upper_limit - self.lower_limit
            bound_width = max(10.0 * np.sqrt(self.fixed_variance), span)
            result = scipy.optimize.minimize_scalar(
                objective,
                bounds=(self.lower_limit - bound_width, self.upper_limit + bound_width),
                method="bounded",
            )
            return float(result.x), float(self.fixed_obs_tau)

        def objective(parameters):
            mean_value, log_sd = parameters
            obs_tau = np.exp(-2.0 * log_sd)
            return -float(np.sum(self.censored_loglik(response_np, mean_value, obs_tau)))

        result = scipy.optimize.minimize(
            objective,
            x0=np.array([observed_mean, np.log(observed_sd)]),
            method="L-BFGS-B",
            bounds=[(self.lower_limit - 10.0, self.upper_limit + 10.0), (-12.0, 8.0)],
        )
        mean_value, log_sd = result.x
        return float(mean_value), float(np.exp(-2.0 * log_sd))

    # Return the initial likelihood precision
    def hyper_init(self, response_vals):
        intercept_value, obs_tau = self.intercept_only_initial_values(response_vals)
        self.initial_intercept = intercept_value
        self.last_hyper = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        return float(self.last_hyper)

    # Update precision by maximising its conditional posterior
    def hyper_update(self, response_vals, linear_pred, hyper=None):
        if self.fixed_obs_tau is not None:
            self.last_hyper = float(self.fixed_obs_tau)
            return self.last_hyper

        response_np = self.to_numpy(response_vals)
        mean_np = self.to_numpy(linear_pred)

        def negative_log_posterior(log_tau):
            obs_tau = float(np.exp(log_tau))
            log_likelihood = float(np.sum(self.censored_loglik(response_np, mean_np, obs_tau)))
            log_prior = ((self.obs_prec_shape - 1.0) * log_tau) - (self.obs_prec_rate * obs_tau)
            return -(log_likelihood + log_prior)

        result = scipy.optimize.minimize_scalar(
            negative_log_posterior,
            bounds=(-20.0, 30.0),
            method="bounded",
        )
        self.last_hyper = float(np.exp(result.x))
        return self.last_hyper

    # Return whether the likelihood precision changes with the latent values
    def hyper_dynamic(self):
        return self.fixed_obs_tau is None

    # Return the gamma-prior contribution of the observation precision
    def hyper_logprior(self, hyper):
        if self.fixed_obs_tau is not None:
            return 0.0
        obs_tau = float(self.last_hyper if hyper is None else hyper)
        return float((self.obs_prec_shape - 1.0) * np.log(obs_tau) - (self.obs_prec_rate * obs_tau))

    # Return an empirically estimated latent intercept for solver initialisation
    def default_intercept(self, response_vals):
        if self.initial_intercept is None:
            intercept_value, obs_tau = self.intercept_only_initial_values(response_vals)
            self.initial_intercept = intercept_value
            if self.fixed_obs_tau is None and self.last_hyper is None:
                self.last_hyper = obs_tau
        return float(self.initial_intercept)

    # Return a lower latent-response bound for prior heuristics
    def prior_lower(self, response_vals):
        response_np = self.to_numpy(response_vals)
        return float(np.percentile(response_np, 1))

    # Return an upper latent-response bound for prior heuristics
    def prior_upper(self, response_vals):
        response_np = self.to_numpy(response_vals)
        return float(np.percentile(response_np, 99))

    # Keep the identity-link linear predictor unchanged
    def cap_linpred(self, linear_pred):
        return self.to_numpy(linear_pred)

    # Keep the identity-link linear predictor unchanged
    def clip_linpred(self, linear_pred):
        return self.to_numpy(linear_pred)

    # Precompute response masks for likelihood evaluation
    def precompute(self, response_vals, hyper=None):
        lower_mask, interior_mask, upper_mask, invalid_mask = self.response_masks(response_vals)
        return {
            "lower_mask": lower_mask,
            "interior_mask": interior_mask,
            "upper_mask": upper_mask,
            "invalid_mask": invalid_mask,
        }

    # Compute the expected observed response after censoring
    def mean(self, linear_pred, hyper=None):
        latent_mean = self.to_numpy(linear_pred)
        sd = self.observation_sd(hyper)
        lower_z = (self.lower_limit - latent_mean) / sd
        upper_z = (self.upper_limit - latent_mean) / sd
        lower_cdf = scipy.special.ndtr(lower_z)
        upper_cdf = scipy.special.ndtr(upper_z)
        lower_pdf = np.exp(-0.5 * np.square(lower_z)) / np.sqrt(2.0 * np.pi)
        upper_pdf = np.exp(-0.5 * np.square(upper_z)) / np.sqrt(2.0 * np.pi)
        interior_mass = upper_cdf - lower_cdf
        observed_mean = (
            self.lower_limit * lower_cdf
            + latent_mean * interior_mass
            + sd * (lower_pdf - upper_pdf)
            + self.upper_limit * (1.0 - upper_cdf)
        )
        return observed_mean

    # Recover the latent normal mean from the expected censored response
    def latent_mean_from_observed_mean(self, mean_vals, hyper=None):
        observed_mean = np.clip(self.to_numpy(mean_vals), self.lower_limit, self.upper_limit)
        sd = self.observation_sd(hyper)
        sd_broadcast = np.broadcast_to(sd, observed_mean.shape)
        span = self.upper_limit - self.lower_limit
        lower_search = np.full(observed_mean.shape, self.lower_limit) - (12.0 * sd_broadcast) - span
        upper_search = np.full(observed_mean.shape, self.upper_limit) + (12.0 * sd_broadcast) + span

        for _ in range(60):
            midpoint = 0.5 * (lower_search + upper_search)
            midpoint_mean = self.mean(midpoint, hyper)
            lower_search = np.where(midpoint_mean < observed_mean, midpoint, lower_search)
            upper_search = np.where(midpoint_mean >= observed_mean, midpoint, upper_search)

        return 0.5 * (lower_search + upper_search)

    # Compute per-observation log likelihood contributions
    def loglik(self, response_vals, linear_pred, cache=None, hyper=None):
        latent_mean = self.cap_linpred(linear_pred)
        obs_tau = self.observation_precision(hyper)
        return self.censored_loglik(response_vals, latent_mean, obs_tau)

    # Compute the summed log likelihood across observations
    def logsum(self, response_vals, linear_pred, cache=None, hyper=None):
        return float(np.sum(self.loglik(response_vals, linear_pred, cache, hyper)))

    # Compute the summed likelihood when an observed mean has already been built
    def logsum_from_mean(self, response_vals, linear_pred, mean_vals, cache=None, hyper=None):
        latent_mean = self.latent_mean_from_observed_mean(mean_vals, hyper)
        obs_tau = self.observation_precision(hyper)
        return float(np.sum(self.censored_loglik(response_vals, latent_mean, obs_tau)))

    # Compute a numerically stable inverse Mills ratio
    def inverse_mills_ratio(self, values):
        values_np = self.to_numpy(values)
        log_pdf = -0.5 * np.square(values_np) - 0.5 * np.log(2.0 * np.pi)
        log_cdf = scipy.special.log_ndtr(values_np)
        return np.exp(np.clip(log_pdf - log_cdf, -745.0, 700.0))

    # Compute the score with respect to the latent normal mean
    def score(self, response_vals, linear_pred, hyper=None):
        response_np, mean_np = np.broadcast_arrays(self.to_numpy(response_vals), self.cap_linpred(linear_pred))
        obs_tau = self.observation_precision(hyper)
        sd = self.observation_sd(hyper)
        tau_broadcast = np.broadcast_to(obs_tau, response_np.shape)
        sd_broadcast = np.broadcast_to(sd, response_np.shape)
        lower_mask, interior_mask, upper_mask, _ = self.response_masks(response_np)
        score_vals = np.zeros(response_np.shape, dtype=float)

        lower_z = (self.lower_limit - mean_np) / sd_broadcast
        upper_tail_z = (mean_np - self.upper_limit) / sd_broadcast
        score_vals[lower_mask] = -self.inverse_mills_ratio(lower_z[lower_mask]) / sd_broadcast[lower_mask]
        score_vals[interior_mask] = (response_np[interior_mask] - mean_np[interior_mask]) * tau_broadcast[interior_mask]
        score_vals[upper_mask] = self.inverse_mills_ratio(upper_tail_z[upper_mask]) / sd_broadcast[upper_mask]
        return score_vals

    # Compute the curvature with respect to the latent normal mean
    def curvature(self, response_vals, linear_pred, hyper=None):
        response_np, mean_np = np.broadcast_arrays(self.to_numpy(response_vals), self.cap_linpred(linear_pred))
        obs_tau = self.observation_precision(hyper)
        sd = self.observation_sd(hyper)
        tau_broadcast = np.broadcast_to(obs_tau, response_np.shape)
        sd_broadcast = np.broadcast_to(sd, response_np.shape)
        lower_mask, interior_mask, upper_mask, _ = self.response_masks(response_np)
        curvature_vals = np.zeros(response_np.shape, dtype=float)

        lower_z = (self.lower_limit - mean_np) / sd_broadcast
        lower_mills = self.inverse_mills_ratio(lower_z)
        curvature_vals[lower_mask] = -(
            lower_mills[lower_mask] * (lower_z[lower_mask] + lower_mills[lower_mask])
        ) / np.square(sd_broadcast[lower_mask])

        curvature_vals[interior_mask] = -tau_broadcast[interior_mask]

        upper_tail_z = (mean_np - self.upper_limit) / sd_broadcast
        upper_mills = self.inverse_mills_ratio(upper_tail_z)
        curvature_vals[upper_mask] = -(
            upper_mills[upper_mask] * (upper_tail_z[upper_mask] + upper_mills[upper_mask])
        ) / np.square(sd_broadcast[upper_mask])
        return curvature_vals

    # Compute positive curvature weights used in precision construction
    def weight(self, response_vals, linear_pred, hyper=None):
        return np.maximum(-self.curvature(response_vals, linear_pred, hyper), np.finfo(float).tiny)

    # Compute pointwise log probabilities
    def logprob(self, response_vals, linear_pred, cache=None, hyper=None):
        return self.loglik(response_vals, linear_pred, cache, hyper)

    # Compute the predictive CDF for the observed censored response
    def cdf(self, response_vals, linear_pred, hyper=None):
        response_np, mean_np = np.broadcast_arrays(self.to_numpy(response_vals), self.cap_linpred(linear_pred))
        sd = self.observation_sd(hyper)
        cdf_vals = scipy.stats.norm.cdf(response_np, loc=mean_np, scale=sd)
        cdf_vals = np.where(response_np < self.lower_limit, 0.0, cdf_vals)
        cdf_vals = np.where(response_np >= self.upper_limit, 1.0, cdf_vals)
        return cdf_vals

    # Compute CDF bounds for randomised PIT at the censoring limits
    def pitbounds(self, response_vals, linear_pred, hyper=None):
        response_np, mean_np = np.broadcast_arrays(self.to_numpy(response_vals), self.cap_linpred(linear_pred))
        sd = self.observation_sd(hyper)
        cdf_upper = self.cdf(response_np, mean_np, hyper)
        cdf_lower = cdf_upper.copy()
        lower_mask, _, upper_mask, _ = self.response_masks(response_np)
        cdf_lower[lower_mask] = 0.0
        cdf_upper[lower_mask] = scipy.stats.norm.cdf(self.lower_limit, loc=mean_np[lower_mask], scale=np.broadcast_to(sd, response_np.shape)[lower_mask])
        cdf_lower[upper_mask] = scipy.stats.norm.cdf(self.upper_limit, loc=mean_np[upper_mask], scale=np.broadcast_to(sd, response_np.shape)[upper_mask])
        cdf_upper[upper_mask] = 1.0
        return cdf_lower, cdf_upper

    # Draw observed outcomes by censoring latent normal draws at both limits
    def draw(self, linear_pred, rng=None, hyper=None):
        rng_use = np.random if rng is None else rng
        latent_mean = self.cap_linpred(linear_pred)
        latent_draws = rng_use.normal(latent_mean, self.observation_sd(hyper))
        return np.clip(latent_draws, self.lower_limit, self.upper_limit)

    # Draw outcomes when the expected observed mean has already been built
    def draw_from_mean(self, mean_vals, rng=None, hyper=None):
        rng_use = np.random if rng is None else rng
        latent_mean = self.latent_mean_from_observed_mean(mean_vals, hyper)
        latent_draws = rng_use.normal(latent_mean, self.observation_sd(hyper))
        return np.clip(latent_draws, self.lower_limit, self.upper_limit)

    # Provide the default latent intercept initialiser
    def intercept(self, response_vals):
        return self.default_intercept(response_vals)

    # Provide likelihood-consistent bounds for prior heuristics
    def bounds(self, response_vals):
        return self.prior_lower(response_vals), self.prior_upper(response_vals)

    # Precompute response-only values for pointwise predictive evaluation
    def pointwise_consts(self, response_val, hyper=None):
        return self.precompute(response_val, hyper)

    # Keep posterior predictive values on the observed proportion scale
    def ppc_transform(self, values):
        return self.to_numpy(values)
