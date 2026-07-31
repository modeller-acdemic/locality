# -*- coding: utf-8 -*-
"""
Lognormal likelihood for positive stream-volume outcomes.

The response is supplied on the original stream scale and must be positive.
The latent predictor represents the expected value of log(response), so model
coefficients remain on the log stream scale and can be interpreted as
multiplicative changes in stream volume.

The likelihood evaluates log(response) as Gaussian and includes the lognormal
Jacobian term in the likelihood. Predictive draws are returned on the original
positive stream scale.
"""

import numpy as np
import scipy


class LogNormalLikelihood:

    # Initialise a lognormal likelihood for positive responses
    def __init__(self, variance=None, obs_prec_shape=1.0, obs_prec_rate=0.00005):
        self.fixed_variance = None if variance is None else float(variance)
        self.fixed_obs_tau = None if variance is None else float(1.0 / variance)
        self.obs_prec_shape = float(obs_prec_shape)
        self.obs_prec_rate = float(obs_prec_rate)
        self.last_hyper = None
        if variance is not None:
            self.last_hyper = float(self.fixed_obs_tau)
        return

    # Return the initial log-scale likelihood precision
    def hyper_init(self, response_vals):
        if self.fixed_obs_tau is not None:
            self.last_hyper = float(self.fixed_obs_tau)
            return self.last_hyper
        response_log = self.log_response(response_vals)
        response_var = float(np.var(response_log, ddof=1))
        response_var = max(response_var, np.finfo(float).tiny)
        self.last_hyper = float(1.0 / response_var)
        return self.last_hyper

    # Update the log-scale likelihood precision at the current linear predictor
    def hyper_update(self, response_vals, linear_pred, hyper=None):
        if self.fixed_obs_tau is not None:
            self.last_hyper = float(self.fixed_obs_tau)
            return self.last_hyper
        response_log = self.log_response(response_vals)
        linpred_np = self.to_numpy(linear_pred)
        residual = response_log - linpred_np
        rss = float(np.dot(residual, residual))
        post_shape = self.obs_prec_shape + (0.5 * response_log.size)
        post_rate = self.obs_prec_rate + (0.5 * rss)
        obs_tau = (post_shape - 1.0) / post_rate
        obs_tau = max(obs_tau, np.finfo(float).tiny)
        self.last_hyper = float(obs_tau)
        return self.last_hyper

    # Return whether the likelihood precision changes with the latent values
    def hyper_dynamic(self):
        return self.fixed_obs_tau is None

    # Return the log prior contribution of the likelihood precision
    def hyper_logprior(self, hyper):
        if self.fixed_obs_tau is not None:
            return 0.0
        obs_tau = self.last_hyper if hyper is None else float(hyper)
        return float((self.obs_prec_shape - 1.0) * np.log(obs_tau) - (self.obs_prec_rate * obs_tau))

    # Compute a likelihood-consistent default intercept from log(response)
    def default_intercept(self, response_vals):
        response_log = self.log_response(response_vals)
        inter_val = np.mean(response_log)
        return float(inter_val)

    # Compute a lower prior heuristic on the log-response scale
    def prior_lower(self, response_vals):
        response_log = self.log_response(response_vals)
        bound = np.percentile(response_log, 1)
        return float(bound)

    # Compute an upper prior heuristic on the log-response scale
    def prior_upper(self, response_vals):
        response_log = self.log_response(response_vals)
        bound = np.percentile(response_log, 99)
        return float(bound)

    # Convert inputs into numpy arrays using the array interface
    def to_numpy(self, values):
        return np.asarray(values)

    # Return log(response) after checking positive support
    def log_response(self, values):
        values_np = self.to_numpy(values)
        if np.any(values_np <= 0.0):
            raise ValueError("LogNormalLikelihood requires positive response values.")
        return np.log(values_np)

    # Leave the linear predictor unchanged on the log-response scale
    def cap_linpred(self, linear_pred):
        linpred_np = self.to_numpy(linear_pred)
        return linpred_np

    # Leave the linear predictor unchanged on the log-response scale
    def clip_linpred(self, linear_pred):
        linpred_np = self.to_numpy(linear_pred)
        return linpred_np

    # Precompute response-only constants for reuse in likelihood evaluation
    def precompute(self, response_vals, hyper=None):
        response_log = self.log_response(response_vals)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        log_norm = 0.5 * np.log(obs_tau) - 0.5 * np.log(2.0 * np.pi)
        log_fact = (-0.5 * np.square(response_log) * obs_tau) + log_norm - response_log
        cache = {"log_fact": log_fact, "log_fact_sum": float(np.sum(log_fact))}
        return cache

    # Convert the log-response location into the raw response mean
    def mean(self, linear_pred, hyper=None):
        linpred_np = self.clip_linpred(linear_pred)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        sigma2 = 1.0 / obs_tau
        mean_vals = np.exp(linpred_np + (0.5 * sigma2))
        return mean_vals

    # Compute per-observation log likelihood contributions
    def loglik(self, response_vals, linear_pred, cache=None, hyper=None):
        cache = self.precompute(response_vals, hyper) if cache is None else cache
        response_log = self.log_response(response_vals)
        linpred_np = self.cap_linpred(linear_pred)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        log_vals = (response_log * linpred_np * obs_tau) - (0.5 * np.square(linpred_np) * obs_tau) + cache["log_fact"]
        return log_vals

    # Compute the summed log likelihood across observations
    def logsum(self, response_vals, linear_pred, cache=None, hyper=None):
        cache = self.precompute(response_vals, hyper) if cache is None else cache
        linpred_np = self.cap_linpred(linear_pred)
        log_sum = self.logsum_from_mean(response_vals, linpred_np, None, cache, hyper)
        return log_sum

    # Compute the summed log likelihood when the linear predictor has already been built
    def logsum_from_mean(self, response_vals, linear_pred, mean_vals, cache=None, hyper=None):
        cache = self.precompute(response_vals, hyper) if cache is None else cache
        response_log = self.log_response(response_vals)
        linpred_np = self.to_numpy(linear_pred)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        log_sum = float(np.sum((response_log * linpred_np * obs_tau) - (0.5 * np.square(linpred_np) * obs_tau) + cache["log_fact"]))
        return log_sum

    # Compute the score with respect to the linear predictor
    def score(self, response_vals, linear_pred, hyper=None):
        response_log = self.log_response(response_vals)
        linpred_np = self.cap_linpred(linear_pred)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        score_vals = (response_log - linpred_np) * obs_tau
        return score_vals

    # Compute the curvature with respect to the linear predictor
    def curvature(self, response_vals, linear_pred, hyper=None):
        linpred_np = self.cap_linpred(linear_pred)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        curv_vals = -np.ones_like(linpred_np) * obs_tau
        return curv_vals

    # Compute the positive curvature weights used in precision construction
    def weight(self, response_vals, linear_pred, hyper=None):
        linpred_np = self.cap_linpred(linear_pred)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        weight_vals = np.ones_like(linpred_np) * obs_tau
        return weight_vals

    # Compute the pointwise log probability density at observed outcomes
    def logprob(self, response_vals, linear_pred, cache=None, hyper=None):
        log_vals = self.loglik(response_vals, linear_pred, cache, hyper)
        return log_vals

    # Compute the predictive CDF at observed outcomes
    def cdf(self, response_vals, linear_pred, hyper=None):
        response_log = self.log_response(response_vals)
        linpred_np = self.cap_linpred(linear_pred)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        cdf_vals = scipy.stats.norm.cdf(response_log, linpred_np, np.sqrt(1.0 / obs_tau))
        return cdf_vals

    # Compute CDF bounds used for PIT calculation
    def pitbounds(self, response_vals, linear_pred, hyper=None):
        cdf_vals = self.cdf(response_vals, linear_pred, hyper)
        return cdf_vals, cdf_vals

    # Draw positive outcomes conditional on the log-scale linear predictor
    def draw(self, linear_pred, rng=None, hyper=None):
        rng_use = np.random if rng is None else rng
        linpred_np = self.cap_linpred(linear_pred)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        draw_vals = rng_use.lognormal(mean=linpred_np, sigma=np.sqrt(1.0 / obs_tau))
        return draw_vals

    # Draw positive outcomes from supplied raw-scale means
    def draw_from_mean(self, mean_vals, rng=None, hyper=None):
        rng_use = np.random if rng is None else rng
        mean_np = self.to_numpy(mean_vals)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        sigma2 = 1.0 / obs_tau
        linpred_np = np.log(mean_np) - (0.5 * sigma2)
        draw_vals = rng_use.lognormal(mean=linpred_np, sigma=np.sqrt(sigma2))
        return draw_vals

    # Provide the default intercept initialiser on the log-response scale
    def intercept(self, response_vals):
        response_log = self.log_response(response_vals)
        return float(np.mean(response_log))

    # Provide likelihood-consistent bounds on the log-response scale
    def bounds(self, response_vals):
        response_log = self.log_response(response_vals)
        lower_log = float(np.percentile(response_log, 1))
        upper_log = float(np.percentile(response_log, 99))
        return lower_log, upper_log

    # Precompute response-only constants for pointwise predictive evaluation
    def pointwise_consts(self, response_val, hyper=None):
        response_log = self.log_response(response_val)
        obs_tau = self.last_hyper if hyper is None else hyper
        obs_tau = self.fixed_obs_tau if self.fixed_obs_tau is not None else obs_tau
        log_norm = 0.5 * np.log(obs_tau) - 0.5 * np.log(2.0 * np.pi)
        log_fact = (-0.5 * np.square(response_log) * obs_tau) + log_norm - response_log
        cache = {"log_fact": log_fact}
        return cache

    # Transform raw positive responses onto the log scale for predictive plots
    def ppc_transform(self, values):
        values_np = self.to_numpy(values)
        if np.any(values_np <= 0.0):
            raise ValueError("LogNormalLikelihood predictive values must be positive.")
        return np.log(values_np)
