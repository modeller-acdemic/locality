# -*- coding: utf-8 -*-
"""
Defines the Gaussian prior distribution used by the INLA model coefficients.

The class evaluates the log prior density for scalar and vector precision
values, so model scripts can pass one prior precision for each fixed-effect
column while using the same solver interface.
"""
import numpy as np

# gaussian prior distribution for latent model parameters
class GaussianPriorDistribution:

    # store the fixed-effect prior precision
    def __init__(self, fixed_precision_prior):

        # convert the supplied precision to a numpy array
        self.fixed_precision_prior = np.asarray(fixed_precision_prior, dtype=float)
        return

    # align scalar or vector precision with the supplied values
    def precision_array(self, values, precision):

        # use the stored fixed precision when none was supplied
        precision_use = self.fixed_precision_prior if precision is None else precision
        precision_vals = np.asarray(precision_use, dtype=float)

        # broadcast scalar precision across vector inputs
        if precision_vals.shape == ():
            precision_vals = np.full(values.shape, float(precision_vals))

        return precision_vals

    # evaluate the zero-centred normal log prior
    def log_prior(self, intercept, values, fixed_vals=None, precision=None):

        # convert supplied values and precision to numpy arrays
        values_np = np.asarray(intercept, dtype=float)
        precision_np = self.precision_array(values_np, precision)

        # keep only coefficients with proper normal priors
        proper_mask = precision_np > 0.0

        # return a constant when every supplied precision is flat
        if not np.any(proper_mask):
            return 0.0

        # compute the quadratic term under the zero-centred normal prior
        quad = np.sum(precision_np[proper_mask] * np.square(values_np[proper_mask]))

        # compute the normalising term for the retained coefficients
        norm = 0.5 * np.sum(np.log(precision_np[proper_mask])) - (0.5 * np.sum(proper_mask) * np.log(2.0 * np.pi))

        # return the summed log prior density
        prior = norm - (0.5 * quad)
        return float(prior)
