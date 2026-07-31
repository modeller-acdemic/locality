# -*- coding: utf-8 -*-
"""
Random-coefficient GLMM for the INLA solver.

This cloned version supports a random intercept plus optional random slopes
that vary by group, with one precision hyperparameter for each random term.

@author: Chris
"""

import math
import numpy as np
import pandas as pd


class GLMM:

    # Set gamma hyperparameters and starting values for the term-specific precisions
    def __init__(self, gamma_shape=1.0, gamma_rate=0.00005, tau_start=math.exp(4.0)):
        self.gamma_shape_config = gamma_shape
        self.gamma_rate_config = gamma_rate
        self.tau_start_config = tau_start
        self.gamma_shape = None
        self.gamma_rate = None
        self.tau_start = None
        self.random_term_names = None
        self.group_cache = None
        return

    # Expand scalar, sequence or named precision settings into random-term order
    def term_values(self, values, term_names, setting_name):
        term_names = list(term_names)

        if isinstance(values, dict):
            missing_terms = [term_name for term_name in term_names if term_name not in values]
            if missing_terms:
                missing_text = ", ".join(missing_terms)
                raise ValueError(f"{setting_name} is missing random terms: {missing_text}")
            term_values = np.asarray([values[term_name] for term_name in term_names], dtype=float)
        else:
            term_values = np.asarray(values, dtype=float)
            if term_values.shape == ():
                term_values = np.full(len(term_names), float(term_values), dtype=float)
            else:
                term_values = term_values.reshape(-1)

        if term_values.size != len(term_names):
            raise ValueError(
                f"{setting_name} has {term_values.size} values but the model has {len(term_names)} random terms"
            )
        if np.any(~np.isfinite(term_values)) or np.any(term_values <= 0.0):
            raise ValueError(f"{setting_name} values must all be finite and greater than zero")

        return term_values

    # Resolve the configured hyperparameters once the random-term names are known
    def configure_random_terms(self, term_names):
        self.random_term_names = list(term_names)
        self.gamma_shape = self.term_values(self.gamma_shape_config, term_names, "gamma_shape")
        self.gamma_rate = self.term_values(self.gamma_rate_config, term_names, "gamma_rate")
        self.tau_start = self.term_values(self.tau_start_config, term_names, "tau_start")
        return

    # Coerce a supplied precision candidate into random-term order
    def tau_vector(self, tau, term_count=None):
        if term_count is None:
            if self.random_term_names is None:
                raise ValueError("The random-effect structure must be prepared before using precision values")
            term_names = self.random_term_names
        else:
            term_names = (
                self.random_term_names
                if self.random_term_names is not None and len(self.random_term_names) == int(term_count)
                else [f"term_{term_index}" for term_index in range(int(term_count))]
            )
        return self.term_values(tau, term_names, "tau")

    # Build the grouped random-effects structure used throughout the solver
    def prepare_random_structure(self, rand_vals):

        # accept a plain group-id vector for intercept-only models
        if isinstance(rand_vals, pd.Series) or (not hasattr(rand_vals, "columns")):
            group_series = pd.Series(rand_vals)
            slope_frame = pd.DataFrame(index=group_series.index)
        else:
            rand_frame = pd.DataFrame(rand_vals).copy()
            group_col = "group"
            if group_col not in rand_frame.columns:
                group_col = rand_frame.columns[0]
            group_series = pd.Series(rand_frame[group_col])
            slope_frame = rand_frame.drop(columns=[group_col])

        # map ids to consecutive integer codes in first-appearance order
        group_codes, group_levels = pd.factorize(group_series, sort=False)
        group_index = np.asarray(group_codes, dtype=int)
        group_count = int(np.max(group_index)) + 1 if group_index.size > 0 else 0

        # always include the random intercept column first
        slope_np = slope_frame.to_numpy(dtype=float) if slope_frame.shape[1] > 0 else np.empty((len(group_series), 0))
        rand_design = np.concatenate((np.ones((len(group_series), 1), dtype=float), slope_np), axis=1)
        term_names = ["Intercept"] + list(slope_frame.columns)
        term_count = int(rand_design.shape[1])

        # align the independent precision priors with the realised random-term order
        self.configure_random_terms(term_names)

        # cache the grouping layout for grouped reductions
        self.cache_reuse(group_index, group_count)

        rand_info = {
            "group_index": group_index,
            "group_count": group_count,
            "group_labels": list(group_levels),
            "design": np.asarray(rand_design, dtype=float),
            "term_names": term_names,
            "term_count": term_count,
        }
        return rand_info

    # Backwards-compatible helper for older callers that only pass group ids
    def prepare_groups(self, group_ids):
        rand_info = self.prepare_random_structure(group_ids)
        return rand_info["group_index"], rand_info["group_count"]

    # Return the random-effects contribution for each observation
    def random_offset(self, rand_effects, rand_info):
        rand_matrix = self.random_matrix(rand_effects, rand_info)
        group_index = rand_info["group_index"]
        rand_design = rand_info["design"]
        offset = np.sum(rand_matrix[group_index, :] * rand_design, axis=1)
        return offset

    # Return the starting values for the term-specific precisions
    def tau_initial(self):
        if self.tau_start is None:
            raise ValueError("The random-effect structure must be prepared before requesting precision starts")
        return self.tau_start.copy()

    # Return the joint log density of the independent gamma precision priors
    def tau_logprior(self, tau):
        tau_values = self.tau_vector(tau)
        return float(np.sum(
            ((self.gamma_shape - 1.0) * np.log(tau_values)) - (self.gamma_rate * tau_values)
        ))

    # Return the log density of the random coefficients under their term-specific precisions
    def rand_logprior(self, rand_effects, tau):
        rand_matrix = np.asarray(rand_effects, dtype=float)
        if rand_matrix.ndim == 1:
            term_count = len(self.random_term_names)
            rand_matrix = rand_matrix.reshape((-1, term_count))
        tau_values = self.tau_vector(tau, rand_matrix.shape[1])
        group_count = int(rand_matrix.shape[0])
        log_normalisation = 0.5 * group_count * np.sum(np.log(tau_values))
        quadratic = 0.5 * np.sum((rand_matrix * rand_matrix) * tau_values[None, :])
        return float(log_normalisation - quadratic)

    # Compute grouped score vectors and grouped weighted cross-products for the random block
    def group_summaries(self, weights_obs, score_obs, rand_info):
        weights_obs = np.asarray(weights_obs, dtype=float)
        score_obs = np.asarray(score_obs, dtype=float)
        group_index = np.asarray(rand_info["group_index"], dtype=int)
        group_count = int(rand_info["group_count"])
        rand_design = np.asarray(rand_info["design"], dtype=float)
        term_count = int(rand_info["term_count"])

        perm, starts = self.cache_reuse(group_index, group_count)
        stops = np.concatenate((starts[1:], [len(group_index)]))

        weights_sort = weights_obs[perm]
        score_sort = score_obs[perm]
        design_sort = rand_design[perm, :]

        weight_blocks = np.empty((group_count, term_count, term_count), dtype=float)
        score_sum = np.empty((group_count, term_count), dtype=float)

        for group_pos in range(group_count):
            start = int(starts[group_pos])
            stop = int(stops[group_pos])
            group_design = design_sort[start:stop, :]
            group_weights = weights_sort[start:stop]
            group_scores = score_sort[start:stop]
            weight_blocks[group_pos, :, :] = group_design.T @ (group_weights[:, None] * group_design)
            score_sum[group_pos, :] = group_design.T @ group_scores

        return weight_blocks, score_sum

    # Return the conditional precision blocks for the random coefficients
    def random_precision_blocks(self, weight_blocks, tau):
        weight_blocks = np.asarray(weight_blocks, dtype=float)
        term_count = int(weight_blocks.shape[1])
        tau_values = self.tau_vector(tau, term_count)
        return weight_blocks + np.diag(tau_values)[None, :, :]

    # Build the fixed-random cross-precision block for each group
    def cross_precision_terms(self, fixed_design, weights_obs, rand_info):
        fixed_design = np.asarray(fixed_design, dtype=float)
        weights_obs = np.asarray(weights_obs, dtype=float)
        group_index = np.asarray(rand_info["group_index"], dtype=int)
        group_count = int(rand_info["group_count"])
        rand_design = np.asarray(rand_info["design"], dtype=float)
        term_count = int(rand_info["term_count"])

        perm, starts = self.cache_reuse(group_index, group_count)
        stops = np.concatenate((starts[1:], [len(group_index)]))

        fixed_sort = fixed_design[perm, :]
        weights_sort = weights_obs[perm]
        rand_sort = rand_design[perm, :]

        fixed_count = int(fixed_design.shape[1])
        cross_terms = np.empty((group_count, fixed_count, term_count), dtype=float)

        for group_pos in range(group_count):
            start = int(starts[group_pos])
            stop = int(stops[group_pos])
            group_fixed = fixed_sort[start:stop, :]
            group_weights = weights_sort[start:stop]
            group_rand = rand_sort[start:stop, :]
            cross_terms[group_pos, :, :] = group_fixed.T @ (group_weights[:, None] * group_rand)

        return cross_terms

    # Return the score for the random coefficients under the conditional posterior
    def random_score(self, score_sum, rand_effects, tau, rand_info):
        rand_matrix = self.random_matrix(rand_effects, rand_info)
        tau_values = self.tau_vector(tau, rand_matrix.shape[1])
        return np.asarray(score_sum, dtype=float) - (rand_matrix * tau_values[None, :])

    # Return the number of random-effect coefficients in the latent field
    def random_structure_size(self, rand_info):
        return int(rand_info["group_count"]) * int(rand_info["term_count"])

    # Return readable labels for flattened random coefficients
    def random_labels(self, rand_info):
        labels = []
        for group_label in rand_info["group_labels"]:
            for term_name in rand_info["term_names"]:
                labels.append(f"{group_label}|{term_name}")
        return labels

    # Coerce the grouped random coefficients into a (groups x terms) matrix
    def random_matrix(self, rand_effects, rand_info):
        group_count = int(rand_info["group_count"])
        term_count = int(rand_info["term_count"])
        rand_array = np.asarray(rand_effects, dtype=float)
        return rand_array.reshape((group_count, term_count))

    # Flatten grouped random coefficients into one vector
    def random_flat(self, rand_effects):
        return np.asarray(rand_effects, dtype=float).reshape(-1)

    # Cache or reuse the indices used to sort observations by group id and identify group boundaries
    def cache_reuse(self, group_index, group_count):
        cache_key = (int(group_index.shape[0]), int(group_count))
        cache = self.group_cache

        if (cache is None) or (cache["key"] != cache_key):
            perm = np.argsort(group_index)
            group_sort = group_index[perm]
            starts = np.concatenate(([0], np.flatnonzero(np.diff(group_sort)) + 1)) if group_count > 0 else np.array([0])
            self.group_cache = {"key": cache_key, "perm": perm, "starts": starts}

        perm = self.group_cache["perm"]
        starts = self.group_cache["starts"]
        return perm, starts
