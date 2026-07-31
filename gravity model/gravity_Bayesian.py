# -*- coding: utf-8 -*-
"""

Estimates Bayesian foreign-artist gravity models from artist_panel_data.csv and
saves posterior coefficient results to gravity_Bayesian_results.csv.

The script uses artist-level panel rows, restricts the model to foreign artists
and keeps raw artist streams as the dependent variable. Distance is represented
as log distance, language match and production centrism enter as gravity
variables, year is included as a fixed effect and artist is used as
the random effect.

The Bayesian model uses the copied INLA solver with a lognormal likelihood for
positive artist stream volumes. The saved results include posterior means, posterior standard
deviations, credible intervals, baseline artist streams, transformed stream
effects and posterior direction probabilities for the hypothesis variables.

The fitted INLA states for all five specifications are loaded from or saved to
cached models/gravity_model_cache.pkl. The coefficient table is saved to
gravity_Bayesian_results.csv.

When the proprietary input CSV is absent, the repository version loads the
supplied fitted cache and prints the reported results without refitting.

"""
import time
import gc
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats

repository_path = Path(__file__).resolve().parents[1]
solver_path = repository_path / "Bayesian solver and likelihoods"
if str(solver_path) not in sys.path:
    sys.path.insert(0, str(solver_path))

from GLMM_rand import GLMM
from INLA_solver import inlaSolver
from logNormal import LogNormalLikelihood
from prior_distribution import GaussianPriorDistribution


def load_cached_results(cache_path, result_paths):
    with cache_path.open("rb") as cache_file:
        cached_state = pickle.load(cache_file)

    print(f"Loaded fitted model cache: {cache_path}")
    for result_path in result_paths:
        result_table = pd.read_csv(result_path)
        print(f"\nReported results: {result_path}")
        print(result_table.to_string(index=False))

    return cached_state

# build the fixed-effect prior precision vector
def prior_vector(fixed_cols, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd):

    # convert the fitted column names into a stable index
    fixed_cols = pd.Index(fixed_cols)
    precision_vals = np.zeros(len(fixed_cols), dtype=float)

    # assign one prior precision to each gravity variable
    precision_vals[fixed_cols == "log_distance"] = 1.0 / (distance_prior_sd ** 2)
    precision_vals[fixed_cols == "origin_obs_language"] = 1.0 / (language_prior_sd ** 2)
    precision_vals[fixed_cols == "production_centrism"] = 1.0 / (centrism_prior_sd ** 2)
    precision_vals[fixed_cols.str.startswith("year_")] = 1.0 / (year_prior_sd ** 2)

    return precision_vals

# build the fixed-effect prior mean vector
def prior_mean_vector(fixed_cols, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean):

    # convert the fitted column names into a stable index
    fixed_cols = pd.Index(fixed_cols)
    mean_vals = np.zeros(len(fixed_cols), dtype=float)

    # assign one prior mean to each gravity variable
    mean_vals[fixed_cols == "log_distance"] = distance_prior_mean
    mean_vals[fixed_cols == "origin_obs_language"] = language_prior_mean
    mean_vals[fixed_cols == "production_centrism"] = centrism_prior_mean
    mean_vals[fixed_cols.str.startswith("year_")] = year_prior_mean

    return mean_vals

# load artist-panel data for the gravity models
def load_data(input_path):

    # read the artist-panel fields used directly in the model
    use_columns = ["artist", "observation year", "artist streams", "artist same country", "obs-origin cap distance", "origin-obs language", "production centrism"]
    panel_data = pd.read_csv(input_path, usecols=use_columns, encoding="utf-8-sig", low_memory=False)
    print(f"Panel rows loaded: {len(panel_data)}")

    # rename fields so the model formula is easier to read
    panel_data = panel_data.rename(columns={"observation year": "year", "artist streams": "artist_streams", "artist same country": "artist_same_country", "obs-origin cap distance": "distance", "origin-obs language": "origin_obs_language", "production centrism": "production_centrism"})

    # convert model variables to numeric values
    panel_data["artist_streams"] = pd.to_numeric(panel_data["artist_streams"])
    panel_data["year"] = pd.to_numeric(panel_data["year"])
    panel_data["artist_same_country"] = pd.to_numeric(panel_data["artist_same_country"])
    panel_data["distance"] = pd.to_numeric(panel_data["distance"])
    panel_data["origin_obs_language"] = pd.to_numeric(panel_data["origin_obs_language"])
    panel_data["production_centrism"] = pd.to_numeric(panel_data["production_centrism"])

    # strip text fields before creating random-effect identifiers
    panel_data["artist"] = panel_data["artist"].astype("string").str.strip().astype("category")

    # create the logged distance term used by the gravity model
    panel_data["log_distance"] = np.log(panel_data["distance"])
    panel_data = panel_data.loc[panel_data["artist_same_country"] == 0].copy()
    panel_data = panel_data.loc[panel_data["artist_streams"] > 0].copy()
    print(f"Total artist streams loaded: {int(panel_data['artist_streams'].sum())}")

    return panel_data

# prepare one model dataset with only its required fields present
def model_data(panel_data, variables, start_year):

    # keep 2019 unless the specification needs lagged production centrism
    if start_year is None:
        row_mask = pd.Series(True, index=panel_data.index)
    else:
        row_mask = panel_data["year"] >= start_year
    model_rows = panel_data.index[row_mask]

    # ignore rows with missing values in the current model parameters
    key_columns = ["artist_streams", "artist", "year"] + variables
    model_data = panel_data.loc[model_rows, key_columns].dropna(subset=key_columns).copy()
    start_rows = len(model_rows)
    dropped_rows = start_rows - len(model_data)

    return model_data, dropped_rows

# prepare the fixed-effect matrix for the INLA solver
def fixed_data(data, variables):

    # keep the gravity variables and add year dummy fixed effects
    fixed_effects = data[variables].copy()
    fixed_effects = fixed_effects.astype(float)
    year_effects = pd.get_dummies(data["year"].astype("category"), prefix="year", drop_first=True, dtype=float)
    fixed_effects = pd.concat([fixed_effects, year_effects], axis=1)

    return fixed_effects

# fit one Bayesian gravity model with the copied INLA solver
def fit_inla(fixed_effects, response, random_effects, model_name, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd, intercept_prior_mean, intercept_precision_prior, artist_shape, artist_rate, artist_start, likelihood_variance):

    # instantiate the copied model, likelihood and prior classes
    fixed_precision_prior = prior_vector(fixed_effects.columns, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd)
    fixed_mean_prior = prior_mean_vector(fixed_effects.columns, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean)
    linear_model = GLMM(gamma_shape=artist_shape, gamma_rate=artist_rate, tau_start=artist_start)
    likelihood_model = LogNormalLikelihood(variance=likelihood_variance)
    prior = GaussianPriorDistribution(fixed_precision_prior)

    # pass the gravity data into the local INLA solver
    gravity_model = inlaSolver(linear_model, likelihood_model, prior, intercept_precision_prior, fixed_precision_prior, fixed_effects, response, random_effects, intercept_prior_mean=intercept_prior_mean, fixed_prior_mean=fixed_mean_prior)
    gravity_model.model_cache_dir = str(cache_path.parent)
    gravity_model.model_cache_path = str(cache_path)
    gravity_model.model_cache_key = model_name

    # load this specification or run INLA and retain it in the shared gravity cache
    if not gravity_model.load_inla_cache():
        posterior_state = gravity_model.inla(gravity_model.fixed_vals, gravity_model.response_vals, gravity_model.rand_vals)
        gravity_model.store_inla_state(*posterior_state)
        gravity_model.save_inla_cache()

    # return fixed-effect and hyperparameter summaries from the fitted posterior
    fixed_results = gravity_model.fixed_results(gravity_model.fixed_vals, gravity_model.posterior_intermean, gravity_model.posterior_intervar, gravity_model.posterior_fixedmeans, gravity_model.posterior_fixedvars)
    precision_results = gravity_model.prec_results(gravity_model.tau_candidates, gravity_model.tau_weights)
    gravity_model.posterior()

    return fixed_results, precision_results

# convert log-scale coefficients into stream changes
def add_effects(results, baseline_mean, baseline_total):

    # store the average and total artist streams from the model rows
    results["baseline_total_artist_streams"] = baseline_total
    results["baseline_mean_artist_streams"] = baseline_mean
    results["effect_basis"] = "coefficient unit change"
    results["relative_change_in_artist_streams_%"] = np.exp(results["posterior_mean"]) - 1
    results["relative_change_lower_%"] = np.exp(results["credible_lower"]) - 1
    results["relative_change_upper_%"] = np.exp(results["credible_upper"]) - 1

    # language match is a binary comparison
    language_mask = results["coefficient"] == "origin_obs_language"
    results.loc[language_mask, "effect_basis"] = "vs no language match"

    # use a distance-doubling effect for the logged distance coefficient
    distance_mask = results["coefficient"] == "log_distance"
    results.loc[distance_mask, "effect_basis"] = "doubling distance"
    results.loc[distance_mask, "relative_change_in_artist_streams_%"] = np.exp(results.loc[distance_mask, "posterior_mean"] * np.log(2)) - 1
    results.loc[distance_mask, "relative_change_lower_%"] = np.exp(results.loc[distance_mask, "credible_lower"] * np.log(2)) - 1
    results.loc[distance_mask, "relative_change_upper_%"] = np.exp(results.loc[distance_mask, "credible_upper"] * np.log(2)) - 1

    # use a 1% increase for the production-centrism proportion
    centrism_mask = results["coefficient"] == "production_centrism"
    results.loc[centrism_mask, "effect_basis"] = "1% increase"
    results.loc[centrism_mask, "relative_change_in_artist_streams_%"] = np.exp(results.loc[centrism_mask, "posterior_mean"] * 0.01) - 1
    results.loc[centrism_mask, "relative_change_lower_%"] = np.exp(results.loc[centrism_mask, "credible_lower"] * 0.01) - 1
    results.loc[centrism_mask, "relative_change_upper_%"] = np.exp(results.loc[centrism_mask, "credible_upper"] * 0.01) - 1

    # probability of direction is the larger posterior mass on either side of zero
    posterior_negative_probability = scipy.stats.norm.cdf(0.0, loc=results["posterior_mean"], scale=results["posterior_sd"])
    posterior_positive_probability = 1.0 - posterior_negative_probability
    results["posterior_direction_probability"] = np.maximum(posterior_negative_probability, posterior_positive_probability)

    # express the relative effect as an artist-stream change at the model baseline
    results["change_in_artist_streams_at_baseline"] = baseline_mean * results["relative_change_in_artist_streams_%"]

    return results

# estimate one artist-panel gravity specification
def estimate_model(panel_data, model_name, variables, start_year, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd, intercept_prior_mean, intercept_precision_prior, artist_shape, artist_rate, artist_start, likelihood_variance):

    # prepare model rows using only the required variables for this specification
    data, dropped_rows = model_data(panel_data, variables, start_year)
    print(f"{model_name} rows used: {len(data)}")
    print(f"{model_name} rows dropped for missing key parameters: {dropped_rows}")

    # estimate positive artist streams with a lognormal likelihood
    baseline_mean = data["artist_streams"].mean()
    baseline_total = int(data["artist_streams"].sum())
    fixed_effects = fixed_data(data, variables)
    response = data["artist_streams"]
    random_effects = data["artist"]
    fixed_results, precision_results = fit_inla(fixed_effects, response, random_effects, model_name, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd, intercept_prior_mean, intercept_precision_prior, artist_shape, artist_rate, artist_start, likelihood_variance)
    print(model_name)
    print(fixed_results.loc[variables].to_string(float_format=lambda value: f"{value:.6f}"))

    # add model labels and row counts to the coefficient table
    results = fixed_results.loc[variables].reset_index()
    results = results.rename(columns={"index": "coefficient", "means": "posterior_mean", "std.devs": "posterior_sd", "0.025 quant": "credible_lower", "0.975 quant": "credible_upper"})
    results.insert(0, "model", model_name)
    results.insert(1, "rows_used", len(data))
    results.insert(2, "rows_dropped", dropped_rows)
    results = add_effects(results, baseline_mean, baseline_total)

    return results

# save all estimated coefficient tables to one csv
def save_results(results, output_path):

    # combine sequential model results into one output file
    results_data = pd.concat(results, ignore_index=True)
    variable_labels = {
        "log_distance": "Log distance",
        "origin_obs_language": "Language match",
        "production_centrism": "Production centrism",
    }
    output_data = pd.DataFrame({
        "Variable": results_data["coefficient"].replace(variable_labels),
        "Est.": results_data["posterior_mean"],
        "Error": results_data["posterior_sd"],
        "CI": results_data.apply(lambda row: f"[{row['credible_lower']:.3f}, {row['credible_upper']:.3f}]", axis=1),
        "Pd": results_data["posterior_direction_probability"],
        "Effect": results_data["effect_basis"],
        "Relative Change %": results_data.apply(lambda row: f"{row['relative_change_in_artist_streams_%']:.3f} [{row['relative_change_lower_%']:.3f}, {row['relative_change_upper_%']:.3f}]", axis=1),
    })
    output_data.to_csv(output_path, index=False)
    print(f"Saved results to: {output_path}")

    return output_data

# estimate the sequential artist-panel gravity models
def run_model(input_path, output_path, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd, intercept_prior_mean, intercept_precision_prior, artist_shape, artist_rate, artist_start, likelihood_variance):

    # start the script timer before loading and modelling
    start_time = time.time()

    # load the artist-level panel used by each specification
    panel_data = load_data(input_path)
    model_results = []

    # individual gravity models
    model_results.append(estimate_model(panel_data, "distance", ["log_distance"], None, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd, intercept_prior_mean, intercept_precision_prior, artist_shape, artist_rate, artist_start, likelihood_variance))
    model_results.append(estimate_model(panel_data, "language", ["origin_obs_language"], None, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd, intercept_prior_mean, intercept_precision_prior, artist_shape, artist_rate, artist_start, likelihood_variance))
    model_results.append(estimate_model(panel_data, "production centrism", ["production_centrism"], 2020, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd, intercept_prior_mean, intercept_precision_prior, artist_shape, artist_rate, artist_start, likelihood_variance))

    # sequential gravity model
    model_results.append(estimate_model(panel_data, "distance and language", ["log_distance", "origin_obs_language"], None, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd, intercept_prior_mean, intercept_precision_prior, artist_shape, artist_rate, artist_start, likelihood_variance))

    # combined gravity model (from 2020 onward)
    model_results.append(estimate_model(panel_data, "all variables", ["log_distance", "origin_obs_language", "production_centrism"], 2020, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd, intercept_prior_mean, intercept_precision_prior, artist_shape, artist_rate, artist_start, likelihood_variance))

    # save the results
    print("Saving model results")
    save_results(model_results, output_path)

    # print total running time in minutes and seconds
    elapsed_time = time.time() - start_time
    elapsed_minutes = int(elapsed_time // 60)
    elapsed_seconds = int(elapsed_time % 60)
    print(f"Total run time: {elapsed_minutes} minutes {elapsed_seconds} seconds")

    return model_results

# source paths for the artist-panel gravity test
input_path = Path(__file__).resolve().parents[1] / "artist_panel_data.csv"
model_path = Path(__file__).resolve().parent
output_path = model_path / "gravity_Bayesian_results.csv"
cache_path = Path(__file__).resolve().parents[1] / "cached models" / "gravity_model_cache.pkl"

# informative coefficient priors on the log-link scale
distance_prior_mean = -0.2995
distance_prior_sd = 0.0147
language_prior_mean = 0.9199
language_prior_sd = 0.0295
centrism_prior_mean = 2.2900
centrism_prior_sd = 0.8350  
year_prior_mean = 0.0
year_prior_sd = 1.0

# intercept prior on the log stream scale
intercept_prior_mean = 14
intercept_precision_prior = 0.5

# artist random-effect precision prior
artist_shape = 1.0
artist_rate = 0.00005
artist_start = np.exp(4.0)

# fixed lognormal likelihood variance on the log stream scale
likelihood_prior_sd = 1.8
likelihood_variance = likelihood_prior_sd ** 2

# run the full models when proprietary rows are available, otherwise inspect the supplied fitted states
def main():
    if input_path.is_file():
        run_model(input_path, output_path, distance_prior_mean, language_prior_mean, centrism_prior_mean, year_prior_mean, distance_prior_sd, language_prior_sd, centrism_prior_sd, year_prior_sd, intercept_prior_mean, intercept_precision_prior, artist_shape, artist_rate, artist_start, likelihood_variance)
    else:
        load_cached_results(
            cache_path,
            [output_path],
        )


if __name__ == "__main__":
    main()
