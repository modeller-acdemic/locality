# -*- coding: utf-8 -*-
"""
Estimate Bayesian linear locality models for H1 and H2 with country random
slopes and language composition included as a control.

H1: Across countries, the proportion of streams allocated to local music
generally increases over time.

H2: Locality varies by chart depth, with deeper charts showing weaker local
share than shallower charts.

The model aggregates observation-level chart rows into country-year-rank-window
summaries and uses the share of streams allocated to local music as the
dependent variable. Rank windows cover 100 positions, then the logged rank
window is used as the chart-depth predictor. The share of foreign streams in
a language used by the observation country controls for language composition.
Countries have random intercepts, random year slopes and random rank slopes.
Each random term has its own precision hyperparameter. A two limit censored
normal likelihood keeps fitted local stream proportions between zero and one.

The fitted INLA state is loaded from or saved to
cached models/linear_model_langcontrol_cache.pkl. The script also saves the
coefficient, fixed-effect and hyperparameter tables as csv files.

When the proprietary input CSV is absent, the repository version loads the
supplied fitted cache and prints the reported results without refitting.
"""
import importlib.util
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats

code_path = Path(__file__).resolve().parents[2]
solver_path = code_path / "Bayesian solver and likelihoods"
if str(solver_path) not in sys.path:
    sys.path.insert(0, str(solver_path))

from GLMM_rand_slopes import GLMM
from INLA_solver_rand_slopes import inlaSolver
from prior_distribution import GaussianPriorDistribution

# load the two limit censored normal likelihood from its filename
likelihood_path = solver_path / "two-limit-censored-normal.py"
likelihood_spec = importlib.util.spec_from_file_location("two_limit_censored_normal", likelihood_path)
likelihood_module = importlib.util.module_from_spec(likelihood_spec)
likelihood_spec.loader.exec_module(likelihood_module)
TwoLimitCensoredNormalLikelihood = likelihood_module.TwoLimitCensoredNormalLikelihood


def load_cached_results(cache_path, result_paths):
    with cache_path.open("rb") as cache_file:
        cached_state = pickle.load(cache_file)

    print(f"Loaded fitted model cache: {cache_path}")
    for result_path in result_paths:
        result_table = pd.read_csv(result_path)
        print(f"\nReported results: {result_path}")
        print(result_table.to_string(index=False))

    return cached_state


# build the fixed-effect prior mean and precision vectors
def prior_vectors(fixed_cols, year_prior_mean, rank_prior_mean, language_prior_mean, year_prior_sd, rank_prior_sd, language_prior_sd):

    # convert fitted column names into a stable index
    fixed_cols = pd.Index(fixed_cols)

    # store the prior settings by fitted coefficient name
    prior_means = {"year_change": year_prior_mean, "log_rank": rank_prior_mean, "foreign_language_share": language_prior_mean}
    prior_sds = {"year_change": year_prior_sd, "log_rank": rank_prior_sd, "foreign_language_share": language_prior_sd}

    # build vectors in the exact fixed-effect column order
    mean_vals = np.array([prior_means[column] for column in fixed_cols], dtype=float)
    precision_vals = np.array([1.0 / (prior_sds[column] ** 2) for column in fixed_cols], dtype=float)

    return mean_vals, precision_vals

# load observation-level data for the locality model
def load_data(input_path):

    # read only the observation-level fields required by H1 and H2
    use_columns = ["Streams", "obs country", "obs year", "Rank", "artist_same_country", "track_same_language"]
    data = pd.read_csv(input_path, usecols=use_columns, encoding="utf-8-sig", low_memory=False)
    print(f"Observation rows loaded: {len(data)}")

    # align observation column names with the model terms
    data = data.rename(columns={
        "Streams": "streams",
        "obs country": "country",
        "obs year": "year",
        "Rank": "rank",
        "artist_same_country": "local",
        "track_same_language": "language_match",
    })

    # strip the country identifier used for aggregation and random effects
    data["country"] = data["country"].astype("string").str.strip()

    # convert the response and predictors to numerical values
    data["streams"] = pd.to_numeric(data["streams"], errors="coerce")
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["rank"] = pd.to_numeric(data["rank"], errors="coerce")
    data["local"] = pd.to_numeric(data["local"], errors="coerce")
    data["language_match"] = pd.to_numeric(data["language_match"], errors="coerce")

    # retain rows with the fields needed for the aggregation
    model_columns = ["country", "streams", "year", "rank", "local", "language_match"]
    data = data.dropna(subset=model_columns).copy()

    # keep rows with usable stream and rank values
    data = data.loc[data["streams"] > 0].copy()
    data = data.loc[data["rank"] > 0].copy()
    data = data.loc[data["local"].isin([0, 1])].copy()
    data = data.loc[data["language_match"].isin([0, 1])].copy()

    # store the local indicator as a numerical multiplier
    data["local"] = data["local"].astype(float)
    data["language_match"] = data["language_match"].astype(float)

    return data

# aggregate observation rows to country-year-rank-window local stream shares
def aggregate_data(data, rank_window_size):

    # retain only countries observed in every year
    expected_years = pd.Index(np.sort(data["year"].unique()))
    country_year_counts = data.groupby("country")["year"].nunique()
    complete_countries = country_year_counts.loc[country_year_counts == len(expected_years)].index

    # calculate local streams before summing within country-year-rank windows
    data = data.loc[data["country"].isin(complete_countries)].copy()
    data["rank_window"] = np.ceil(data["rank"] / rank_window_size) * rank_window_size
    data["local_streams"] = data["streams"] * data["local"]
    data["foreign_streams"] = data["streams"] * (1.0 - data["local"])
    data["foreign_language_streams"] = data["foreign_streams"] * data["language_match"]
    data = data.groupby(["country", "year", "rank_window"], as_index=False).agg(total_streams=("streams", "sum"), local_streams=("local_streams", "sum"), foreign_streams=("foreign_streams", "sum"), foreign_language_streams=("foreign_language_streams", "sum"), observations=("streams", "size"))

    # calculate locality and language composition within each aggregated window
    data["local_share"] = data["local_streams"] / data["total_streams"]
    data["foreign_language_share"] = data["foreign_language_streams"] / data["foreign_streams"]
    data["year_change"] = data["year"] - data["year"].min()
    data["log_rank"] = np.log(data["rank_window"])

    # store country identifiers as categories for the random intercept
    data["country"] = data["country"].astype("category")

    print(f"Aggregated rows: {len(data)}")
    print(f"Countries: {data['country'].nunique()}")

    return data

# build the country random intercept and slope table
def random_effect_table(countries, fixed_effects):

    # give each country an intercept, a year slope and a rank slope
    return pd.DataFrame({
        "group": countries.to_numpy(),
        "year_change": fixed_effects["year_change"].to_numpy(),
        "log_rank": fixed_effects["log_rank"].to_numpy(),
    }, index=fixed_effects.index)

# fit the Bayesian locality model with the established random slope solver
def fit_inla(fixed_effects, response, random_effects, year_prior_mean, rank_prior_mean, language_prior_mean, year_prior_sd, rank_prior_sd, language_prior_sd, intercept_prior_sd, country_shape, country_rate, country_start, likelihood_variance):

    # build fixed-effect prior vectors in the exact fitted column order
    fixed_mean_prior, fixed_precision_prior = prior_vectors(fixed_effects.columns, year_prior_mean, rank_prior_mean, language_prior_mean, year_prior_sd, rank_prior_sd, language_prior_sd)

    # instantiate the country random coefficient model and censored normal likelihood
    linear_model = GLMM(gamma_shape=country_shape, gamma_rate=country_rate, tau_start=country_start)
    likelihood_model = TwoLimitCensoredNormalLikelihood(
        variance=likelihood_variance,
        lower_limit=0.0,
        upper_limit=1.0,
    )

    # define the intercept prior exactly as in the Gaussian prior predictive model
    likelihood_model.hyper_init(response)
    empirical_latent_mean = likelihood_model.default_intercept(response)
    average_fixed_contribution = float(np.mean(fixed_effects.to_numpy(dtype=float) @ fixed_mean_prior))
    intercept_prior_mean = empirical_latent_mean - average_fixed_contribution
    intercept_precision_prior = 1.0 / (intercept_prior_sd ** 2)

    # pass the model components and priors into the random slope INLA solver
    prior = GaussianPriorDistribution(fixed_precision_prior)
    locality_model = inlaSolver(linear_model, likelihood_model, prior, intercept_precision_prior, fixed_precision_prior, fixed_effects, response, random_effects, intercept_prior_mean=intercept_prior_mean, fixed_prior_mean=fixed_mean_prior)
    locality_model.output_dir = str(Path(__file__).resolve().parent)
    locality_model.model_cache_dir = str(cache_path.parent)
    locality_model.model_cache_path = str(cache_path)

    # load the fitted state or run INLA and save it before the posterior checks
    if not locality_model.load_inla_cache():
        posterior_state = locality_model.inla(locality_model.fixed_vals, locality_model.response_vals, locality_model.rand_vals)
        locality_model.store_inla_state(*posterior_state)
        locality_model.save_inla_cache()

    # run the required posterior predictive checks and PSIS-LOO calculation
    locality_model.posterior()

    # return fixed-effect and hyperparameter summaries
    fixed_results = locality_model.fixed_results(locality_model.fixed_vals, locality_model.posterior_intermean, locality_model.posterior_intervar, locality_model.posterior_fixedmeans, locality_model.posterior_fixedvars)
    precision_results = locality_model.prec_results(locality_model.tau_candidates, locality_model.tau_weights)

    return locality_model, fixed_results, precision_results

# posterior direction probability summary
def add_posterior_direction_probability(results):

    # calculate probability of direction from the normal posterior approximation
    posterior_negative_probability = scipy.stats.norm.cdf(0.0, loc=results["posterior_mean"], scale=results["posterior_sd"])
    posterior_positive_probability = 1.0 - posterior_negative_probability
    results["posterior_direction_probability"] = np.maximum(posterior_negative_probability, posterior_positive_probability)

    return results

# estimate H1 and H2 in one locality model
def estimate_model(data, year_prior_mean, rank_prior_mean, language_prior_mean, year_prior_sd, rank_prior_sd, language_prior_sd, intercept_prior_sd, country_shape, country_rate, country_start, likelihood_variance):

    # keep the fitted hypothesis terms in the output order
    variables = ["year_change", "log_rank", "foreign_language_share"]

    # build the design matrix and local stream proportion response for INLA
    fixed_effects = data[variables].astype(float).copy()
    response = data["local_share"].astype(float)
    random_effects = random_effect_table(data["country"], fixed_effects)

    # estimate the locality share model with country intercepts and slopes
    locality_model, fixed_results, precision_results = fit_inla(fixed_effects, response, random_effects, year_prior_mean, rank_prior_mean, language_prior_mean, year_prior_sd, rank_prior_sd, language_prior_sd, intercept_prior_sd, country_shape, country_rate, country_start, likelihood_variance)

    # keep only the hypothesis terms in the compact results table
    results = fixed_results.loc[variables].reset_index()
    results = results.rename(columns={"index": "coefficient", "means": "posterior_mean", "std.devs": "posterior_sd", "0.025 quant": "credible_lower", "0.975 quant": "credible_upper"})

    # add row counts and posterior direction probability
    results.insert(0, "model", "locality")
    results.insert(1, "rows_used", len(data))
    results = add_posterior_direction_probability(results)

    return locality_model, fixed_results, precision_results, results

# save the coefficient summary used for H1 and H2
def save_results(results, output_path):

    # map internal coefficient names to table labels
    variable_labels = {
        "year_change": "Year",
        "log_rank": "Log rank",
        "foreign_language_share": "Foreign language match",
    }
    effect_labels = {
        "year_change": "change from 2019 to 2025",
        "log_rank": "rank 100 to 10,000",
        "foreign_language_share": "10% increase",
    }
    effect_multipliers = {
        "year_change": 6.0,
        "log_rank": np.log(10000.0 / 100.0),
        "foreign_language_share": 0.1,
    }

    # transform each coefficient and interval to its stated effect
    effect_multiplier = results["coefficient"].map(effect_multipliers)
    relative_change = 100.0 * results["posterior_mean"] * effect_multiplier
    relative_change_lower = 100.0 * results["credible_lower"] * effect_multiplier
    relative_change_upper = 100.0 * results["credible_upper"] * effect_multiplier

    # build the compact coefficient table used for reporting
    output_data = pd.DataFrame({
        "Variable": results["coefficient"].replace(variable_labels),
        "Est.": results["posterior_mean"],
        "Error": results["posterior_sd"],
        "CI": results.apply(lambda row: f"[{row['credible_lower']:.3f}, {row['credible_upper']:.3f}]", axis=1),
        "Pd": results["posterior_direction_probability"],
        "Effect": results["coefficient"].map(effect_labels),
        "Relative Change %": [
            f"{estimate:.3f}% [{lower:.3f}%, {upper:.3f}%]"
            for estimate, lower, upper in zip(relative_change, relative_change_lower, relative_change_upper)
        ],
    })

    # save the model summary table to csv
    output_data.to_csv(output_path, index=False)
    print(f"Saved results to: {output_path}")

    return output_data

# run the locality model
def run_model(input_path, output_path, fixed_effects_path, hyperparameter_path, rank_window_size, year_prior_mean, rank_prior_mean, language_prior_mean, year_prior_sd, rank_prior_sd, language_prior_sd, intercept_prior_sd, country_shape, country_rate, country_start, likelihood_variance):

    # start the timer before loading and fitting
    start_time = time.time()
    data = load_data(input_path)

    # aggregate observations into country-year-rank-window summaries
    data = aggregate_data(data, rank_window_size)

    # estimate the model and keep full solver summaries
    locality_model, fixed_results, precision_results, results = estimate_model(data, year_prior_mean, rank_prior_mean, language_prior_mean, year_prior_sd, rank_prior_sd, language_prior_sd, intercept_prior_sd, country_shape, country_rate, country_start, likelihood_variance)

    # print the fixed-effect posterior table for immediate inspection
    print("Fixed effects table:")
    print(fixed_results.to_string())

    # save full fixed-effect and hyperparameter outputs
    fixed_results.to_csv(fixed_effects_path)
    precision_results.to_csv(hyperparameter_path)
    save_results(results, output_path)

    # print the script running time
    elapsed_time = time.time() - start_time
    elapsed_minutes = int(elapsed_time // 60)
    elapsed_seconds = int(elapsed_time % 60)
    print(f"Total run time: {elapsed_minutes} minutes {elapsed_seconds} seconds")

    return results

# source and output paths
model_path = Path(__file__).resolve().parent
input_path = code_path / "obs_data.csv"
output_path = model_path / "linear_model_control_rand_slopes_results.csv"
fixed_effects_path = model_path / "linear_model_control_rand_slopes_fixed_effects.csv"
hyperparameter_path = model_path / "linear_model_control_rand_slopes_hyperparameters.csv"
cache_path = code_path / "cached models" / "linear_model_langcontrol_cache.pkl"

# aggregation settings
rank_window_size = 100

# fixed-effect prior settings
year_prior_mean = 0.0163
year_prior_sd = 0.090667
rank_prior_mean = -0.00978333
rank_prior_sd = 0.000772500
language_prior_mean = 0.0
language_prior_sd = 0.1

# other prior settings
intercept_prior_sd = 0.043774927358332
country_shape_base = 3.96590882297924
country_rate_base = 0.109564350841323
likelihood_prior_sd = 0.00262825968693475
likelihood_variance = likelihood_prior_sd ** 2
country_start_base = np.exp(4)

# use independent, scale-aware precisions for the country intercept, year slope and rank slope
random_term_spans = {
    "Intercept": 1.0,
    "year_change": 6.0,
    "log_rank": np.log(10000.0 / rank_window_size),
}
country_shape = {
    term_name: country_shape_base
    for term_name in random_term_spans
}
country_rate = {
    term_name: country_rate_base / (term_span ** 2)
    for term_name, term_span in random_term_spans.items()
}
country_start = {
    term_name: country_start_base * (term_span ** 2)
    for term_name, term_span in random_term_spans.items()
}

def main():
    if input_path.is_file():
        run_model(input_path, output_path, fixed_effects_path, hyperparameter_path, rank_window_size, year_prior_mean, rank_prior_mean, language_prior_mean, year_prior_sd, rank_prior_sd, language_prior_sd, intercept_prior_sd, country_shape, country_rate, country_start, likelihood_variance)
    else:
        load_cached_results(
            cache_path,
            [output_path, fixed_effects_path, hyperparameter_path],
        )


if __name__ == "__main__":
    main()
