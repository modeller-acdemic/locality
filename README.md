# Locality of Music

This repository contains the modelling code, reported model outputs and fitted model caches for the locality of music project. The underlying chart and artist-panel data are proprietary and are therefore not included.

## Linear models

The linear models examine how the proportion of streams allocated to local music changes over time and across chart depth. Observation-level chart data are aggregated into country-year-rank-window summaries. The models include country random intercepts, random year slopes and random rank slopes.

### `linear model/straight linear/linear_model_rand_slopes.py`

Defines and runs the main linear model. The dependent variable is the proportion of streams allocated to local artists, and the fixed effects are year and logged chart rank. A two-limit censored normal likelihood keeps the fitted proportions between zero and one.

### `linear model/straight linear/linear_limited.py`

Fits the straight linear model after restricting the data to the top 1,000 chart positions. This provides the chart-depth robustness result reported alongside the main model.

### `linear model/linear plus control/linear_model_control_rand_slopes.py`

Fits the main linear model with foreign-language share included as a control. This measures the share of foreign streams attributed to music in a language used by the observation country.

### `Bayesian solver and likelihoods/GLMM_rand_slopes.py`

Defines the country random intercepts, random year slopes and random rank slopes, together with their separate precision priors.

### `Bayesian solver and likelihoods/INLA_solver_rand_slopes.py`

Implements the custom integrated nested Laplace approximation (INLA) solver used by the linear models.

### `Bayesian solver and likelihoods/two-limit-censored-normal.py`

Defines the bounded likelihood used for the local-stream proportion.

### `linear model/straight linear/linear_model_rand_slopes_results.csv`

Contains the headline year and chart-rank estimates from the main straight linear model, including their credible intervals, probabilities of direction and reported relative changes.

### `linear model/straight linear/linear_model_rand_slopes_fixed_effects.csv`

Contains the intercept, year and logged chart-rank posterior summaries from the main straight linear model.

### `linear model/straight linear/linear_model_rand_slopes_hyperparameters.csv`

Contains the country random-intercept, random-year-slope and random-rank-slope precision estimates from the main straight linear model.

### `linear model/straight linear/linear_model_top_1000_results.csv`

Contains the headline year and chart-rank estimates from the straight linear model restricted to the top 1,000 chart positions.

### `linear model/straight linear/linear_model_top_1000_fixed_effects.csv`

Contains the intercept, year and logged chart-rank posterior summaries from the top-1,000 model.

### `linear model/straight linear/linear_model_top_1000_hyperparameters.csv`

Contains the three country random-effect precision estimates from the top-1,000 model.

### `linear model/linear plus control/linear_model_control_rand_slopes_results.csv`

Contains the headline year, chart-rank and foreign-language-share estimates from the linear model with the language control.

### `linear model/linear plus control/linear_model_control_rand_slopes_fixed_effects.csv`

Contains the intercept and complete fixed-effect posterior summaries from the linear model with the language control.

### `linear model/linear plus control/linear_model_control_rand_slopes_hyperparameters.csv`

Contains the three country random-effect precision estimates from the linear model with the language control.

### `cached models/linear_model_cache.pkl`

Contains the fitted posterior state for the main straight linear model.

### `cached models/linear_model_top_1000_cache.pkl`

Contains the fitted posterior state for the straight linear model restricted to the top 1,000 chart positions.

### `cached models/linear_model_langcontrol_cache.pkl`

Contains the fitted posterior state for the linear model with the language control.

## Gravity models

The gravity models examine how distance, language and production centrism shape streams received by foreign artists. Artist streams are the dependent variable, year is included as a fixed effect and artist is used as the random intercept.

### `gravity model/gravity_Bayesian.py`

Defines and runs separate models for distance, language and production centrism, followed by a distance-and-language model and a model containing all three variables. It uses a lognormal likelihood for positive artist stream volumes.

### `Bayesian solver and likelihoods/GLMM_rand.py`

Defines the artist random intercept and its precision prior.

### `Bayesian solver and likelihoods/INLA_solver.py`

Implements the custom INLA solver used by the gravity models.

### `Bayesian solver and likelihoods/logNormal.py`

Defines the lognormal likelihood used for artist stream volumes.

### `gravity model/gravity_Bayesian_results.csv`

Contains the posterior estimates and reported effects from the individual distance, language and production-centrism models.

### `cached models/gravity_model_cache.pkl`

Contains the fitted posterior states for the individual distance and language models. The production-centrism estimate is included in `gravity_Bayesian_results.csv`, but its cache and the two combined-model caches are not included at this stage.

## Shared model code

### `Bayesian solver and likelihoods/prior_distribution.py`

Defines the Gaussian fixed-effect prior used by the linear and gravity models.

## Additional documents

### `Additional Docs/prior sources.docx`

Summarises the published findings and transformations used to set the coefficient priors for the four hypotheses and the distance control.

### `Additional Docs/prior and posterior tests.docx`

Presents the prior and posterior predictive checks for the linear and gravity models, together with their figures and interpretation.
