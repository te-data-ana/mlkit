# Models and features

[MLkit](../../../README.md) | [Training](../training/README.md) |
[Evaluation](../evaluation/README.md)

MLkit builds `scikit-learn` classification and regression pipelines from a
use case feature builder, preprocessing, and an estimator. Use cases can
supply their own transformer or use the identity feature builder. Numeric
and categorical preprocessing is configured in the *experiment YAML*; the
use case schema defines the input contract.

Forecast models reuse regression estimators from this catalog through a
separate MLForecast factory. See the [forecasting guide](../../../docs/forecasting.md).

## Model catalog

The [catalog](catalog.py) defines estimators, defaults and `Optuna` search
spaces by alias and task. Select `model.model_alias` and optional
`model.model_params` in the [pipeline parameters](../../../pipeline/README.md).
An alias unsupported for the selected task is rejected:

| Alias | Classification | Regression |
| --- | --- | --- |
| `dummy` | Dummy classifier | Mean-baseline regressor |
| `nb` | Gaussian naive Bayes | — |
| `lr` | Logistic regression | — |
| `linreg` | — | Linear regression |
| `ridge`, `lasso`, `elasticnet` | — | Ridge, Lasso, and ElasticNet |
| `lda`, `qda` | Linear and quadratic discriminant analysis | — |
| `knn` | K-nearest neighbors | K-nearest neighbors |
| `lsvm` | Linear support-vector classifier | Linear support-vector regressor |
| `svm` | RBF support-vector classifier | RBF support-vector regressor |
| `dt` | Decision tree | Decision tree |
| `ada` | AdaBoost | AdaBoost |
| `et` | Extra Trees | Extra Trees |
| `rf` | Random forest | Random forest |
| `hgb` | Histogram gradient boosting | Histogram gradient boosting |
| `lgbm` | LightGBM classifier | LightGBM regressor |

`lsvm` and `svm` classifiers require sigmoid or isotonic calibration for
probability predictions. See
[training](../training/README.md#calibration-and-class-selection) for
calibration, cross-validation, and resource controls.

Each entry defines task-specific defaults and, where available, an `Optuna`
search space. Models use the final pipeline step `model`.
LightGBM early stopping is enabled by default during MLkit training; see
[training](../training/README.md#lightgbm-early-stopping) for configuration
and data-splitting behavior.

## Feature diagnostics

*Permutation importance* and `SHAP` explain transformed features, including
engineered and one-hot encoded columns. Optional *feature selection* uses
permutation importance on the `validation` cohort, then refits the selected
model. Treat importance as a heuristic: correlated features can mask one
another, and it is not evidence of causality. Keep an untouched test cohort
for evaluation. See [evaluation](../evaluation/README.md) for `SHAP` and
selection limitations and [use cases](../../../use_cases/README.md) for
implementing *feature builders*.
