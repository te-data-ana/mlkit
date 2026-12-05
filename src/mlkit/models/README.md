# Models and features

[MLkit](../../../README.md) | [Training](../training/README.md) |
[Evaluation](../evaluation/README.md)

MLkit builds `scikit-learn` classification pipelines from a use case
feature builder, preprocessing, and a classifier. Use cases can supply
their own transformer or use the identity feature builder. Numeric and
categorical preprocessing is configured in the *experiment YAML*; the
use case schema defines the input contract.

## Classifier catalog

The [catalog](catalog.py) defines estimators, defaults and `Optuna` search
spaces. Select `model.classifier` and optional `model.classifier_params` in
the [pipeline parameters](../../../pipeline/README.md):

| Alias | Classifier |
| --- | --- |
| `dc` | Dummy |
| `nb` | Gaussian naive Bayes |
| `lr` | Logistic regression |
| `lda`, `qda` | Linear and quadratic discriminant analysis |
| `knn` | K-nearest neighbors |
| `lsvc`, `svc` | Linear and RBF support-vector classifiers |
| `dt`, `ada` | Decision tree and AdaBoost |
| `et`, `rf` | Extra Trees and random forest |
| `hgb` | Histogram gradient boosting |

`lsvc` and `svc` require sigmoid or isotonic calibration for probability
predictions. See [training](../training/README.md#calibration-and-class-selection)
for calibration, cross-validation, and resource controls.

## Feature diagnostics

*Permutation importance* and `SHAP` explain transformed features, including
engineered and one-hot encoded columns. Optional *feature selection* uses
permutation importance on the `validation` cohort, then refits the selected
model. Treat importance as a heuristic: correlated features can mask one
another, and it is not evidence of causality. Keep an untouched test cohort
for evaluation. See [evaluation](../evaluation/README.md) for `SHAP` and
selection limitations and [use cases](../../../use_cases/README.md) for
implementing *feature builders*.
