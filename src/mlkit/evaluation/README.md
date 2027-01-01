# Evaluation and explanations

[MLkit](../../../README.md) | [Training](../training/README.md) |
[Tracking](../tracking/README.md)

After fitting, optional calibration and class selection for classification use
cases, MLkit evaluates the held-out `test` cohort.

For **classification**, logged metrics include *ROC AUC*, *PR AUC*, *accuracy*,
*precision*, *recall*, *F1*, *Brier score*, *expected calibration error*,
*fit time* and *prediction time*. **Multiclass** metrics use macro averaging;
Brier score is half the mean sum of squared one-hot probability errors, and
calibration error is the mean of classwise one-vs-rest expected calibration
errors.

For **regression**, held-out *MAE*, *RMSE* and *R²* are reported.
The shared `evaluate_model` entry point selects task-appropriate metrics;
regression errors are expressed in the target's units and R² can be negative.

Classification metrics, probability alignment, thresholds, and calibration
live in [`mlkit.classification`](../classification). Continuous regression metrics
live in [`mlkit.regression`](../regression). Both tasks use the same tabular
training and serving entry points.

Binary runs select an F1-maximizing probability threshold on validation
(`max_f1`); multiclass runs select the largest class probability (`argmax`).
A reliability diagram compares mean predicted probability with observed
positive fraction. MLkit uses equal-width bins and shows sample counts,
important when interpreting sparsely populated bins. See
[training](../training/README.md) for cohort separation and
[tracking](../tracking/README.md) for artifacts.

## Feature importance and SHAP

*Permutation feature importance* measures score decrease when a transformed
feature is shuffled. Default `scorer`s are
-  ROC AUC for binary classification,
- macro one-vs-rest ROC AUC for multiclass,
- negative MAE for regression;
but other `scikit-learn` scorers can be supplied. A positive decrease
is a configurable heuristic, not a significance test, causal explanation, or
guarantee that refitting preserves quality. Correlated features can mask each
other. Evaluate the final selected model on data not used for selection.

`SHAP` *beeswarm plots* explain class probabilities or predicted values,
respectively, using sampled background data.

Choose `class_label` explicitly for multiclass models. Computation can
be expensive; `max_background` and `max_samples` bound the sampled rows.
Calibrated ensembles produce separate results for fitted folds, not one
explanation of the ensemble. Folds can have different transformed names.
Plots are `matplotlib` figures that are not registered with `pyplot`; save them
with `figure.savefig(...)`.

Training uses `fit` rows for SHAP background and `validation` rows for
explanations. SHAP failures are recorded in the `shap_status` MLflow tag and
do not stop training. `max_display` limits displayed features. See
[feature selection](../training/README.md#cohorts-tuning-and-selection)
for its separate training behavior.
