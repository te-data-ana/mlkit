from dataclasses import dataclass
from textwrap import dedent
from typing import Any

from mlkit.config.schemas import TrainingConfig
from mlkit.training import TrainingResult
from mlkit.use_cases import UseCase


@dataclass(frozen=True)
class ModelCardContext:
    """Actual run facts used to render a model card."""

    use_case: UseCase
    result: TrainingResult
    split_metadata: dict[str, Any]
    run_id: str
    run_name: str
    run_start: str
    model_uri: str
    model_name: str
    model_version: int | None
    promotion_decision: dict[str, Any]


class ModelCardBuilder:
    def build(
        self,
        *,
        config: TrainingConfig,
        context: ModelCardContext,
    ) -> str:
        """Build a Markdown model card for a trained model.

        The generated model card summarizes model metadata, dataset
        characteristics, feature information, preprocessing configuration,
        evaluation metrics, and promotion decision details when available.

        Args:
            config: Training configuration used to build and evaluate the
                model, including preprocessing settings.
            context: Additional model card context containing the registered
                model identity, run-time training options, evaluation, and
                optional promotion decision.

        Returns:
            A Markdown-formatted string representing the model card.

        Raises:
            KeyError: If required metric or promotion-decision keys are missing.
            AttributeError: If any required attributes are missing from
                ``config``, ``context``, or the promotion decision object.
        """

        metrics = context.result.metrics
        decision = context.promotion_decision
        split_metadata = context.split_metadata
        strategy = split_metadata["split_strategy"]
        random_split = strategy == "stratified_random"
        detail_rows = [f"| Target Column | {context.use_case.target_column} |"]
        if not random_split and context.use_case.time_column is not None:
            detail_rows.append(f"| Time Column | {context.use_case.time_column} |")

        detail_rows.append(
            f"| Feature Count | {len(context.result.feature_names_out)} |"
        )
        detail_rows.append(
            f"| Split Strategy | {str(strategy).replace('_', ' ').capitalize()} |"
        )
        for key, label in (
            ("split_fit_fraction", "Requested Fit Fraction"),
            ("split_validation_fraction", "Requested Validation Fraction"),
            ("split_test_fraction", "Requested Test Fraction"),
            ("split_monitoring_fraction", "Requested Monitoring Fraction"),
            ("split_fit_actual_fraction", "Actual Fit Fraction"),
            ("split_validation_actual_fraction", "Actual Validation Fraction"),
            ("split_test_actual_fraction", "Actual Test Fraction"),
            ("split_monitoring_actual_fraction", "Actual Monitoring Fraction"),
            ("split_fit_rows", "Fitting Cohort Records"),
            ("split_validation_rows", "Threshold Cohort Records"),
            ("split_test_rows", "Test Cohort Records"),
            ("split_monitoring_rows", "Monitoring Cohort Records"),
            ("split_random_state", "Split Seed"),
            ("split_fit_start", "Fitting Start"),
            ("split_fit_end", "Fitting End"),
            ("split_validation_start", "Validation Start"),
            ("split_validation_end", "Validation End"),
            ("split_test_start", "Test Start"),
            ("split_test_end", "Test End"),
            ("split_monitoring_start", "Monitoring Start"),
            ("split_monitoring_end", "Monitoring End"),
        ):
            if key in split_metadata:
                detail_rows.append(f"| {label} | {split_metadata[key]} |")
        split_rows = "\n".join(detail_rows)
        evaluation_name = (
            "random stratified test set" if random_split else "out-of-time test set"
        )
        threshold_note = (
            (
                "The decision threshold was selected by maximizing F1 on the "
                "independent validation cohort. The estimator was fitted only on "
                "the fitting cohort."
            )
            if context.result.threshold is not None
            else ("The predicted class is the class with the highest probability.")
        )
        if config.feature_selection.enabled:
            threshold_note += (
                " The validation cohort was also used for feature selection."
            )
        threshold_value = (
            f"{context.result.threshold:.6f}"
            if context.result.threshold is not None
            else "N/A"
        )

        features = "\n".join(
            f"- {feature}" for feature in context.result.feature_names_out
        )

        promotion_section = ""
        if decision:
            champion_metric = (
                f"{decision['champion_score']:.4f}"
                if decision["champion_score"] is not None
                else "N/A"
            )
            metric_delta = (
                f"{decision['score_delta']:.4f}"
                if decision["score_delta"] is not None
                else "N/A"
            )

            promotion_section = dedent(
                f"""
                ## Promotion Decision

                | Property | Value |
                |----------|-------|
                | Weighted Candidate Score | {decision["candidate_score"]:.4f} |
                | Weighted Champion Score | {champion_metric} |
                | Required Delta | {decision["min_delta"]:.4f} |
                | Actual Delta | {metric_delta} |
                | Promoted | {decision["promote"]} |

                Reason: {decision["reason"]}
                """
            ).strip()

        return f"""
# Model Card

## Use Case

{context.use_case.description}

## Model Metadata

| Property | Value |
|----------|-------|
| MLflow Run ID | {context.run_id} |
| MLflow Run Name | {context.run_name} |
| MLflow Run Start | {context.run_start} |
| MLflow Model URI | {context.model_uri} |
| Model Name | {context.model_name} |
| Model Version | {context.model_version if context.model_version is not None else "Not registered"} |
| Classifier Name | {context.result.classifier_config["model_name"]} |
| Classifier Alias | {config.model.classifier} |
| Split Name | {config.split_name} |

## Training Dataset

Trained on {context.use_case.name} data.

| Property | Value |
|----------|-------|
{split_rows}

## Model Features

{features}

## Imputation Strategy

| Feature Type | Imputation Strategy |
|--------------|---------------------|
| Numeric | {config.preprocessing.numeric_impute_strategy} |
| Categorical | {config.preprocessing.categorical_impute_strategy} |

## Probability Calibration and Threshold

| Property | Value |
|----------|-------|
| Calibration Method | {config.calibration.method} |
| Class Selection Strategy | {context.use_case.class_selection_strategy} |
| Threshold Selection Data | {context.result.threshold_data} |
| Optimal Class Threshold | {threshold_value} |

Note: {threshold_note}

## Evaluation on {evaluation_name}

| Metric | Value |
|--------|-------|
| ROC AUC | {metrics["roc_auc"]:.4f} |
| PR AUC | {metrics["pr_auc"]:.4f} |
| Accuracy | {metrics["accuracy"]:.4f} |
| Precision | {metrics["precision"]:.4f} |
| Recall | {metrics["recall"]:.4f} |
| F1 | {metrics["f1"]:.4f} |
| Brier Score | {metrics["brier_score"]:.4f} |
| Calibration Error (ECE) | {metrics["calibration_error"]:.4f} |

{promotion_section}
"""
