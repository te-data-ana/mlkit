"""Compare candidate models and update registry champion aliases."""

from math import isfinite
from typing import Literal

from pydantic import BaseModel, Field

from mlkit.tracking.registry import ModelRegistry

_LOWER_IS_BETTER = {"brier_score", "calibration_error"}


class PromotionDecision(BaseModel):
    """Candidate comparison and promotion outcome details."""

    candidate_score: float = Field(allow_inf_nan=False)
    champion_score: float | None = Field(allow_inf_nan=False)
    score_delta: float | None = Field(allow_inf_nan=False)
    min_delta: float = Field(ge=0, allow_inf_nan=False)
    promote: bool
    reason: str


class PromotionService:
    """Calculate configured quality scores and update champion aliases."""

    @staticmethod
    def validate_configuration(
        task: str, metric_weights: dict[str, float], min_delta: float
    ) -> None:
        """Validate a task's promotion configuration independently of metrics.

        Args:
            task: Task whose metrics are being compared.
            metric_weights: Configured metric weights.
            min_delta: Strict improvement required for promotion.

        Raises:
            ValueError: If the task or configuration is invalid.
        """
        if not isfinite(min_delta) or min_delta < 0:
            raise ValueError("Promotion minimum delta must be finite and nonnegative.")
        PromotionService._validate_weights(metric_weights)
        if task == "regression":
            if metric_weights != {"mae": 1.0}:
                raise ValueError("Regression promotion requires MAE with weight 1.0.")
        elif task == "classification":
            if "mae" in metric_weights:
                raise ValueError("Classification promotion does not support MAE.")
        else:
            raise ValueError(f"Unknown promotion task '{task}'.")

    @staticmethod
    def _validate_weights(metric_weights: dict[str, float]) -> None:
        """Validate promotion weights.

        Args:
            metric_weights: Metric names mapped to their weights.

        Raises:
            ValueError: If weights are empty, invalid, or have no positive total.
        """
        if not metric_weights or any(
            not isfinite(weight) or weight < 0 for weight in metric_weights.values()
        ):
            raise ValueError(
                "Promotion metric weights must be finite, non-negative, and nonempty."
            )
        if sum(metric_weights.values()) <= 0:
            raise ValueError("Promotion metric weights must have a positive total.")

    @staticmethod
    def calculate_weighted_score(
        metrics: dict[str, float],
        metric_weights: dict[str, float],
    ) -> float:
        """Calculate a normalized quality score from configured metrics.

        Brier score and calibration error are inverted so that higher scores
        always indicate better model quality.

        Args:
            metrics: Evaluation metrics for a model.
            metric_weights: Non-negative weights for configured metrics.

        Returns:
            Weighted score in [0, 1].

        Raises:
            ValueError: If metrics or weights are missing or invalid.
        """
        PromotionService._validate_weights(metric_weights)
        total_weight = sum(metric_weights.values())
        missing_metrics = set(metric_weights).difference(metrics)
        if missing_metrics:
            raise ValueError(
                "Missing metrics required for promotion score: "
                f"{', '.join(sorted(missing_metrics))}."
            )

        score = 0.0
        for metric_name, weight in metric_weights.items():
            value = metrics[metric_name]
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"Promotion metric '{metric_name}' must be between 0 and 1."
                )
            oriented_value = 1 - value if metric_name in _LOWER_IS_BETTER else value
            score += weight * oriented_value
        return round(score / total_weight, 5)

    def evaluate_candidate(
        self,
        *,
        task: Literal["classification", "regression"],
        candidate_metrics: dict[str, float],
        champion_metrics: dict[str, float] | None,
        metric_weights: dict[str, float],
        min_delta: float,
    ) -> PromotionDecision:
        """Compare candidate and champion using a task-appropriate score.

        Args:
            task: Task type, either classification or regression.
            candidate_metrics: Candidate model evaluation metrics.
            champion_metrics: Champion metrics, or ``None`` when no champion
                exists.
            metric_weights: Metrics and weights used for both model scores.
            min_delta: Strict score improvement required to promote.

        Returns:
            A promotion decision with task-appropriate scores and metric details.

        Raises:
            ValueError: If candidate metrics or configuration are invalid.
        """
        self.validate_configuration(task, metric_weights, min_delta)

        def score(metrics: dict[str, float], name: str) -> float:
            """Score one model using the configured task and metric weights.

            Args:
                metrics: Logged evaluation metrics.
                name: Model name used in error messages.

            Returns:
                Weighted classification score or regression MAE.

            Raises:
                ValueError: If required metrics are missing or invalid.
            """
            if task == "classification":
                return self.calculate_weighted_score(metrics, metric_weights)
            if "mae" not in metrics:
                raise ValueError(f"{name} is missing the MAE metric.")
            value = metrics["mae"]
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} MAE must be finite and nonnegative.")
            return value

        candidate_score = score(metrics=candidate_metrics, name="Candidate")
        champion_score = None
        score_delta = None
        if champion_metrics is None:
            promote = True
            reason = "No champion model existed yet."
        elif missing_champion_metrics := set(metric_weights).difference(
            champion_metrics
        ):
            promote = False
            missing = ", ".join(sorted(missing_champion_metrics))
            reason = (
                "Champion cannot be compared because its logged run is "
                f"missing required metrics: {missing}."
            )
        else:
            champion_score = score(metrics=champion_metrics, name="Champion")
            score_delta = (
                champion_score - candidate_score
                if task == "regression"
                else candidate_score - champion_score
            )
            promote = score_delta > min_delta
            if task == "regression":
                reason = (
                    "Candidate MAE improved beyond the required delta."
                    if promote
                    else "Candidate MAE did not improve beyond the required delta."
                )
            else:
                reason = (
                    "Candidate weighted quality score improved beyond the required delta."
                    if promote
                    else "Candidate does not achieve the required weighted quality improvement."
                )
                score_delta = round(score_delta, 5)
        return PromotionDecision(
            candidate_score=candidate_score,
            champion_score=champion_score,
            score_delta=score_delta,
            min_delta=min_delta,
            promote=promote,
            reason=reason,
        )

    def promote_candidate(
        self,
        decision: PromotionDecision,
        registry: ModelRegistry,
        model_name: str,
        candidate_version: int,
    ) -> None:
        """Promote an approved candidate and preserve the former champion.

        Args:
            decision: Previously evaluated promotion decision.
            registry: Model registry used to update aliases.
            model_name: Registered model name.
            candidate_version: Version to assign the ``champion`` alias.

        Raises:
            ValueError: If the decision does not approve promotion.
        """

        if not decision.promote:
            raise ValueError(
                "A candidate can only be promoted, if it was evaluated and the evaluation was positive."
            )

        if decision.champion_score is not None:
            # Preserve the previous champion for rollback before replacing it.
            current_champion = registry.get_champion_version(model_name=model_name)
            registry.set_alias(
                model_name=model_name,
                model_alias="former_champion",
                model_version=current_champion.version,
            )
        # promote new champion
        registry.set_alias(
            model_name=model_name,
            model_alias="champion",
            model_version=candidate_version,
        )
