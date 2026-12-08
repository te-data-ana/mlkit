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
        if not metric_weights or any(
            not isfinite(weight) or weight < 0 for weight in metric_weights.values()
        ):
            raise ValueError(
                "Promotion metric weights must be finite, non-negative, and nonempty."
            )
        total_weight = sum(metric_weights.values())
        if total_weight <= 0:
            raise ValueError("Promotion metric weights must have a positive total.")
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
            A promotion decision with weighted scores and metric details.

        Raises:
            ValueError: If candidate metrics or configuration are invalid.
        """
        if not isfinite(min_delta) or min_delta < 0:
            raise ValueError("Promotion minimum delta must be finite and nonnegative.")
        if task == "regression":
            if metric_weights != {"mae": 1.0}:
                raise ValueError("Regression promotion requires MAE with weight 1.0.")
            if "mae" not in candidate_metrics:
                raise ValueError("Candidate is missing the MAE metric.")
            candidate_mae = candidate_metrics["mae"]
            if not isfinite(candidate_mae) or candidate_mae < 0:
                raise ValueError("Candidate MAE must be finite and nonnegative.")
            if champion_metrics is not None and "mae" not in champion_metrics:
                raise ValueError("Champion is missing the MAE metric.")
            champion_mae = (
                champion_metrics["mae"] if champion_metrics is not None else None
            )
            if champion_mae is not None and (
                not isfinite(champion_mae) or champion_mae < 0
            ):
                raise ValueError("Champion MAE must be finite and nonnegative.")
            delta = None if champion_mae is None else champion_mae - candidate_mae
            promote = delta is None or delta > min_delta
            return PromotionDecision(
                candidate_score=candidate_mae,
                champion_score=champion_mae,
                score_delta=delta,
                min_delta=min_delta,
                promote=promote,
                reason="No champion model existed yet."
                if delta is None
                else (
                    "Candidate MAE improved beyond the required delta."
                    if promote
                    else "Candidate MAE did not improve beyond the required delta."
                ),
            )
        if task != "classification":
            raise ValueError(f"Unknown promotion task '{task}'.")
        if "mae" in metric_weights:
            raise ValueError("Classification promotion does not support MAE.")
        candidate_score = self.calculate_weighted_score(
            metrics=candidate_metrics,
            metric_weights=metric_weights,
        )
        if champion_metrics is None:
            return PromotionDecision(
                candidate_score=round(candidate_score, 5),
                champion_score=None,
                score_delta=None,
                min_delta=min_delta,
                promote=True,
                reason="No champion model existed yet.",
            )

        missing_champion_metrics = set(metric_weights).difference(champion_metrics)
        if missing_champion_metrics:
            missing = ", ".join(sorted(missing_champion_metrics))
            return PromotionDecision(
                candidate_score=round(candidate_score, 5),
                champion_score=None,
                score_delta=None,
                min_delta=min_delta,
                promote=False,
                reason=(
                    "Champion cannot be compared because its logged run is "
                    f"missing required metrics: {missing}."
                ),
            )

        champion_score = self.calculate_weighted_score(
            metrics=champion_metrics,
            metric_weights=metric_weights,
        )
        score_delta = candidate_score - champion_score
        promote = score_delta > min_delta
        reason = (
            "Candidate weighted quality score improved beyond the required delta."
            if promote
            else "Candidate does not achieve the required weighted quality improvement."
        )
        return PromotionDecision(
            candidate_score=round(candidate_score, 5),
            champion_score=round(champion_score, 5),
            score_delta=round(score_delta, 5),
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
