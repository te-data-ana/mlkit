"""Tuning settings shared by tabular and forecasting workflows."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TuningConfig:
    """Control the objective and budget of a hyperparameter search."""

    enabled: bool = False
    n_trials: int = 50
    n_splits: int = 4
    metric: str = "roc_auc"

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("tuning.enabled must be a boolean.")
        if type(self.n_trials) is not int or self.n_trials < 1:
            raise ValueError("tuning.n_trials must be a positive integer.")
        if type(self.n_splits) is not int or self.n_splits < 2:
            raise ValueError("tuning.n_splits must be at least 2.")
        if self.metric not in {"roc_auc", "pr_auc", "mae"}:
            raise ValueError("tuning.metric must be roc_auc, pr_auc or mae.")
