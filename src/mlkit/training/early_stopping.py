"""Fold-local LightGBM early stopping followed by a full-partition refit."""

import logging
from typing import Any, Self

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from mlkit.config.schemas import EarlyStoppingConfig
from mlkit.training.cross_validation import make_early_stopping_split
from mlkit.training.features import _SelectedPreprocessor
from mlkit.use_cases import UseCase

logger = logging.getLogger(__name__)


def stopping_metadata(use_case: UseCase, data: pd.DataFrame) -> pd.DataFrame:
    """Return only row-aligned time or group metadata needed for splitting.

    Args:
        use_case: Use case with split strategy and split column info.
        data: Full training DataFrame.

    Returns:
        DataFrame containing only the split column.
    """
    split_column = (
        use_case.time_column
        if use_case.split_strategy == "temporal"
        else use_case.group_column
        if use_case.split_strategy == "group_random"
        else None
    )
    if split_column is not None and split_column not in data:
        raise ValueError(
            f"Early stopping requires split metadata column '{split_column}'."
        )
    return data.loc[:, [split_column]] if split_column is not None else data.iloc[:, :0]


class EarlyStoppingPipeline(Pipeline):
    """Select a LightGBM tree count inside each fit before refitting all rows."""

    def __init__(
        self,
        steps: list[tuple[str, Any]],
        *,
        strategy: str,
        task: str,
        target_classes: tuple[int, ...],
        time_column: str | None,
        group_column: str | None,
        random_state: int,
        stopping_rounds: int,
        n_estimators_cap: int,
    ) -> None:
        """Configure the pipeline and its internal early-stopping split.

        Args:
            steps: Scikit-learn pipeline steps ending in a LightGBM model.
            strategy: Split strategy for selecting stopping rows.
            task: Prediction task.
            target_classes: Expected class labels for classification.
            time_column: Timestamp column used by temporal splitting, if any.
            group_column: Group column used by group splitting, if any.
            random_state: Seed used by the split.
            stopping_rounds: Number of rounds without improvement before stopping.
            n_estimators_cap: Maximum number of boosting iterations to try.
        """
        super().__init__(steps)
        self.strategy = strategy
        self.task = task
        self.target_classes = target_classes
        self.time_column = time_column
        self.group_column = group_column
        self.random_state = random_state
        self.stopping_rounds = stopping_rounds
        self.n_estimators_cap = n_estimators_cap

    def fit(
        self,
        X: pd.DataFrame,
        y: Any = None,
        *,
        split_metadata: pd.DataFrame | None = None,
        **params: Any,
    ) -> Self:
        """Select iterations without fitting preprocessing on the stopping rows.

        Args:
            X: Training features.
            y: Training targets.
            split_metadata: DataFrame aligned with X containing split columns.
            **params: Extra fit parameters; nonempty values are rejected.

        Returns:
            The fitted pipeline.

        Raises:
            ValueError: If fit parameters, input data, or split metadata are invalid.
            TypeError: If the pipeline model is not a LightGBM estimator.
        """
        if params:
            raise ValueError(
                "LightGBM early stopping does not support extra fit parameters."
            )
        if not isinstance(X, pd.DataFrame) or split_metadata is None:
            raise ValueError(
                "LightGBM early stopping requires a DataFrame and split metadata."
            )
        if len(X) != len(split_metadata):
            raise ValueError("Early-stopping metadata must align with training rows.")
        targets = np.asarray(y)
        train, stop = make_early_stopping_split(
            y=targets,
            metadata=split_metadata,
            strategy=self.strategy,
            task=self.task,
            target_classes=self.target_classes,
            time_column=self.time_column,
            group_column=self.group_column,
            random_state=self.random_state,
        )
        wrapped = self.named_steps["model"]
        model = (
            wrapped.regressor
            if isinstance(wrapped, TransformedTargetRegressor)
            else wrapped
        )
        if not isinstance(model, (LGBMClassifier, LGBMRegressor)):
            raise TypeError("EarlyStoppingPipeline requires a LightGBM estimator.")
        model = clone(model)
        parameters = model.get_params(deep=False)
        forbidden = {
            "early_stopping",
            "early_stopping_round",
            "early_stopping_rounds",
            "n_iter_no_change",
            "early_stopping_min_delta",
            "first_metric_only",
            "metric",
            "metric_types",
            "metrics",
            "boost",
            "boosting",
            "max_iter",
            "n_iter",
            "nrounds",
            "num_boost_round",
            "num_iteration",
            "num_iterations",
            "num_round",
            "num_rounds",
            "num_tree",
            "num_trees",
        } & parameters.keys()
        if forbidden:
            raise ValueError(
                "LightGBM early stopping conflicts with model parameters: "
                + ", ".join(sorted(forbidden))
            )
        if str(parameters["boosting_type"]).lower() == "dart":
            raise ValueError("LightGBM early stopping does not support dart boosting.")
        cap = self.n_estimators_cap
        if type(cap) is not int or cap < 1:
            raise ValueError("LightGBM n_estimators must be a positive integer.")
        metric = (
            "l2"
            if self.task == "regression"
            else "binary_logloss"
            if len(self.target_classes) == 2
            else "multi_logloss"
        )
        builder = clone(self.named_steps["features"])
        preprocessor = clone(self.named_steps["preprocessor"])
        if isinstance(preprocessor, _SelectedPreprocessor):
            preprocessor.set_params(allow_missing=True)
        inner_X = builder.fit_transform(X.iloc[train], targets[train])
        stop_X = builder.transform(X.iloc[stop])
        inner_X = preprocessor.fit_transform(inner_X, targets[train])
        stop_X = preprocessor.transform(stop_X)
        train_y, stop_y = targets[train], targets[stop]
        if isinstance(wrapped, TransformedTargetRegressor):
            transformer = clone(wrapped.transformer)
            train_y = transformer.fit_transform(train_y.reshape(-1, 1)).ravel()
            stop_y = transformer.transform(stop_y.reshape(-1, 1)).ravel()
        model.set_params(metric=metric, n_estimators=cap)
        model.fit(
            inner_X,
            train_y,
            eval_set=[(stop_X, stop_y)],
            eval_metric=metric,
            callbacks=[
                early_stopping(
                    self.stopping_rounds, first_metric_only=True, verbose=False
                )
            ],
        )
        best = model.best_iteration_
        if type(best) is not int or not 1 <= best <= cap:
            raise ValueError(f"LightGBM returned invalid best iteration {best!r}.")
        key = (
            "model__regressor__n_estimators"
            if isinstance(wrapped, TransformedTargetRegressor)
            else "model__n_estimators"
        )
        self.set_params(**{key: best})
        super().fit(X, y)
        fitted = self.named_steps["model"]
        if isinstance(fitted, TransformedTargetRegressor):
            fitted = fitted.regressor_
        self.early_stopping_info_ = {
            "enabled": True,
            "stopping_rounds": self.stopping_rounds,
            "n_estimators_cap": cap,
            "stopping_metric": metric,
            "best_iteration": best,
            "refit_iterations": fitted.n_estimators_,
        }
        logger.info("LightGBM early stopping selected %d of %d iterations.", best, cap)
        return self


def with_early_stopping(
    pipeline: Pipeline,
    use_case: UseCase,
    config: EarlyStoppingConfig,
    random_state: int,
) -> EarlyStoppingPipeline:
    """Wrap an unfitted LightGBM pipeline while retaining sklearn semantics.

    Args:
        pipeline: Unfitted LightGBM pipeline.
        use_case: Use case with split info.
        config: Early stopping config.
        random_state: Seed for randomness.

    Returns:
        EarlyStoppingPipeline wrapping the original pipeline.
    """
    model = pipeline.named_steps["model"]
    if isinstance(model, TransformedTargetRegressor):
        model = model.regressor
    return EarlyStoppingPipeline(
        steps=pipeline.steps,
        strategy=use_case.split_strategy,
        task=use_case.task,
        target_classes=use_case.class_labels
        if use_case.task == "classification"
        else (),
        time_column=use_case.time_column,
        group_column=use_case.group_column,
        random_state=random_state,
        stopping_rounds=config.stopping_rounds,
        n_estimators_cap=model.get_params(deep=False)["n_estimators"],
    )
