"""MLflow pyfunc model for forecast prediction."""

from typing import Any

import mlflow
import pandas as pd

from mlkit.forecasting.training import ForecastingTrainingResult, predict_forecast
from mlkit.use_cases import ForecastingUseCase


class ForecastPythonModel(mlflow.pyfunc.PythonModel):
    """Expose validated forecast prediction as an MLflow pyfunc model."""

    def __init__(
        self, use_case: ForecastingUseCase, result: ForecastingTrainingResult
    ) -> None:
        """Initialize the model from a forecasting contract and training result.

        Args:
            use_case: Forecasting contract used for prediction.
            result: Fitted model and associated feature and history metadata.
        """
        self.use_case = use_case
        self.model = result.model
        self.features = result.features
        self.min_history = result.min_history
        self.series_ids = result.series_ids
        self.fitted_cutoff = result.cutoff

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Return predictions from observed historical targets.

        Args:
            context: MLflow prediction context.
            model_input: History and, for dynamic features, future rows with
                missing targets.
            params: Optional MLflow parameters; nonempty mappings are rejected.

        Returns:
            Forecast predictions as a DataFrame.

        Raises:
            ValueError: If parameters are supplied or dynamic-feature input
                lacks the target column.
        """
        if params:
            raise ValueError("Forecast model does not accept prediction parameters.")
        future_df = None
        if self.use_case.dynamic_features:
            target = self.use_case.target_column
            if target not in model_input.columns:
                raise ValueError("Forecast model input must include the target column.")
            future_df = model_input.loc[model_input[target].isna()].drop(
                columns=[target]
            )
            model_input = model_input.loc[model_input[target].notna()]
        return predict_forecast(
            model=self.model,
            use_case=self.use_case,
            features=self.features,
            history_df=model_input,
            min_history=self.min_history,
            series_ids=self.series_ids,
            fitted_cutoff=self.fitted_cutoff,
            future_df=future_df,
        )
