"""Tests for preparing the Tetouan power consumption forecasting dataset."""

import pickle

import numpy as np
import pandas as pd
import pytest
from use_cases.power_cons import POWER_CONS_USE_CASE

from mlkit.data.uci import prepare_uci_forecasting_snapshot
from mlkit.training.forecasting import predict_forecast, train_forecast


@pytest.mark.usecase
@pytest.mark.unit
def test_prepare_reshapes_zone_targets_and_excludes_weather(tmp_path) -> None:
    use_case = POWER_CONS_USE_CASE
    series_column = use_case.series_column
    time_column = use_case.time_column
    target_column = use_case.target_column
    times = pd.date_range("2017-01-01", periods=4, freq="10min")
    pd.DataFrame(
        {"DateTime": times.strftime("%m/%d/%Y %H:%M"), "Temperature": [1, 2, 3, 4]}
    ).to_parquet(tmp_path / "features.parquet")
    pd.DataFrame(
        {
            "Zone 1 Power Consumption": [1, 2, 3, 4],
            "Zone 2 Power Consumption": [5, 6, 7, 8],
            "Zone 3 Power Consumption": [9, 10, 11, 12],
        }
    ).to_parquet(tmp_path / "targets.parquet")
    output = tmp_path / "prepared.parquet"
    prepare_uci_forecasting_snapshot(
        snapshot_dir=tmp_path,
        output_path=output,
        use_case=use_case,
    )
    result = pd.read_parquet(output)
    assert list(result.columns) == [series_column, time_column, target_column]
    assert result.groupby(series_column)[target_column].apply(list).to_dict() == {
        "zone_1": [1, 2, 3, 4],
        "zone_2": [5, 6, 7, 8],
        "zone_3": [9, 10, 11, 12],
    }


@pytest.mark.usecase
@pytest.mark.integration
def test_power_forecast_with_transforms() -> None:
    case = POWER_CONS_USE_CASE
    count = case.min_history + 1 + 2 * case.horizon
    times = pd.date_range("2020-01-01", periods=count, freq=case.frequency)
    history_df = pd.concat(
        [
            pd.DataFrame(
                {
                    case.series_column: zone,
                    case.time_column: times,
                    case.target_column: 100 + i + np.sin(np.arange(count) / 20),
                }
            )
            for i, zone in enumerate(("zone_1", "zone_2"))
        ],
        ignore_index=True,
    )
    result = train_forecast(
        case, history_df, model_alias="linreg", num_validation_windows=1
    )
    observed_df = history_df.loc[history_df[case.time_column] <= result.cutoff]
    minimum_df = observed_df.groupby(case.series_column).tail(case.min_history)
    predictions = predict_forecast(
        model=result.model,
        use_case=case,
        history_df=minimum_df,
        series_ids=result.series_ids,
    )
    assert len(predictions) == 2 * case.horizon
    assert np.isfinite(predictions["prediction"]).all()
    restored = pickle.loads(pickle.dumps(result.model))
    pd.testing.assert_frame_equal(
        predict_forecast(
            model=restored,
            use_case=case,
            history_df=minimum_df,
            series_ids=result.series_ids,
        ),
        predictions,
    )
    with pytest.raises(ValueError, match="insufficient history"):
        predict_forecast(
            model=result.model,
            use_case=case,
            history_df=minimum_df.groupby(case.series_column).tail(
                case.min_history - 1
            ),
            series_ids=result.series_ids,
        )
