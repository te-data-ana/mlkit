import os
import subprocess
from argparse import Namespace
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from mlkit.config import RuntimeSettings, ServingSettings
from mlkit.serving import serve_samples
from mlkit.serving.serve_samples import (
    configure_model_environment,
    custom_parser,
    main,
)
from mlkit.use_cases import UseCase

pytestmark = pytest.mark.usefixtures("synthetic_use_case_registry")


class MockResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def json(self) -> dict:
        return self.payload

    def raise_for_status(self) -> None:
        pass


@pytest.mark.unit
def test_load_sample_data_is_reproducible(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    generated_training_df: pd.DataFrame,
) -> None:
    load_raw_data_mock = Mock(
        return_value=generated_training_df.drop(columns=["label"])
    )
    monkeypatch.setattr(serve_samples, "load_raw_data", load_raw_data_mock)

    monkeypatch.setattr(
        serve_samples,
        "validate_data",
        lambda df, use_case: df,
    )

    settings = RuntimeSettings()

    result_1 = serve_samples.load_sample_data(
        use_case=binary_use_case,
        settings=settings,
        input_csv="custom.csv",
        sample_size=5,
        random_state=42,
    )

    result_2 = serve_samples.load_sample_data(
        use_case=binary_use_case,
        settings=settings,
        input_csv="custom.csv",
        sample_size=5,
        random_state=42,
    )

    assert len(result_1) == 5
    pd.testing.assert_frame_equal(result_1, result_2)
    load_raw_data_mock.assert_called_with(
        file_name="custom.csv",
        index_col=binary_use_case.index_column,
        data_dir=settings.data_dir / "raw",
        drop_columns=None,
    )


@pytest.mark.unit
def test_load_sample_data_from_parquet(
    binary_use_case: UseCase, tmp_path: Path, generated_training_df: pd.DataFrame
) -> None:
    use_case = replace(binary_use_case, index_column=None)
    source = generated_training_df.reset_index(drop=True)
    source.to_parquet(tmp_path / "input.parquet", index=False)
    settings = ServingSettings(data_dir=tmp_path)
    kwargs = {
        "use_case": use_case,
        "settings": settings,
        "input_csv": None,
        "input_parquet": "input.parquet",
        "sample_size": 5,
        "random_state": 42,
        "drop_columns": ["label"],
    }
    sample = serve_samples.load_sample_data(**kwargs)
    pd.testing.assert_frame_equal(sample, serve_samples.load_sample_data(**kwargs))
    assert len(sample) == 5
    assert "label" not in sample and "age" in sample
    with pytest.raises(ValueError, match="larger sample"):
        serve_samples.load_sample_data(**{**kwargs, "sample_size": len(source) + 1})


@pytest.mark.unit
def test_load_sample_data_rejects_empty_or_missing_parquet(
    binary_use_case: UseCase, tmp_path: Path
) -> None:
    use_case = replace(binary_use_case, index_column=None)
    settings = ServingSettings(data_dir=tmp_path)
    source = pd.DataFrame(columns=use_case.feature_columns)
    source.to_parquet(tmp_path / "empty.parquet", index=False)
    with pytest.raises(ValueError):
        serve_samples.load_sample_data(
            use_case=use_case,
            settings=settings,
            input_csv=None,
            input_parquet="empty.parquet",
            sample_size=1,
        )
    with pytest.raises(FileNotFoundError):
        serve_samples.load_sample_data(
            use_case=use_case,
            settings=settings,
            input_csv=None,
            input_parquet="missing.parquet",
            sample_size=1,
        )


@pytest.mark.unit
def test_predict_samples_combines_predictions(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = pd.DataFrame(
        {
            "age": [42, 52],
            "gender": ["Female", "Male"],
        }
    )

    monkeypatch.setattr(
        serve_samples.requests,
        "post",
        lambda *args, **kwargs: MockResponse(
            {
                "predicted_class": 1,
                "predicted_probabilities": {"0": 0.1, "1": 0.9},
                "metadata": {"model": "v1"},
            }
        ),
    )

    settings = RuntimeSettings()

    result = serve_samples.predict_samples(
        df=df,
        settings=settings,
        use_case=binary_use_case,
    )

    assert "predicted_class" in result.columns
    assert result["predicted_probability_0"].tolist() == [0.1, 0.1]
    assert result["predicted_probability_1"].tolist() == [0.9, 0.9]

    assert len(result) == 2


@pytest.mark.unit
def test_predict_samples_sends_missing_features_as_json_null(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame({"gender": ["Female", None], "age": [42, 52]})
    original = frame.copy(deep=True)
    bodies = []

    def post(url: str, **kwargs):
        prepared = requests.Request("POST", url, json=kwargs["json"]).prepare()
        bodies.append(prepared.body)
        return MockResponse(
            {
                "predicted_class": 1,
                "predicted_probabilities": {"0": 0.1, "1": 0.9},
                "metadata": {"model": "v1"},
            }
        )

    monkeypatch.setattr(serve_samples.requests, "post", post)
    serve_samples.predict_samples(
        df=frame, settings=RuntimeSettings(), use_case=binary_use_case
    )
    assert b'"gender": null' in bodies[1]
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.unit
def test_predict_samples_raises_http_error(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ErrorResponse:
        def raise_for_status(self) -> None:
            raise requests.HTTPError()

    monkeypatch.setattr(
        serve_samples.requests,
        "post",
        lambda *args, **kwargs: ErrorResponse(),
    )

    df = pd.DataFrame({"age": [42]})

    with pytest.raises(requests.HTTPError):
        serve_samples.predict_samples(
            df=df,
            settings=RuntimeSettings(),
            use_case=binary_use_case,
        )


@pytest.mark.unit
def test_predict_samples_sends_use_case_timestamp_as_generic_query_parameter(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_params = []

    def mock_post(*args, **kwargs):
        captured_params.append(kwargs["params"])
        return MockResponse(
            {
                "predicted_class": 1,
                "predicted_probabilities": {"0": 0.1, "1": 0.9},
                "metadata": {"model": "v1"},
            }
        )

    monkeypatch.setattr(serve_samples.requests, "post", mock_post)

    df = pd.DataFrame(
        {
            "age": [42],
            "reference_date": [datetime(2026, 1, 1, tzinfo=UTC)],
        }
    )

    serve_samples.predict_samples(
        df=df,
        settings=RuntimeSettings(),
        use_case=binary_use_case,
    )

    assert "timestamp" in captured_params[0]


@pytest.mark.unit
def test_predict_samples_supports_alternate_use_case_time_column(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_case = replace(binary_use_case, time_column="event_date")
    captured_params = []

    def mock_post(*args, **kwargs):
        captured_params.append(kwargs["params"])
        return MockResponse(
            {
                "event_date": kwargs["params"]["timestamp"],
                "predicted_class": 1,
                "predicted_probabilities": {"0": 0.1, "1": 0.9},
                "metadata": {"model": "v1"},
            }
        )

    monkeypatch.setattr(serve_samples.requests, "post", mock_post)
    df = pd.DataFrame(
        {
            "age": [42],
            "event_date": [datetime(2026, 1, 1, tzinfo=UTC)],
        }
    )

    result = serve_samples.predict_samples(
        df=df,
        settings=RuntimeSettings(),
        use_case=use_case,
    )

    assert captured_params == [{"timestamp": "2026-01-01T00:00:00+00:00"}]
    assert result["event_date"].iloc[0] == "2026-01-01T00:00:00+00:00"
    assert "reference_date" not in result.columns


@pytest.mark.unit
def test_save_predictions_writes_csv(
    tmp_path: Path,
) -> None:
    settings = ServingSettings(data_dir=tmp_path / "binary_uc")

    df = pd.DataFrame({"prediction": [0, 1]})

    output_path = serve_samples.save_predictions(
        df=df,
        run_id="0042",
        settings=settings,
    )

    assert output_path.exists()
    assert output_path == (
        tmp_path / "binary_uc/sample_predictions/0042_sample_predictions.csv"
    )

    result = pd.read_csv(output_path)

    assert len(result) == 2


@pytest.mark.unit
def test_sample_client_rejects_ephemeral_port(
    binary_use_case: UseCase,
) -> None:
    settings = ServingSettings(api_port=0)
    with pytest.raises(ValueError, match="nonzero"):
        serve_samples.predict_samples(
            use_case=binary_use_case, df=pd.DataFrame(), settings=settings
        )


@pytest.mark.unit
def test_serve_samples_calls_dependencies(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = ServingSettings(data_dir=tmp_path)

    sample_df = pd.DataFrame({"age": [42]})
    prediction_df = pd.DataFrame(
        {
            "age": [42],
            "predicted_class": [1],
        }
    )

    expected = tmp_path / "sample_predictions/0042_sample_predictions.csv"

    load_sample_data_mock = Mock(return_value=sample_df)
    predict_samples_mock = Mock(return_value=prediction_df)
    save_predictions_mock = Mock(return_value=expected)

    monkeypatch.setattr(serve_samples, "load_sample_data", load_sample_data_mock)
    monkeypatch.setattr(serve_samples, "predict_samples", predict_samples_mock)
    monkeypatch.setattr(serve_samples, "save_predictions", save_predictions_mock)

    result = serve_samples.serve_samples(
        use_case=binary_use_case,
        input_csv="inference.csv",
        input_parquet=None,
        sample_size=1,
        random_state=42,
        settings=settings,
        drop_columns=None,
    )

    assert result == expected
    load_sample_data_mock.assert_called_once_with(
        use_case=binary_use_case,
        settings=settings,
        input_csv="inference.csv",
        input_parquet=None,
        sample_size=1,
        random_state=42,
        drop_columns=None,
    )
    predict_samples_mock.assert_called_once_with(
        df=sample_df,
        settings=settings,
        use_case=binary_use_case,
        timestamp=None,
    )
    save_predictions_mock.assert_called_once_with(
        df=prediction_df,
        run_id="0042",
        settings=settings,
    )


@pytest.mark.unit
def test_start_api_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    popen_mock = Mock(return_value="process")

    monkeypatch.setattr(
        serve_samples.subprocess,
        "Popen",
        popen_mock,
    )

    result = serve_samples.start_api_server(
        host="localhost",
        port=8000,
    )

    assert result == "process"

    popen_mock.assert_called_once()


@pytest.mark.unit
def test_wait_for_api_returns_when_healthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = Mock()
    response.status_code = 200
    response_mock = Mock(return_value=response)

    monkeypatch.setattr(
        serve_samples.requests,
        "get",
        response_mock,
    )

    serve_samples.wait_for_api(
        host="localhost",
        port=8000,
        timeout_seconds=1,
    )

    response_mock.assert_called_once()


@pytest.mark.unit
def test_wait_for_api_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([0.0, 0.0, 1.0])
    sleep = Mock()
    monkeypatch.setattr(
        serve_samples, "time", SimpleNamespace(time=lambda: next(clock), sleep=sleep)
    )
    monkeypatch.setattr(
        serve_samples.requests,
        "get",
        Mock(side_effect=requests.ConnectionError()),
    )

    with pytest.raises(TimeoutError):
        serve_samples.wait_for_api(
            host="localhost",
            port=8000,
            timeout_seconds=1,
        )
    sleep.assert_called_once_with(serve_samples.API_HEALTH_CHECK_INTERVAL_SECONDS)


@pytest.mark.unit
def test_stop_api_server() -> None:
    process = Mock()

    serve_samples.stop_api_server(process)

    process.terminate.assert_called_once()
    process.wait.assert_called_once_with(timeout=10)


@pytest.mark.unit
def test_stop_api_server_kills_when_timeout_occurs() -> None:
    process = Mock()
    process.wait.side_effect = [
        subprocess.TimeoutExpired("cmd", 10),
        None,
    ]
    serve_samples.stop_api_server(process)
    process.kill.assert_called_once()


@pytest.mark.unit
def test_custom_parser_uses_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("USE_CASE", raising=False)
    settings = Mock(
        api_host="localhost",
        api_port=8000,
    )

    parser = custom_parser(settings)

    args = parser.parse_args(["--input_csv", "inference.csv"])

    assert args.input_csv == "inference.csv"
    assert args.sample_size == 1000
    assert args.host == "localhost"
    assert args.port == 8000
    assert args.reload is False
    assert args.use_case is None
    assert args.model_name is None
    assert args.model_version is None
    assert args.model_manifest is None


@pytest.mark.unit
def test_custom_parser_requires_exactly_one_input() -> None:
    parser = custom_parser(Mock(api_host="localhost", api_port=8000))

    with pytest.raises(SystemExit):
        parser.parse_args([])
    with pytest.raises(SystemExit):
        parser.parse_args(["--input_csv", "a.csv", "--input_parquet", "b.parquet"])
    assert parser.parse_args(["--input_parquet", "input.parquet"]).input_csv is None


@pytest.mark.unit
def test_configure_model_environment_from_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(os, "environ", {})
    args = Namespace(
        model_manifest=Path("manifest.json"),
        model_name=None,
        model_version=None,
    )
    settings = Mock(data_dir=tmp_path)
    configure_model_environment(args=args, settings=settings)
    assert os.environ["MODEL_MANIFEST"] == str(tmp_path / "manifest.json")


@pytest.mark.unit
def test_configure_model_environment_from_manifest_without_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MODEL_MANIFEST", raising=False)
    args = Namespace(
        model_manifest=Path("manifest.json"), model_name=None, model_version=None
    )

    configure_model_environment(args=args)

    assert os.environ["MODEL_MANIFEST"] == str(tmp_path / "manifest.json")


@pytest.mark.unit
def test_configure_model_environment_from_model_name_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "environ", {})
    args = Namespace(
        model_manifest=None,
        model_name="model",
        model_version=3,
    )

    configure_model_environment(
        args=args,
    )

    assert os.environ["MODEL_NAME"] == "model"
    assert os.environ["MODEL_VERSION"] == "3"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("random_state", "override", "expected"), [(0, None, 0), (42, 7, 7)]
)
def test_main_starts_api_serves_samples_and_stops_server(
    binary_use_case: UseCase,
    monkeypatch: pytest.MonkeyPatch,
    random_state: int,
    override: int | None,
    expected: int,
) -> None:
    """Test that main orchestrates API startup, serving, and shutdown."""

    mock_settings = Mock()
    mock_settings.api_host = "localhost"
    mock_settings.api_port = 8000
    mock_process = Mock()

    args = Namespace(
        use_case="binary_uc",
        input_csv="inference.csv",
        input_parquet=None,
        sample_size=100,
        random_state=random_state,
        monitoring_random_state=override,
        timestamp=datetime(2026, 9, 30, tzinfo=UTC),
        drop_columns=["reference_date"],
        host="localhost",
        port=8000,
        reload=False,
        model_name=None,
        model_version=None,
        model_manifest=None,
    )

    mock_parser = Mock()
    mock_parser.parse_args.return_value = args

    configure_logging_mock = Mock()
    serving_settings_mock = Mock(return_value=mock_settings)
    custom_parser_mock = Mock(return_value=mock_parser)
    start_api_server_mock = Mock(return_value=mock_process)
    wait_for_api_mock = Mock()
    serve_samples_mock = Mock()
    stop_api_server_mock = Mock()

    monkeypatch.setattr(
        "mlkit.serving.serve_samples.configure_logging",
        configure_logging_mock,
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.ServingSettings",
        serving_settings_mock,
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.custom_parser",
        custom_parser_mock,
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.start_api_server",
        start_api_server_mock,
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.wait_for_api",
        wait_for_api_mock,
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.serve_samples",
        serve_samples_mock,
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.stop_api_server",
        stop_api_server_mock,
    )

    main()

    configure_logging_mock.assert_called_once()
    custom_parser_mock.assert_called_once_with()

    start_api_server_mock.assert_called_once_with(
        host="localhost",
        port=8000,
    )

    wait_for_api_mock.assert_called_once_with(
        host="localhost",
        port=8000,
    )

    serve_samples_mock.assert_called_once_with(
        use_case=binary_use_case,
        input_csv="inference.csv",
        sample_size=100,
        random_state=expected,
        settings=mock_settings,
        timestamp=args.timestamp,
        drop_columns=["reference_date"],
        input_parquet=None,
    )

    stop_api_server_mock.assert_called_once_with(mock_process)


@pytest.mark.unit
def test_main_uses_cli_connection_overrides_for_server_and_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_PORT", "invalid")
    monkeypatch.delenv("USE_CASE", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "serve_samples",
            "--use_case",
            "binary_uc",
            "--input_csv",
            "input.csv",
            "--host",
            "localhost",
            "--port",
            "9123",
        ],
    )
    start = Mock()
    serve = Mock()
    monkeypatch.setattr(serve_samples, "start_api_server", start)
    monkeypatch.setattr(serve_samples, "wait_for_api", Mock())
    monkeypatch.setattr(serve_samples, "stop_api_server", Mock())
    monkeypatch.setattr(serve_samples, "serve_samples", serve)

    main()

    start.assert_called_once_with(host="localhost", port=9123)
    settings = serve.call_args.kwargs["settings"]
    assert settings.api_host == "localhost"
    assert settings.api_port == 9123


@pytest.mark.unit
def test_main_stops_server_when_serving_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that API process is stopped even if serving fails."""

    mock_process = Mock()

    args = Namespace(
        use_case="binary_uc",
        input_csv="inference.csv",
        input_parquet=None,
        sample_size=100,
        random_state=42,
        monitoring_random_state=None,
        timestamp=None,
        drop_columns=[],
        host="localhost",
        port=8000,
        reload=False,
        model_name=None,
        model_version=None,
        model_manifest=None,
    )

    parser = Mock()
    parser.parse_args.return_value = args

    monkeypatch.setattr(
        "mlkit.serving.serve_samples.configure_logging",
        Mock(),
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.ServingSettings",
        Mock(),
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.custom_parser",
        Mock(return_value=parser),
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.start_api_server",
        Mock(return_value=mock_process),
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.wait_for_api",
        Mock(),
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.serve_samples",
        Mock(side_effect=RuntimeError("boom")),
    )

    stop_api_server_mock = Mock()
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.stop_api_server",
        stop_api_server_mock,
    )

    import pytest

    with pytest.raises(RuntimeError, match="boom"):
        main()

    stop_api_server_mock.assert_called_once_with(mock_process)


@pytest.mark.unit
def test_main_rejects_manifest_and_model_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = Mock()

    parser.parse_args.return_value = Namespace(
        use_case="binary_uc",
        input_csv="inference.csv",
        sample_size=100,
        random_state=42,
        timestamp=None,
        drop_columns=[],
        host="localhost",
        port=8000,
        reload=False,
        model_name="model",
        model_version=1,
        model_manifest=Path("manifest.json"),
    )

    parser.error.side_effect = SystemExit

    monkeypatch.setattr(
        "mlkit.serving.serve_samples.custom_parser",
        Mock(return_value=parser),
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.ServingSettings",
        Mock(),
    )
    monkeypatch.setattr(
        "mlkit.serving.serve_samples.configure_logging",
        Mock(),
    )

    with pytest.raises(SystemExit):
        main()

    parser.error.assert_called_once()
