"""Create prediction API applications for selected use cases."""

import logging
import os
import traceback
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime
from time import perf_counter
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from mlkit.config import ServingSettings, configure_logging
from mlkit.serving.model_loader import load_model
from mlkit.serving.prediction_logger import PredictionLogger
from mlkit.serving.predictor import Predictor
from mlkit.serving.schemas import prediction_response_schema
from mlkit.tracking import TrainingManifest
from mlkit.use_cases import UseCase, get_use_case

configure_logging()

logger = logging.getLogger(__name__)


def create_app(use_case: UseCase) -> FastAPI:
    """Create an API application for an explicitly selected use case.

    Args:
        use_case: Contract defining request and prediction response schemas.

    Returns:
        Configured FastAPI application.
    """
    request_model = use_case.feature_schema
    response_model = prediction_response_schema(use_case=use_case)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        """Initialize serving state and attempt to load the predictor.

        Args:
            application: FastAPI application whose state is initialized.

        Yields:
            Control to the running application after initialization.
        """
        settings = ServingSettings()
        application.state.predictor = None
        application.state.settings = settings

        try:
            manifest = (
                TrainingManifest.read(settings.model_manifest)
                if settings.model_manifest is not None
                else None
            )
            application.state.predictor = Predictor(
                load_model(use_case=use_case, manifest=manifest, settings=settings)
            )

            application.state.prediction_logger = PredictionLogger(
                prediction_log_path=settings.prediction_log_path,
                error_log_path=settings.error_log_path,
                log_features=settings.log_features,
                use_case=application.state.predictor.use_case,
            )
            logger.info("Serving predictor loaded for use case '%s'.", use_case.name)
        except Exception:
            logger.exception("Serving predictor failed to load during startup.")
        yield

    application = FastAPI(lifespan=lifespan)
    application.state.use_case = use_case

    @application.middleware("http")
    async def add_request_id(request: Request, call_next):
        """Attach a request ID to application state and the response.

        Args:
            request: Incoming HTTP request.
            call_next: Middleware callable that processes the request.

        Returns:
            Response with the configured request ID header.
        """
        request_id_header = request.app.state.settings.request_id_header
        request_id = request.headers.get(
            key=request_id_header,
            default=str(uuid4()),
        )
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers[request_id_header] = request_id
        return response

    @application.get("/health")
    def health() -> JSONResponse:
        """Return the process liveness status."""
        return JSONResponse(status_code=200, content={"status": "healthy"})

    @application.get("/ready")
    def ready(request: Request) -> JSONResponse:
        """Return whether the serving predictor is ready.

        Args:
            request: Request providing access to application state.

        Returns:
            A 200 response when ready, or 503 if the predictor is unavailable.
        """
        if request.app.state.predictor is None:
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        return JSONResponse(status_code=200, content={"status": "ready"})

    def predict(
        request: Request,
        features: BaseModel,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Predict a target value for one validated use-case input.

        Args:
            request: Request providing application state and request ID.
            features: Validated features for the selected use case.
            timestamp: Optional timestamp associated with the prediction.

        Returns:
            Prediction value, timestamp, model metadata, and class
            probabilities when available.

        Raises:
            HTTPException: If the serving predictor is unavailable.
        """
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(status_code=503, detail="Service is not ready.")

        prediction_logger: PredictionLogger = request.app.state.prediction_logger
        request_id = request.state.request_id
        start = perf_counter()
        try:
            prediction = predictor.predict(
                features=features,
                timestamp=timestamp,
            )
            latency_ms = round(number=(perf_counter() - start) * 1000, ndigits=2)
            prediction_logger.log_prediction(
                request_id=request_id,
                latency_ms=latency_ms,
                prediction=prediction,
                features=features,
            )
            logger.info(
                "Prediction completed.",
                extra={"request_id": request_id, "latency_ms": latency_ms},
            )
            return prediction.to_response(
                time_column=predictor.use_case.event_time_column
            )
        except Exception as exc:
            latency_ms = round(number=(perf_counter() - start) * 1000, ndigits=2)
            try:
                prediction_logger.log_error(
                    request_id=request_id,
                    latency_ms=latency_ms,
                    predictor=predictor,
                    exception=exc,
                    traceback_text=traceback.format_exc(),
                    features=features,
                )
            except Exception:
                logger.exception("Failed to persist prediction error event.")
            logger.exception(
                "Prediction request failed.",
                extra={"request_id": request_id},
            )
            raise

    predict.__annotations__["features"] = request_model
    application.post("/predict", response_model=response_model)(predict)

    return application


def create_app_from_environment() -> FastAPI:
    """Create the API using the required ``USE_CASE`` environment setting.

    Returns:
        Configured FastAPI application.

    Raises:
        ValueError: If USE_CASE is missing or does not identify a use case.
    """
    use_case_name = os.environ.get("USE_CASE")
    if not use_case_name:
        raise ValueError("USE_CASE must name a registered use case before serving.")
    return create_app(use_case=get_use_case(name=use_case_name))
