"""Public exports for model catalogs, factories, and feature builders."""

from .catalog import MODEL_CATALOG
from .factory import create_model
from .features import IdentityFeatureBuilder
from .pipelines import build_model_pipeline
from .preprocessing import create_preprocessor

__all__ = [
    "MODEL_CATALOG",
    "IdentityFeatureBuilder",
    "build_model_pipeline",
    "create_model",
    "create_preprocessor",
]
