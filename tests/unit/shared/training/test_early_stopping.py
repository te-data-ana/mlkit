from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from mlkit.config.schemas import (
    EarlyStoppingConfig,
)
from mlkit.models import IdentityFeatureBuilder, build_model_pipeline
from mlkit.training.early_stopping import stopping_metadata, with_early_stopping
from mlkit.use_cases import UseCase


@pytest.mark.unit
@pytest.mark.filterwarnings(
    "ignore:'force_all_finite' was renamed",
)
@pytest.mark.parametrize(
    "params",
    [{"metric": "auc"}, {"boosting_type": "dart"}, {"early_stopping_round": 3}],
)
def test_early_stopping_rejects_conflicting_parameters(
    regression_use_case: UseCase, params: dict[str, Any]
) -> None:
    X = pd.DataFrame({"amount": range(40), "cycle": range(40)})
    pipeline = with_early_stopping(
        pipeline=build_model_pipeline(
            model=LGBMRegressor(n_jobs=1, **params),
            feature_builder=IdentityFeatureBuilder(),
        ),
        use_case=regression_use_case,
        config=EarlyStoppingConfig(),
        random_state=7,
    )
    with pytest.raises(ValueError, match="conflicts|dart"):
        pipeline.fit(
            X, np.arange(40), split_metadata=stopping_metadata(regression_use_case, X)
        )
