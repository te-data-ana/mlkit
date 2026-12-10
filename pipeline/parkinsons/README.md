# Parkinson's telemonitoring pipeline

[All pipelines](../README.md) | [Data layout](../../data/parkinsons/README.md)

**Research demonstration only; not a clinical or diagnostic tool.** This
example predicts interpolated total UPDRS scores using age, sex, time since
recruitment, and voice measures. The second target, motor UPDRS, is excluded
from model inputs. The 42 subjects contribute repeated recordings.

```bash
uv run dvc repro pipeline/parkinsons/dvc.yaml
uv run dvc repro pipeline/parkinsons/monitoring/dvc.yaml
```

Fit, validation, test, monitoring, and tuning folds hold out whole subjects.
Group allocation uses requested fractions of subjects, so the resulting row
fractions can differ. This evaluates unseen-subject generalization, not future
recordings from known subjects.

Monitoring replays 100 records through the API and enables feature logging.
It drops subject IDs and targets before sending requests. The traffic and
timestamps are simulated, not evidence of production drift.

Tsanas and Little (2009), [Parkinsons Telemonitoring](https://doi.org/10.24432/C5ZS3N),
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
