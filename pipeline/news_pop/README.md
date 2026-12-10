# Online news popularity pipeline

[All pipelines](../README.md) | [Data layout](../../data/news_pop/README.md)

This demonstration predicts social media shares from article statistics and
historical keyword and reference statistics. Random article splits do not
establish prospective performance; some historical statistics might not be
available when a prediction is made.

```bash
uv run dvc repro pipeline/news_pop/dvc.yaml
uv run dvc repro pipeline/news_pop/monitoring/dvc.yaml
```

The model uses a `log1p` target transform; predictions are continuous and on
the original share scale, not clipped. Monitoring replays 100 held-out
records through the API with feature logging enabled. Its timestamps and
traffic are simulated, not evidence of production drift.

Fernandes et al. (2015), [Online News Popularity](https://doi.org/10.24432/C5NS3V),
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
