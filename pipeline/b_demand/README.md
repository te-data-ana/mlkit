# Weekly Seoul bike demand forecasting

This example forecasts 168 hourly expected bike rental counts for Seoul. UCI
labels `Rented Bike Count` as a feature and `Functioning Day` as a target;
preparation deliberately uses the former as the forecasting target and the
latter as a dynamic covariate. The history retains zero-demand hours and
non-functioning periods.

The model uses temperature and dew-point temperature (Celsius), humidity
(percent), wind speed (m/s), visibility (10 m), solar radiation (MJ/m2),
rainfall (mm), snowfall (cm), four season indicators, holiday and functioning
day indicators. It also uses hourly and weekday features, daily and weekly
Fourier terms, target lags and rolling means, weekly differencing and local
standardization. A weekly seasonal-naive forecast provides a baseline.

UCI supplies observed weather and realized functioning status, not forecasts.
Rolling validation, tuning and held-out prediction use observed future
covariates as an **evaluation-only oracle**; their metrics do not measure
operational forecast skill. The oracle excludes rental counts. Operational
prediction requires independently available future weather and a functioning
schedule known at the forecast origin, as well as future season and holiday
indicators, for every hour. Realized future closures are not a known schedule.

Preparation combines the source date and hour into a timezone-naive timestamp,
rejects duplicate timestamps and unknown categories, and audits the data
without imputing gaps. Training rejects missing values and timestamp gaps.
The default training history ends on 2018-11-23 23:00; the next week is
reserved for prediction. A changed UCI snapshot may require new dates.
The preset uses 12 weekly validation windows 18 days apart, from May through
November 2018, and four earlier tuning windows with 128 trials. The one-year
source does not permit full-year validation while retaining the tuning and
training history. These settings require substantially more computation than a
small tuning run.

```bash
uv sync --extra datasets
uv run dvc repro pipeline/b_demand/dvc.yaml
```

See the [forecasting guide](../../docs/forecasting.md) for shared behavior.
Source: Easwaramoorthy (2020), *Seoul Bike Sharing Demand*, UCI Machine
Learning Repository, [doi:10.24432/C5F62R](https://doi.org/10.24432/C5F62R),
CC BY 4.0.
