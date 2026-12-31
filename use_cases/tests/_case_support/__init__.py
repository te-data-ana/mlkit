"""Shared data and fixtures for tests split across testing levels."""

from pathlib import Path

import numpy as np
import pandas as pd
from use_cases.b_demand import B_DEMAND_USE_CASE
from use_cases.b_demand.preparation import B_DEMAND_PREPARATION
from use_cases.diabetes import DiabetesInputFeatures
from use_cases.iot_network import IotnwInputFeatures
from use_cases.news_pop import NewsPopInputFeatures
from use_cases.parkinsons import ParkinsonsInputFeatures
from use_cases.traffic import TRAFFIC_USE_CASE
from use_cases.traffic.preparation import TRAFFIC_PREPARATION

from mlkit.config.settings import RuntimeSettings


def b_demand_snapshot(path: Path, periods: int = 3) -> pd.DatetimeIndex:
    times = pd.date_range("2018-01-01 22:00", periods=periods, freq="h")
    i = np.arange(periods)
    features = pd.DataFrame(
        {
            "Date": times.strftime("%d/%m/%Y"),
            "Hour": times.hour,
            "Rented Bike Count": i % 100,
            "Temperature": i / 100 - 5,
            "Humidity": 40,
            "Wind speed": 2.0,
            "Visibility": 1500,
            "Dew point temperature": -8.0,
            "Solar Radiation": 0.0,
            "Rainfall": 0.0,
            "Snowfall": 0.0,
            "Seasons": np.array(["Winter", "Spring", "Summer", "Autumn"])[i % 4],
            "Holiday": np.where(i % 2, "Holiday", "No Holiday"),
        }
    )
    features.to_parquet(path / "features.parquet")
    pd.DataFrame({"Functioning Day": np.where(i % 2, "Yes", "No")}).to_parquet(
        path / "targets.parquet"
    )
    return times


def b_demand_prepare(path: Path) -> pd.DataFrame:
    from mlkit.forecasting.preparation_pipeline import prepare_uci_forecasting_snapshot

    prepare_uci_forecasting_snapshot(
        snapshot_dir=path,
        dataset_name="b_demand/prepared",
        use_case=B_DEMAND_USE_CASE,
        preparation=B_DEMAND_PREPARATION,
        settings=RuntimeSettings(project_root=path),
    )
    return (
        pd.read_parquet(path / "data/b_demand/prepared")
        .drop(columns=["year", "month"])
        .sort_values("date_time")
        .reset_index(drop=True)
    )


def bikerent_record() -> dict[str, int | float]:
    return {
        "season": 1,
        "mnth": 1,
        "hr": 8,
        "holiday": 0,
        "weekday": 6,
        "workingday": 0,
        "weathersit": 1,
        "temp": 0.24,
        "atemp": 0.2879,
        "hum": 0.81,
        "windspeed": 0.0,
    }


def concrete_record() -> dict[str, float]:
    return {
        "cement": 540.0,
        "blast_furnace_slag": 142.5,
        "fly_ash": 0.0,
        "water": 162.0,
        "superplasticizer": 2.5,
        "coarse_aggregate": 1040.0,
        "fine_aggregate": 676.0,
        "age": 28,
    }


def diabetes_record() -> dict[str, int]:
    """Return one valid normalized feature record."""
    record = {name: 0 for name in DiabetesInputFeatures.model_fields}
    record.update(bmi=25, gen_hlth=1, age=1, education=1, income=1)
    return record


def iot_network_record() -> dict[str, int | float | str]:
    values: dict[str, int | float | str] = {}
    for name, field in IotnwInputFeatures.model_fields.items():
        if field.annotation is int:
            values[name] = 1
        elif field.annotation is float:
            values[name] = 1.25
        else:
            values[name] = "tcp" if name == "proto" else "-"
    return values


def mushroom_record() -> dict[str, object]:
    return {
        "cap_diameter": 3.5,
        "cap_shape": "x",
        "cap_surface": None,
        "cap_color": "n",
        "does_bruise_or_bleed": "f",
        "gill_attachment": None,
        "gill_spacing": None,
        "gill_color": "w",
        "stem_height": 5.0,
        "stem_width": 8.0,
        "stem_root": None,
        "stem_surface": None,
        "stem_color": "w",
        "veil_type": None,
        "veil_color": None,
        "has_ring": "f",
        "ring_type": None,
        "spore_print_color": None,
        "habitat": "d",
        "season": "a",
    }


def news_pop_record() -> dict[str, float]:
    return {name: 0.0 for name in NewsPopInputFeatures.model_fields}


def parkinsons_record() -> dict[str, float | int]:
    return {
        name: (70 if name == "age" else 0 if name == "sex" else 0.1)
        for name in ParkinsonsInputFeatures.model_fields
    } | {"test_time": -1.0}


def productivity_record() -> dict[str, str | float | int | None]:
    return {
        "department": "sweing",
        "day": "Thursday",
        "team": 1,
        "targeted_productivity": 0.8,
        "smv": 20.0,
        "wip": None,
        "over_time": 120,
        "incentive": 10,
        "idle_time": 0.5,
        "idle_men": 2,
        "no_of_style_change": 0,
        "no_of_workers": 45.5,
    }


def students_record() -> dict[str, int | float]:
    return {
        "marital_status": 1,
        "application_mode": 1,
        "application_order": 1,
        "course": 33,
        "daytime_evening_attendance": 1,
        "previous_qualification": 1,
        "previous_qualification_grade": 120.5,
        "nacionality": 1,
        "mothers_qualification": 1,
        "fathers_qualification": 1,
        "mothers_occupation": 0,
        "fathers_occupation": 0,
        "admission_grade": 130.0,
        "displaced": 0,
        "educational_special_needs": 0,
        "debtor": 0,
        "tuition_fees_up_to_date": 1,
        "gender": 0,
        "scholarship_holder": 0,
        "age_at_enrollment": 20,
        "international": 0,
        "curricular_units_1st_sem_credited": 0,
        "curricular_units_1st_sem_enrolled": 5,
        "curricular_units_1st_sem_evaluations": 5,
        "curricular_units_1st_sem_approved": 4,
        "curricular_units_1st_sem_grade": 13.25,
        "curricular_units_1st_sem_without_evaluations": 0,
        "curricular_units_2nd_sem_credited": 0,
        "curricular_units_2nd_sem_enrolled": 5,
        "curricular_units_2nd_sem_evaluations": 5,
        "curricular_units_2nd_sem_approved": 4,
        "curricular_units_2nd_sem_grade": 14.75,
        "curricular_units_2nd_sem_without_evaluations": 0,
        "unemployment_rate": 10.1,
        "inflation_rate": -0.5,
        "gdp": -1.2,
    }


def students_frame(rows: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    frame = pd.DataFrame([students_record()] * rows)
    frame["age_at_enrollment"] = rng.integers(17, 40, rows)
    frame["course"] = rng.choice([33, 171, 8014], rows)
    frame["application_mode"] = rng.choice([1, 2, 5], rows)
    frame["marital_status"] = rng.choice([1, 2, 3], rows)
    frame["gender"] = rng.integers(0, 2, rows)
    frame["admission_grade"] = rng.uniform(95, 190, rows)
    frame["curricular_units_1st_sem_grade"] = rng.uniform(0, 20, rows)
    frame["curricular_units_2nd_sem_grade"] = rng.uniform(0, 20, rows)
    frame["inflation_rate"] = rng.uniform(-1, 3, rows)
    frame["target"] = np.arange(rows) % 3
    return frame


def traffic_snapshot(path: Path, *, gap: int = 0) -> pd.DatetimeIndex:
    times = pd.date_range("2018-01-01", periods=500, freq="h")
    frame = pd.DataFrame(
        {
            "date_time": times,
            "temp": 280.0,
            "clouds_all": 40.0,
            "traffic_volume": np.arange(len(times)),
        }
    )
    if gap:
        frame = frame.drop(index=range(10, 10 + gap))
    frame.drop(columns="traffic_volume").to_parquet(path / "features.parquet")
    frame[["traffic_volume"]].to_parquet(path / "targets.parquet")
    return times


def traffic_prepare(
    path: Path, cutoff: pd.Timestamp, *, max_target_gap: int | None = None
) -> pd.DataFrame:
    from mlkit.forecasting.oracle import prepare_oracle_future
    from mlkit.forecasting.preparation_pipeline import prepare_uci_forecasting_snapshot

    settings = RuntimeSettings(project_root=path)
    prepare_uci_forecasting_snapshot(
        snapshot_dir=path,
        dataset_name="traffic/prepared",
        use_case=TRAFFIC_USE_CASE,
        preparation=TRAFFIC_PREPARATION,
        max_target_gap=max_target_gap,
        settings=settings,
    )
    prepare_oracle_future(
        dataset_name="traffic/prepared",
        output_path=path / "future.parquet",
        cutoff=cutoff.isoformat(),
        use_case=TRAFFIC_USE_CASE,
        settings=settings,
    )
    result = pd.read_parquet(path / "data/traffic/prepared").drop(
        columns=["year", "month"]
    )
    return result.sort_values("date_time").reset_index(drop=True)


def traffic_history() -> pd.DataFrame:
    count = 600
    return pd.DataFrame(
        {
            "station": "i94_westbound_301",
            "date_time": pd.date_range("2018-01-01", periods=count, freq="h"),
            "traffic_volume": np.arange(count) % 200,
            "temp": 280 + np.sin(np.arange(count) / 24),
            "clouds_all": np.arange(count) % 100,
        }
    )


def winequal_record() -> dict[str, float | str]:
    return {
        "fixed_acidity": 7.4,
        "volatile_acidity": 0.7,
        "citric_acid": 0.0,
        "residual_sugar": 1.9,
        "chlorides": 0.076,
        "free_sulfur_dioxide": 11.5,
        "total_sulfur_dioxide": 34.0,
        "density": 0.9978,
        "p_h": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4,
        "color": "red",
    }
