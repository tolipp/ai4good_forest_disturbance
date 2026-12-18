from forest_disturbance.config import load_config
from forest_disturbance.data.hourly_weather import SNAPSHOT_DIM, summary_dim
from forest_disturbance.models.hourly_weather import HourlyWeatherTransformer


def test_three_year_model_and_seed_configs_inherit_the_fixed_recipe():
    base = load_config("configs/hourly_weather_multiyear.yaml")
    seed1 = load_config("configs/hourly_weather_multiyear_seed1.yaml")
    seed2 = load_config("configs/hourly_weather_multiyear_seed2.yaml")
    assert base["model"]["weather_history_years"] == 3
    assert base["trainer"]["max_epochs"] == 20
    assert seed1["seed"] == 1 and seed2["seed"] == 2
    for key in ("model", "optimizer", "trainer", "training", "evaluation"):
        assert seed1[key] == seed2[key] == base[key]


def test_release_model_accepts_three_year_weather_width():
    config = load_config("configs/hourly_weather_multiyear.yaml")
    model = HourlyWeatherTransformer(
        7, **{key: value for key, value in config["model"].items() if key != "name"}
    )
    assert SNAPSHOT_DIM + summary_dim(3) == 191
    assert model.weather_mlp[0].in_features == 191
