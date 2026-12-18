import copy

import pytest

from forest_disturbance.config import load_config, save_config
from scripts.nested_filter_c import outer_predictions
from scripts.train_filter_folds import CONFIG, prediction_file, train_run, validate_training_config


def saved_config(seed=0, validation=0, outer=None):
    config = load_config(CONFIG)
    config["seed"] = seed
    config["data"]["fold"] = validation
    if outer is not None:
        config["data"].update(
            validation_fold=validation,
            excluded_folds=[outer],
            training_folds=[f for f in range(5) if f not in (outer, validation)],
        )
    return config


@pytest.mark.parametrize("outer", [None, 4])
def test_matching_outer_or_inner_run_can_be_reused_or_resumed(tmp_path, monkeypatch, outer):
    config = saved_config(seed=1, validation=2, outer=outer)
    save_config(config, tmp_path / "config.yaml")
    checkpoint = tmp_path / "checkpoints/last.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    commands = []
    monkeypatch.setattr("subprocess.run", lambda command, check: commands.append(command))
    export = prediction_file(config)
    train_run(CONFIG, tmp_path, export, seed=1, validation=2, outer=outer)
    assert commands[0][commands[0].index("--ckpt-path") + 1] == str(checkpoint)
    (tmp_path / export).parent.mkdir()
    (tmp_path / export).touch()
    commands.clear()
    train_run(CONFIG, tmp_path, export, seed=1, validation=2, outer=outer)
    assert commands == []


@pytest.mark.parametrize("field", ["sensors", "model", "seed", "split", "optimizer", "epochs"])
def test_completed_run_with_different_inputs_or_recipe_is_rejected(tmp_path, monkeypatch, field):
    config = saved_config()
    if field == "sensors":
        config["data"]["sensors"] = ["s2"]
    elif field == "model":
        config["model"]["weather_history_years"] = 1
    elif field == "seed":
        config["seed"] = 2
    elif field == "split":
        config["data"]["training_folds"] = [0, 1, 2]  # includes the test fold
    elif field == "optimizer":
        config["optimizer"]["lr"] *= 2
    else:
        config["trainer"]["max_epochs"] = 10
    save_config(config, tmp_path / "config.yaml")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/last.ckpt").touch()
    prediction = prediction_file(load_config(CONFIG))
    (tmp_path / prediction).parent.mkdir()
    (tmp_path / prediction).touch()
    monkeypatch.setattr(
        "subprocess.run", lambda *a, **k: pytest.fail("must reject before training")
    )
    with pytest.raises(ValueError):
        train_run(CONFIG, tmp_path, prediction, seed=0, validation=0)


def test_explicit_four_fold_config_and_relocated_io_keep_same_recipe():
    expected = load_config(CONFIG)
    saved = saved_config()
    saved["data"].update(training_folds=[1, 2, 3, 4], validation_fold=0, root="/relocated/data")
    saved["training"]["gpu_allocator_limit_gib"] = 40
    validate_training_config(saved, expected, seed=0, validation=0)
    wrong = copy.deepcopy(saved)
    wrong["data"]["training_folds"] = [1, 2, 3]
    with pytest.raises(ValueError, match="split"):
        validate_training_config(wrong, expected, seed=0, validation=0)


def test_outer_scoring_rejects_radar_models_for_an_optical_config(tmp_path):
    for fold in range(5):
        run = tmp_path / f"fold_{fold}"
        run.mkdir()
        save_config(saved_config(validation=fold), run / "config.yaml")
    optical = load_config("configs/hourly_weather_multiyear_s2.yaml")
    with pytest.raises(ValueError, match="sensors"):
        outer_predictions(tmp_path, 0, prediction_file(optical), reference=optical)
