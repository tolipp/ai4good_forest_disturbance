"""Load a YAML config and apply command-line overrides.

    config = load_config("configs/statistical_mlp.yaml", ["data.fold=1", "trainer.max_epochs=3"])
    config["data"]["fold"]  # -> 1

* `extends: filename.yaml` inherits one parent, relative to this config file.
* Overrides use dots for nesting; values are parsed as YAML (`3` -> int, `[s1,s2]` -> list).
* `${NAME}` inside a string is replaced by the environment variable NAME.
"""

import os
from pathlib import Path

import yaml


def load_config(path: str | Path, overrides: list[str] = ()) -> dict:
    config = _read_config(Path(path))
    for override in overrides:
        key, value = override.split("=", 1)
        *parents, leaf = key.split(".")
        node = config
        for part in parents:
            node = node[part]
        node[leaf] = yaml.safe_load(value)
    return _expand_env(config)


def _merge(base: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _read_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    parent = config.pop("extends", None)
    return _merge(_read_config(path.parent / parent), config) if parent else config


def _expand_env(node):
    if isinstance(node, dict):
        return {key: _expand_env(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_expand_env(value) for value in node]
    if isinstance(node, str):
        return os.path.expandvars(node)
    return node


def save_config(config: dict, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False))
