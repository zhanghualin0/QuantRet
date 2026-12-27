"""Flat ``key: value`` configuration files."""

from __future__ import annotations

from pathlib import Path

from .model import QuantRetConfig

MODEL_KEYS = tuple(QuantRetConfig.__dataclass_fields__)


def parse_scalar(value: str):
    value = value.strip()
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value in {"null", "None", ""}:
        return None
    if value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def load_config(path: str | Path) -> dict:
    """Read a flat ``key: value`` YAML file."""
    config = {}
    for line_no, raw in enumerate(Path(path).read_text().splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"{path}:{line_no}: expected 'key: value'")
        key, value = line.split(":", 1)
        config[key.strip()] = parse_scalar(value)
    return config


def model_config_from(config: dict) -> QuantRetConfig:
    return QuantRetConfig(**{key: config[key] for key in MODEL_KEYS if key in config})
