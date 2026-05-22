from pathlib import Path
import yaml

_DEFAULT_CONFIG = Path(__file__).parent / "config.yaml"
_LOCAL_CONFIG = Path(__file__).parent / "config.local.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Path | None = None) -> dict:
    config_path = path or _DEFAULT_CONFIG
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if _LOCAL_CONFIG.exists():
        with open(_LOCAL_CONFIG, "r", encoding="utf-8") as f:
            local = yaml.safe_load(f)
        config = _deep_merge(config, local)
    return config


def save_config(config: dict, path: Path | None = None) -> None:
    config_path = path or _DEFAULT_CONFIG
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
