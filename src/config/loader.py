from pathlib import Path
import yaml

_DEFAULT_CONFIG = Path(__file__).parent / "config.yaml"


def load_config(path: Path | None = None) -> dict:
    config_path = path or _DEFAULT_CONFIG
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(config: dict, path: Path | None = None) -> None:
    config_path = path or _DEFAULT_CONFIG
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
