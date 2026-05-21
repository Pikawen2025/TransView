import tempfile
from pathlib import Path
from src.config.loader import load_config, save_config


def test_load_default_config():
    config = load_config()
    assert "pipeline" in config
    assert "display" in config
    assert config["pipeline"]["translation"]["target_lang"] == "zh-CN"


def test_save_and_reload():
    config = load_config()
    config["display"]["font_size"] = 24
    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
        save_config(config, Path(f.name))
        reloaded = load_config(Path(f.name))
    assert reloaded["display"]["font_size"] == 24
