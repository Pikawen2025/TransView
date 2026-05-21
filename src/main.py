import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.loader import load_config
from src.ui.app import TranslatorApp


def main():
    config = load_config()
    app = TranslatorApp(config)
    app.run()


if __name__ == "__main__":
    main()
