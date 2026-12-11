"""Settings remembered between runs (settings.json in the project folder).
For now only the player's IP address: give --host once, it is used after that."""

import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the project folder
SETTINGS_PATH = os.path.join(HERE, "settings.json")


def load():
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(data):
    with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
