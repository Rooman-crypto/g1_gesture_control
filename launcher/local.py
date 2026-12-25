"""launcher_local.json: what belongs to this computer, not to the project (not in git)."""

import json

from launcher.command import PROJECT_DIR

LOCAL_PATH = PROJECT_DIR / "launcher_local.json"
LOCAL_FIELDS = ("iface", "camera", "resolution", "host")  # the arguments that differ between computers


def load_local(path=LOCAL_PATH):
    """The saved values; a missing or broken file gives {} (= use the defaults)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {key: value for key, value in data.items()
            if key in LOCAL_FIELDS + ("language", "preset") and isinstance(value, str)}


def save_local(values, path=LOCAL_PATH):
    """Add these values to the file. Not being able to save must not stop anything."""
    try:
        path.write_text(json.dumps({**load_local(path), **values}, indent=2, ensure_ascii=False)
                        + "\n", encoding="utf-8")
    except OSError as error:
        print(f"Could not save {path.name}: {error}")
