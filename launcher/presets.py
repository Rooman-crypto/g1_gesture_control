"""presets.json: named sets of arguments, shared by all computers through git."""

import json

from launcher.command import PROJECT_DIR

PRESETS_PATH = PROJECT_DIR / "presets.json"
BUILT_IN = {  # used until the first preset is saved or deleted
    "Teleoperation": {
        "mode": "robot",
        "hanging": True,
        "policy": "policies/v4.onnx",
        "imu-pitch": "3.0",
        "speed": "1.0",
    },
    "Simulation": {
        "mode": "sim",
        "policy": "policies/v4.onnx",
        "imu-pitch": "0.0",
        "speed": "1.0",
    },
}


def load_presets(path=PRESETS_PATH):
    """{preset name: {argument: value}}. A broken file is set aside, not lost."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and all(isinstance(v, dict) for v in data.values()):
            return data
    except OSError:  # no file yet
        return dict(BUILT_IN)
    except ValueError:
        pass
    broken = path.with_name("presets_broken.json")
    print(f"{path.name} can't be read: moved to {broken.name}, using the built-in presets")
    path.replace(broken)
    return dict(BUILT_IN)


def save_presets(presets, path=PRESETS_PATH):
    path.write_text(json.dumps(presets, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8", newline="\n")
