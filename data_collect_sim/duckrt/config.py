"""Config loading. Relative paths in configs resolve against the data_collect_sim root.

Robot selection: configs/sim.yaml holds the robot-independent runtime settings and names the
default robot; configs/robots/<robot>.yaml (model, physics, actuator, observation, policy roles)
is deep-merged over it by load_sim_cfg(). The active robot is, in order: the `robot` argument,
the DUCKRT_ROBOT environment variable (set by every script's --robot flag via set_robot(), so
worker processes inherit it), sim.yaml `default_robot`.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
OUTPUT_DIR = ROOT / "outputs"
ROBOT_DIR = CONFIG_DIR / "robots"
ROBOT_ENV = "DUCKRT_ROBOT"


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(resolve(path)) as f:
        return yaml.safe_load(f)


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def available_robots() -> list[str]:
    return sorted(p.stem for p in ROBOT_DIR.glob("*.yaml"))


def set_robot(name: str | None) -> None:
    """Make `name` the active robot for this process and its children (scripts' --robot)."""
    if name is None:
        return
    if name not in available_robots():
        raise SystemExit(f"unknown robot {name!r}; configs/robots/ has {available_robots()}")
    os.environ[ROBOT_ENV] = name


def active_robot(path: str | Path = CONFIG_DIR / "sim.yaml") -> str:
    return os.environ.get(ROBOT_ENV) or load_yaml(path)["default_robot"]


def load_sim_cfg(path: str | Path = CONFIG_DIR / "sim.yaml", robot: str | None = None) -> dict[str, Any]:
    """sim.yaml deep-merged with configs/robots/<robot>.yaml. The merged dict has no
    `default_robot` key and gains `robot_name`."""
    base = load_yaml(path)
    name = robot or os.environ.get(ROBOT_ENV) or base["default_robot"]
    base.pop("default_robot", None)
    rpath = ROBOT_DIR / f"{name}.yaml"
    if not rpath.exists():
        raise FileNotFoundError(f"robot config {rpath} not found (available: {available_robots()})")
    cfg = deep_merge(base, load_yaml(rpath))
    cfg["robot_name"] = name
    return cfg


def add_robot_arg(parser) -> None:
    """--robot for every script (default: sim.yaml default_robot)."""
    parser.add_argument("--robot", default=None, choices=available_robots(),
                        help="robot config in configs/robots/ (default: configs/sim.yaml default_robot)")


def load_camera_cfg(robot: str | None = None) -> dict[str, Any]:
    """configs/camera.yaml, with the robot config's optional `camera:` section merged over it."""
    cam = load_yaml(CONFIG_DIR / "camera.yaml")
    rcfg = load_sim_cfg(robot=robot)
    return deep_merge(cam, rcfg.get("camera") or {})


def output_dir(*parts: str) -> Path:
    d = OUTPUT_DIR.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def robot_output_dir(*parts: str) -> Path:
    """outputs/<parts> for the default robot (unchanged paths), outputs/<robot>/<parts> otherwise."""
    name = active_robot()
    if name == load_yaml(CONFIG_DIR / "sim.yaml")["default_robot"]:
        return output_dir(*parts)
    return output_dir(name, *parts)


def role_card(role: str, robot: str | None = None) -> str | None:
    """Card name the robot config assigns to a switcher role (runtime.policies)."""
    return load_sim_cfg(robot=robot)["runtime"]["policies"].get(role)
