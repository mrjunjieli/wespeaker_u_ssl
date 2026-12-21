"""YAML config loader and override helpers."""
from __future__ import annotations

from collections.abc import Mapping
import copy
import os
from pathlib import Path
import re
from typing import Any

import yaml

_ENV_DEFAULT_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env_values(obj: Any) -> Any:
    if isinstance(obj, str):
        return _ENV_DEFAULT_RE.sub(
            lambda m: os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else m.group(0)),
            obj,
        )
    if isinstance(obj, list):
        return [_expand_env_values(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _expand_env_values(v) for k, v in obj.items()}
    return obj


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config YAML not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config YAML {p} must decode to a mapping")
    return _expand_env_values(data)


def apply_dotted_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply CLI ``key.subkey=value`` overrides parsed via ``yaml.safe_load``."""
    out = copy.deepcopy(cfg)
    if not overrides:
        return out
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be 'key.subkey=value', got {item!r}")
        key_path, raw_val = item.split("=", 1)
        val = yaml.safe_load(raw_val)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Empty override key in {item!r}")
        cur = out
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = val
    return out
