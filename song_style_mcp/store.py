"""Tiny JSON style library so profiles can be saved, reloaded and blended."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

LIB_PATH = Path(os.environ.get("SONG_STYLE_LIBRARY", Path.home() / ".song_style_mcp" / "styles.json"))


def _load() -> dict:
    if LIB_PATH.exists():
        return json.loads(LIB_PATH.read_text())
    return {}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "untitled"


def save(name: str, profile: dict) -> str:
    lib = _load()
    key = _slug(name)
    profile = dict(profile, name=name)
    lib[key] = profile
    LIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    LIB_PATH.write_text(json.dumps(lib, indent=2))
    return key


def get(name: str) -> dict | None:
    return _load().get(_slug(name))


def list_all() -> list[dict]:
    out = []
    for k, p in _load().items():
        m = p.get("measured", {})
        h = p.get("heard", {})
        out.append({"id": k, "name": p.get("name"), "tempo_bpm": m.get("tempo_bpm"), "key": m.get("key"), "genre": h.get("genre")})
    return out


def delete(name: str) -> bool:
    lib = _load()
    if _slug(name) in lib:
        del lib[_slug(name)]
        LIB_PATH.write_text(json.dumps(lib, indent=2))
        return True
    return False
