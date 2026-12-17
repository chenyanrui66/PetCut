"""Resolve paths in prepared indexes and experiment configs without relying on cwd."""
import json
import os
from pathlib import Path

from petcut.paths import ROOT

DATASETS = {"ox": "Oxford", "coco": "MultiPet"}


def stored_path(path, directory):
    """Keep paths relative to the owning JSON when both move together."""
    path, directory = Path(path).resolve(), Path(directory).resolve()
    if path.is_relative_to(directory) or (
        path.is_relative_to(ROOT) and directory.is_relative_to(ROOT)
    ):
        return Path(os.path.relpath(path, directory)).as_posix()
    # External inputs may be on another drive and stay put across project moves.
    return str(path)


def stored_roots(roots, directory):
    return {key: stored_path(path, directory) for key, path in roots.items()}


def resolve_roots(values, directory, project):
    roots = {}
    for key, value in values.items():
        path = Path(value)
        if path.is_absolute() and key in DATASETS:
            # Only relocate legacy default layouts. Never guess external dataset paths.
            suffix = Path("data") / DATASETS[key]
            local = project / suffix
            if path.match(str(suffix)) and not path.exists() and local.is_dir():
                path = local
        roots[key] = (directory / path).resolve()
    return roots


def load_roots(directory):
    directory = Path(directory).resolve()
    values = json.loads((directory / "roots.json").read_text(encoding="utf-8-sig"))
    return resolve_roots(values, directory, directory.parent)


def load_review_config(directory, data=None):
    """Resolve new reports and read legacy absolute configs without editing them."""
    directory = Path(directory).resolve()
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8-sig"))
    if data is not None:
        cfg["data"] = Path(data).resolve()
        cfg["roots"] = load_roots(cfg["data"])
        return cfg

    recorded = Path(cfg["data"])
    prepared = (directory / recorded).resolve()
    if recorded.is_absolute() and recorded.name.lower() == "prepared":
        # A copied run should use its own project even when the original still exists.
        local = ROOT / "prepared"
        if (directory.is_relative_to(ROOT / "runs") or not prepared.is_dir()) and (
            local / "roots.json"
        ).is_file():
            prepared = local
            for key, name in DATASETS.items():
                suffix = Path("data") / name
                if key in cfg["roots"] and Path(cfg["roots"][key]) == recorded.parent / suffix:
                    cfg["roots"][key] = ROOT / suffix
    cfg["data"] = prepared
    cfg["roots"] = resolve_roots(cfg["roots"], directory, prepared.parent)
    return cfg
