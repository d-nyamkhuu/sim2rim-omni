"""Standalone Sim2Rim clip and Hugging Face shard readers for court_kp and omni."""
from __future__ import annotations

import json
from pathlib import Path


def check_groups(rows: list[dict]) -> None:
    """A seed, world, or synchronized rig must have a single split owner."""
    owners: dict[tuple[str, str], str] = {}
    for row in rows:
        split = row["split"]
        for key in ("seed", "world_input_key", "multiview_group"):
            value = row.get(key)
            if value is None or value == "":
                continue
            if key == "multiview_group":
                value = str(value).removeprefix(split + "_")
            previous = owners.setdefault((key, str(value)), split)
            if previous != split:
                raise ValueError(f"{key}={value} appears in both {previous} and {split}")


def metadata(clip: Path) -> dict:
    """Read clip metadata from ``scene.json`` or ``labels/clip.json``."""
    for name in ("scene.json", "labels/clip.json"):
        source = clip / name
        if source.is_file():
            return json.loads(source.read_text())
    raise ValueError(f"No scene.json or labels/clip.json in {clip}")


def clip_dirs(root: Path, split: str) -> list[Path]:
    """Discover all clip views for ``split``, verifying zero cross-split leakage."""
    clips = root / "clips"
    manifest = root / "manifest.json"
    rows = json.loads(manifest.read_text()) if manifest.is_file() else []
    selected: list[Path] = []
    for part in sorted(p for p in clips.iterdir() if p.is_dir()):
        for group in sorted(p for p in part.iterdir() if p.is_dir()):
            views = group / "views"
            paths = sorted(p for p in views.iterdir() if p.is_dir()) if views.is_dir() else [group]
            for clip in paths:
                scene = metadata(clip)
                if scene.get("seed") is None and not scene.get("world_input_key"):
                    raise ValueError(f"No seed or world_input_key for split checks in {clip}")
                rows.append(
                    {
                        "split": part.name,
                        "seed": scene.get("seed"),
                        "world_input_key": scene.get("world_input_key"),
                    }
                )
                if part.name == split:
                    selected.append(clip)
    check_groups(rows)
    return selected


def hf_file(repo: str, name: str) -> Path:
    """Resolve either a local ``hf/`` export directory or a dataset file on Hugging Face Hub."""
    if not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Invalid dataset file {name!r}")
    if Path(repo).is_dir():
        return Path(repo) / name
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, name, repo_type="dataset"))


def hf_table(repo: str, split: str) -> list[dict]:
    """Load split rows from ``data/{split}.jsonl`` (local) or ``data/{split}.parquet`` (Hub)."""
    if Path(repo).is_dir() and (path := Path(repo) / f"data/{split}.jsonl").is_file():
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    import pyarrow.parquet as pq

    return pq.read_table(hf_file(repo, f"data/{split}.parquet")).to_pylist()


def safe_component(name: str) -> str:
    """Validate a single path component (split name or clip ID)."""
    if not name or Path(name).name != name or name == "..":
        raise ValueError(f"Invalid split or clip ID {name!r}")
    return name
