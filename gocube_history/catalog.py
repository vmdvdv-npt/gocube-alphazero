"""Versioned catalog primitives shared by collectors and reports."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

SCHEMA = "gocube-torus9-history-v1"
METRICS = (
    "games", "moves", "simulations", "inference_requests", "selfplay_seconds",
    "updates", "samples", "training_seconds", "reanalysis_simulations",
)
CURRENT = "az33-m289-continuous-20261207-v1"
REFERENCE = "az32-m285-continuation-20261015-v1/M289"
MISSING = object()


def compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(compact(value).encode()).hexdigest()


def sha(value: Any) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"(sha256:)?[a-fA-F0-9]{64}", value):
        return "sha256:" + value.split(":")[-1].lower()
    return None


def number(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def get(data: dict, *keys: str):
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def first(*values):
    return next((v for v in values if v is not None), None)


def object_file(path: Path) -> dict:
    try:
        data = json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def write(path: Path, value: str) -> None:
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == value:
        return
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(value)
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load(path: Path) -> dict:
    data = object_file(path)
    if not data:
        return {"schema": SCHEMA, "checkpoints": {}, "arenas": {}}
    if data.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported catalog schema in {path}")
    return data


def save(path: Path, data: dict) -> None:
    # One compact record per line keeps incremental Git diffs legible.
    sections = []
    for name, records in sorted(data.items()):
        if isinstance(records, dict):
            entries = ",\n".join(f"    {compact(key)}: {compact(value)}" for key, value in sorted(records.items()))
            sections.append(f'  {compact(name)}: {{\n{entries}\n  }}')
        else:
            sections.append(f"  {compact(name)}: {compact(records)}")
    write(path, "{\n" + ",\n".join(sections) + "\n}\n")


def checkpoint_key(ref: dict | None) -> str | None:
    if ref and all(ref.get(k) for k in ("lineage", "id", "sha256")):
        return f'{ref["lineage"]}/{ref["id"]}@{ref["sha256"]}'
    return None


def label(ref: dict) -> str:
    return f'{ref["lineage"]}/{ref["id"]}'


def fact(value, source: str | list[str], quality: str = "exact", basis: str | None = None) -> dict:
    if not number(value):
        return {}
    result = {"value": value, "quality": quality, "source": source}
    if basis:
        result["basis"] = basis
    return result


def simulations(row: dict, pcr: dict, fixed, moves, source: str | list[str]) -> dict:
    count = first(row.get("simulations_executed"), row.get("total_mcts_simulations"), row.get("total_simulations"))
    if number(count):
        return fact(count, source)
    if pcr:
        cheap, full = pcr.get("cheap_moves"), pcr.get("full_moves")
        low, high = pcr.get("cheap_simulations"), pcr.get("full_simulations")
        if all(number(n) for n in (cheap, full, low, high, moves)) and cheap + full == moves:
            return fact(cheap * low + full * high, source, "estimated", "observed moves × assigned PCR budgets")
        return {}
    if number(moves) and number(fixed) and fixed > 0:
        return fact(moves * fixed, source, "estimated", "observed moves × configured simulations")
    return {}
