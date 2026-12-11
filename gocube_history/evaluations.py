"""Normalize original Arena reports and durable supervisor copies."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from .catalog import checkpoint_key, digest, fact, first, get, number, object_file, sha, simulations

IDENTITY_ISSUES = {
    "Checkpoint reference unavailable", "Checkpoint lineage or artifact SHA unavailable", "Identical checkpoints",
}
SEARCH_FIELDS = (
    "cpuct", "fpu", "temperature", "watchdog", "tree_reuse", "fast_search",
    "noise", "resign", "deterministic_tie_break", "paired_starts_color_swap",
    "input_channels", "komi_observation_channel", "search_semantics",
)


def embedded_arenas(state_path: Path) -> list:
    from .collect import exposed

    state = object_file(state_path)
    rows = list(state.get("arena_results") or [])
    for step in (state.get("steps") or {}).values():
        outputs = step.get("outputs") or {}
        rows.extend(outputs.get("arenas") or [])
    return [({**row, "state_source": exposed(state_path)}, None) for row in rows if isinstance(row, dict)]


def paired_games(path: Path, expected: list, total: int) -> tuple[list, str | None, str | None, int]:
    outcomes = {"A_WIN": 2, "B_WIN": 0, "DRAW": 1}
    pairs = defaultdict(list)
    rules = set()
    moves = 0
    games = 0
    all_moves = True
    wld = [0, 0, 0]
    if not path.is_file():
        return [], None, None, None
    with path.open(encoding="utf-8") as data:
        for line in data:
            row = json.loads(line)
            games += 1
            fingerprint = get(row, "start_state", "rules_fingerprint")
            ruler = get(row, "start_state", "rules_id")
            if fingerprint:
                rules.add((fingerprint, ruler))
            if isinstance(row.get("action_trace"), list):
                moves += len(row["action_trace"])
            else:
                all_moves = False
            score = outcomes.get(row.get("mapped_result"))
            if score is not None:
                wld[{2: 0, 0: 1, 1: 2}[score]] += 1
            if row.get("pair_id") and score is not None and type(row.get("candidate_black")) is bool:
                pairs[row["pair_id"]].append((row.get("start_id"), row["candidate_black"], score))
    result = []
    for pair, games in sorted(pairs.items()):
        if len(games) != 2 or games[0][0] != games[1][0] or games[0][1] == games[1][1]:
            continue
        result.append([games[0][0] or pair, games[0][2] + games[1][2]])
    if len(result) * 2 != total or wld != expected:
        result = []
    fingerprint, ruler = next(iter(rules)) if len(rules) == 1 else (None, None)
    return result, fingerprint, ruler, moves if games and all_moves else None


def endpoint(s: dict, identity: dict, manifest: dict, role: str, owner, index) -> dict | None:
    from .collect import reference

    ref = first(get(manifest, "checkpoint_references", role), identity.get(role), s.get(f"{role}_reference"),
                manifest.get(role), s.get(role))
    raw = dict(ref) if isinstance(ref, dict) else {"checkpoint_id": ref}
    raw["checkpoint_id"] = first(raw.get("checkpoint_id"), raw.get("label"),
                                 s.get(role) if isinstance(s.get(role), str) else None)
    raw["sha256"] = first(raw.get("sha256"), raw.get("artifact_sha256"), s.get(f"{role}_artifact_sha256"))
    parsed = reference(raw, owner)
    if not parsed:
        return None
    matches = index.get((parsed["lineage"], parsed["id"]), ())
    same_hash = index.get(parsed["sha256"], ())
    if not parsed["sha256"] and len(matches) == 1:
        return matches[0]
    if not parsed["lineage"] and len(same_hash) == 1:
        return same_hash[0]
    return parsed


def endpoint_issues(candidate, reference) -> set[str]:
    if not candidate or not reference:
        return {"Checkpoint reference unavailable"}
    a, b = checkpoint_key(candidate), checkpoint_key(reference)
    if not a or not b:
        return {"Checkpoint lineage or artifact SHA unavailable"}
    return {"Identical checkpoints"} if a == b else set()


def arena_directory(path: Path | None, owner, index, evidence: dict | None = None) -> dict:
    from .collect import exposed

    evidence = evidence or {}
    output = Path(evidence["output_dir"]) if evidence.get("output_dir") else None
    if path is None and output and (output / "summary.json").is_file():
        path = output
    result = object_file(path / "result.json") if path else {}
    summary = first((object_file(path / "summary.json") or None) if path else None,
                    result.get("summary"), evidence.get("summary"), result or None)
    if not summary:
        return {}
    wld = first(summary.get("W/L/D"), [summary.get(k) for k in ("wins", "losses", "draws")])
    if not isinstance(wld, list) or len(wld) != 3 or any(type(x) is not int or x < 0 for x in wld):
        return {}
    manifest = object_file(path / "manifest.json") if path else {}
    provenance = object_file(path / "provenance.json") if path else {}
    identity_file = object_file(path / "evaluation-identity.json") if path else {}
    identity = first(identity_file.get("identity"), evidence.get("identity"), {})
    manifest_status = manifest.get("validity")
    status = first(manifest_status, result.get("validity"), evidence.get("validity"), summary.get("validity"))
    valid_count = first(summary.get("valid_games"), sum(wld))
    technical = first(summary.get("technical_games"), result.get("technical_games"), summary.get("invalid_games"))
    declared = first(summary.get("games_expected"), summary.get("games"), identity.get("games"))
    issues = []
    if status not in (None, "VALID") or technical != 0 or valid_count != sum(wld) or declared != valid_count or not valid_count:
        issues.append("Incomplete, technical or invalid outcome accounting")
    if summary.get("pairs_valid") is not None and summary.get("pairs_declared") != summary["pairs_valid"]:
        issues.append("Incomplete color-swapped pairs")
    accepted = not issues
    c = endpoint(summary, identity, manifest, "candidate", owner, index)
    r = endpoint(summary, identity, manifest, "reference", owner, index)
    issues.extend(endpoint_issues(c, r))
    scientific = first(identity.get("scientific_contract"), summary.get("scientific_contract"),
                       summary.get("arena_contract"), get(provenance, "arena_contract"), {})
    profile = first(summary.get("arena_profile"), manifest.get("arena_profile"), scientific.get("profile"))
    simulations_per_move = first(scientific.get("simulations"), scientific.get("mcts_simulations"), scientific.get("sims"))
    komi = first(scientific.get("komi"), summary.get("komi"))
    if komi == 7.5:
        komi = None
    search = {key: scientific[key] for key in SEARCH_FIELDS if key in scientific}
    if "root_noise" in scientific and "noise" not in search:
        search["noise"] = scientific["root_noise"]
    # The V2 profile contract has an explicit tree reuse suffix when enabled.
    if profile and profile.startswith("torus9|") and "tree_reuse" not in search:
        search["tree_reuse"] = "|tree_reuse=true" in profile
    contract_sha = first(summary.get("arena_contract_fingerprint"), scientific.get("contract_fingerprint"))
    start = first(get(identity, "startset", "fingerprint"), summary.get("startset_hash"),
                  get(provenance, "startset", "fingerprint"), summary.get("frozen_corpus_fingerprint"))
    start_id = first(get(identity, "startset", "id"), summary.get("startset_id"), get(provenance, "startset", "id"))
    pairs, rules_sha, rules_id, moves = paired_games(path / "games.jsonl", wld, valid_count) if path else ([], None, None, None)
    rules_sha = first(rules_sha, scientific.get("rules_fingerprint"), summary.get("rules_fingerprint"))
    rules_id = first(rules_id, scientific.get("rules_id"), summary.get("rules_id"))
    evaluation_id = first(manifest.get("evaluation_id"), result.get("evaluation_id"), evidence.get("evaluation_id"),
                          summary.get("evaluation_id"), identity_file.get("evaluation_id"))
    if not evaluation_id:
        evaluation_id = "legacy-" + digest({
            "candidate": c, "reference": r, "summary": summary.get("run_id") or summary.get("comparison"),
            "profile": profile, "contract": contract_sha, "seed": manifest.get("master_seed"), "start": start,
            "wld": wld, "report": digest(summary),
        })[:20]
    sources = ([exposed(path / ("summary.json" if (path / "summary.json").is_file() else "result.json"))]
               if path else [])
    if path and (path / "manifest.json").is_file():
        sources.append(exposed(path / "manifest.json"))
    if path and (path / "evaluation-identity.json").is_file():
        sources.append(exposed(path / "evaluation-identity.json"))
    if evidence.get("state_source"):
        sources.append(f'{evidence["state_source"]}#{evaluation_id}')
    if pairs:
        sources.append(exposed(path / "games.jsonl"))
    commit = first(manifest.get("execution_code_commit"), provenance.get("execution_code_commit"),
                   evidence.get("execution_code_commit"))
    if not commit and output:
        commit = next((part for part in reversed(output.parts) if re.fullmatch(r"[0-9a-f]{40}", part)), None)
    telemetry = summary.get("telemetry") or {}
    moves = first(telemetry.get("moves"), summary.get("total_moves"), moves)
    metric_source = sources[0] if sources else evaluation_id
    budget = {key: measured for key, measured in {
        "games": fact(first(telemetry.get("completed_games"), valid_count + technical if number(technical) else None), metric_source),
        "moves": fact(moves, metric_source),
        "simulations": simulations({**telemetry, **summary}, {}, simulations_per_move, moves, metric_source),
        "inference_requests": fact(first(telemetry.get("inference_rows"), summary.get("inference_rows")), metric_source),
        "arena_seconds": fact(first(telemetry.get("wall_time_sec"), summary.get("wall_time_sec")), metric_source),
    }.items() if measured}
    return {
        "id": evaluation_id, "candidate": c, "reference": r, "wld": wld, "valid_games": valid_count,
        "technical_games": technical, "declared_games": declared, "valid": accepted,
        "reported_status": status, "issues": sorted(issues), "simulations_per_move": simulations_per_move,
        "komi": komi, "rules": rules_id, "rules_sha256": rules_sha,
        "search": search, "contract": contract_sha, "profile": profile, "pairs": pairs,
        **({"historical_golden_elo": False} if (
            summary.get("historical_golden_elo") is False or manifest.get("historical_golden_elo") is False
            or profile and "referee=daoqi" in profile.split("|")
        ) else {}),
        "declared_pairs": summary.get("pairs_declared"), "seed": first(identity.get("master_seed"), manifest.get("master_seed")),
        "startset": start_id, "startset_sha256": start, "execution_commit": commit,
        "metrics": budget, "sources": sorted(set(sources)),
    }


def merge_arena(arenas: dict, row: dict) -> None:
    prior = arenas.get(row["id"], {})
    if prior and any(prior[k] != row[k] for k in ("wld", "valid_games", "technical_games")):
        raise ValueError(f'Conflicting Arena outcomes for {row["id"]}')
    result = {**prior, **{k: v for k, v in row.items() if v not in (None, {}, []) or k not in prior}}
    for role in ("candidate", "reference"):
        if checkpoint_key(prior.get(role)) and not checkpoint_key(row.get(role)):
            result[role] = prior[role]
    result["sources"] = sorted(set(prior.get("sources", [])) | set(row["sources"]))
    result["valid"] = not (prior and not prior["valid"]) and row["valid"]
    validity_issues = (set(prior.get("issues", [])) | set(row["issues"])) - IDENTITY_ISSUES
    result["issues"] = sorted(validity_issues | endpoint_issues(result["candidate"], result["reference"]))
    result["metrics"] = {**prior.get("metrics", {}), **row["metrics"]}
    arenas[row["id"]] = result
