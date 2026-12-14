"""Read-only learner-shard audit with bounded tensor memory."""
from collections import Counter
import hashlib
import math

import torch

from ..artifact_graph import ArtifactRef
from ..board_spec import TORUS9
from ..provenance import sha256_fingerprint
from .operator_job import parse_job
from .scratch_data import checked_id, membership, registered_shards
from .scratch_job import compile_scratch, verified


def game_digest(game):
    digest = hashlib.sha256(game["actor_artifact"].encode())
    for key in ("observation", "pi", "z", "ownership", "score", "legal", "visits"):
        tensor = game[key].contiguous()
        if tensor.is_floating_point():
            tensor = tensor + 0.0  # canonicalize signed zero for torch.equal
        digest.update(tensor.numpy().tobytes())
    return digest.digest()


def audit_dataset(payload, resolver):
    from .execution_permit import require_job_entry
    require_job_entry()
    job = parse_job(payload)
    if "offline_scratch" not in job:
        raise ValueError("dataset-audit requires offline_scratch")
    plan = compile_scratch(job, resolver)
    if "replay_sources" in plan:
        from .replay_sources import prepare_offline
        return {**prepare_offline(plan, resolver, None, None)[1], "invalid_games": 0, "errors": []}
    origins, digests, generations = {}, {}, {}
    winners, visits, scores, entropy = Counter(), Counter(), Counter(), Counter()
    excluded, errors = Counter(), []
    entropy_sum = 0.
    observations = set()
    shards = 0
    previous = None
    raw_counts_known = True
    for source, sha, raw in registered_shards(plan, resolver):
        shards += 1
        if source is not previous:
            root = resolver.checkpoint(source["checkpoint"]).owner_root
            bucket = verified(root, ArtifactRef.from_dict(source["fresh"]))
            counts = {r["sha"]: r.get("games") for r in bucket["shards"]}
            previous = source
        count = counts[sha]
        if count is None:
            raw_counts_known = False
        elif type(count) is not int or count < len(raw["games"]):
            raise ValueError("invalid registered game count")
        else:
            excluded["before_replay"] += count - len(raw["games"])
        row = generations.setdefault(str(raw["generation"]), {"games": 0, "positions": 0})
        for index, game in enumerate(raw["games"]):
            if isinstance(game, dict) and (game.get("technical_termination") or game.get("technical")):
                excluded["technical"] += 1
                continue
            try:
                if not isinstance(game, dict):
                    raise ValueError("invalid game record")
                key = checked_id(game, raw, source)
                digest = game_digest(game)
                if key in digests:
                    if digest != digests[key]:
                        raise ValueError("conflicting duplicate game")
                    excluded["duplicates"] += 1
                    continue
            except (ValueError, KeyError, TypeError) as exc:
                errors.append({"shard": sha, "index": index, "reason": str(exc)})
                continue
            digests[key] = digest
            n = len(game["score"])
            origins[key] = [sha, index, n]
            row["games"] += 1
            row["positions"] += n
            # All five planes are integral after validation. Count identical
            # network inputs regardless of their policy or outcome.
            inputs = game["observation"].to(torch.int8).contiguous().numpy()
            observations.update(hashlib.sha256(x).digest() for x in inputs)
            margin = game["score"].double() * TORUS9.score_scale
            scores.update(str(round(v, 1)) for v in margin.tolist())
            black = margin[0].item() * game["observation"][0, 2, 0].item()
            winners["black" if black > 0 else "white" if black < 0 else "draw"] += 1
            visits.update(game["visits"].sum(1).tolist())
            h = torch.special.entr(game["pi"].double()).sum(1)
            entropy_sum += h.sum().item()
            entropy.update(math.floor(v * 10) for v in h.tolist())
    positions = sum(visits.values())
    groups = membership(origins, plan["offline_scratch"]["split"]) if len(origins) >= 3 else {}
    return {
        "dataset_fingerprint": sha256_fingerprint({"sources": plan["sources"], "games": origins}),
        "shards": shards, "games": len(origins), "positions": positions,
        "generations": generations, "missing_generations": plan["missing_generations"],
        "split_counts": {k: {"games": len(ids), "positions": sum(origins[i][2] for i in ids)}
                         for k, ids in groups.items()},
        "unique_observations": len(observations), "repeat_observations": positions - len(observations),
        "excluded_before_replay": excluded["before_replay"] if raw_counts_known else None,
        "duplicates": excluded["duplicates"], "technical_excluded": excluded["technical"],
        "invalid_games": len(errors), "errors": errors, "excluded_total": sum(excluded.values()) + len(errors) if raw_counts_known else None,
        "winners": dict(winners), "visits_per_position": dict(visits),
        "score_points_to_move": dict(scores), "entropy_nats_mean": entropy_sum / positions if positions else None,
        "entropy_nats_tenths": dict(entropy),
    }
