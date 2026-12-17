#!/usr/bin/env bash
# One bounded operator job, with read-only canonical checkpoints and private outputs.
set -euo pipefail
if [[ $# != 3 || ! "$3" =~ ^(check|run|status)$ ]]; then
    echo "Usage: $0 JOB.json NEW_OR_EXISTING_ISOLATED_RUNS_ROOT check|run|status" >&2
    exit 2
fi
repo=$(git rev-parse --show-toplevel)
canonical=$(realpath -e "$HOME/projects/gocube-alphazero/runs")
python="$HOME/projects/gocube-alphazero/.venv/bin/python"
job=$(realpath -e "$1")
out=$(realpath -m "$2")
mode="$3"
[[ "$out/" != "$canonical/"* && "$canonical/" != "$out/"* ]] || exit 2
[[ "$out/" == "$HOME/projects/operator-jobs/"* ]] || {
    echo "Use an isolated runs root below ~/projects/operator-jobs" >&2
    exit 2
}
mapfile -t lineages < <("$python" - "$job" <<'PY'
import json, re, sys
j = json.load(open(sys.argv[1]))
t = j.get("training", {})
a = j.get("arenas", [])
if t.get("iterations") == 0 and len(a) == 1 and a[0]["games"] == 192 and not j.get("sequence") and not j.get("ab_tests"):
    refs = [a[0]["candidate"], a[0]["reference"]]
elif (t.get("iterations") == 1 and t.get("games_per_iteration") == 384 and not a
      and j.get("self_play", {}).get("generate_only") is True and not j.get("sequence") and not j.get("ab_tests")
      and not j.get("parent", "").startswith("/")):
    refs = [j["parent"]]
else:
    sys.exit("Not a bounded benchmark job")
for ref in sorted(set(refs)):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/S(?:1536|2688)", ref):
        sys.exit("Unapproved benchmark checkpoint selector")
    print(ref.split("/")[0])
PY
)
(( ${#lineages[@]} >= 1 )) || exit 2
mkdir -p "$out"
# Construct only mount-point directories, never move/copy source artifacts.
args=()
for lineage in "${lineages[@]}"; do
    [[ "$lineage" != "." && "$lineage" != ".." ]] || exit 2
    if [[ -d "$canonical/torus9/active/$lineage" && ! -e "$canonical/torus9/archive/$lineage" ]]; then
        ns=active
    elif [[ -d "$canonical/torus9/archive/$lineage" && ! -e "$canonical/torus9/active/$lineage" ]]; then
        ns=archive
    else
        echo "Cannot uniquely resolve $lineage" >&2; exit 2
    fi
    src="$canonical/torus9/$ns/$lineage"
    dst="$out/torus9/$ns/$lineage"
    [[ "$(realpath -e "$src")" == "$src" && "$(realpath -m "$dst")" == "$dst" ]] || exit 2
    mkdir -p "$dst"
    [[ -z "$(ls -A "$dst")" ]] || exit 2
    args+=("$src" "$dst")
done
if [[ "$mode" == run ]]; then
    exec 9>"$HOME/projects/operator-jobs/.universal-inference-ab.lock"
    flock -n 9 || { echo "Another Universal benchmark holds the lock." >&2; exit 2; }
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || {
        echo "GPU is occupied; wait for explicit release." >&2; exit 2;
    }
fi
cd "$repo"
unshare --keep-caps --map-current-user --mount bash -euo pipefail -c '
    mount --make-rprivate /
    python=$1 job=$2 out=$3 mode=$4
    shift 4
    while (( $# )); do
        # Also protect the original spelling of this path inside the private
        # namespace. Nothing remounts the production host filesystem.
        mount --bind "$1" "$1"
        mount -o remount,bind,ro "$1"
        mount --bind "$1" "$2"
        mount -o remount,bind,ro "$2"
        for readonly_path in "$1" "$2"; do
            opts=$(findmnt -n -o VFS-OPTIONS --mountpoint "$readonly_path")
            [[ ",$opts," == *,ro,* ]] || exit 3
        done
        [[ "$(stat -c "%d:%i:%u:%g" "$1")" == "$(stat -c "%d:%i:%u:%g" "$2")" ]] || exit 3
        shift 2
    done
    case "$mode" in
        check) extra=(--check) ;;
        status) extra=(--status) ;;
        run) extra=() ;;
    esac
    export OMP_NUM_THREADS=1
    exec "$python" -m gocube_golden.orchestrator_v2.production_entrypoint job "$job" --runs-root "$out" "${extra[@]}"
' bash "$python" "$job" "$out" "$mode" "${args[@]}"
