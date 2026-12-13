# Orchestrator V2 workflows

Use the [launch guide](orchestrator-v2/ORCHESTRATOR_V2_LAUNCH_GUIDE.md) at the
executing revision. The operator submits one `gocube-operator-job-v1` file.
The compiler builds a sequential workflow and validates references before
handing the registered plan to a pinned controller.

```bash
V2=gocube_golden.orchestrator_v2.production_entrypoint
JOB=configs/operator/torus9-five-iterations.json
.venv/bin/python -m "$V2" job "$JOB" --runs-root /absolute/path/runs --check
# After reviewing the resolved plan and receiving launch authorization
.venv/bin/python -m "$V2" job "$JOB" --runs-root /absolute/path/runs
.venv/bin/python -m "$V2" status "$JOB" --runs-root /absolute/path/runs
```

Use registered checkpoint selectors in a new parameter file for your own job.
The [parent profile](../configs/operator/parent-profile-example.json) inherits
an ordinary checkpoint's budgets. [Komi comparisons](../configs/operator/komi-series-example.json)
use the same Arena operation for each match. Set `select_winner` and refer to
`previous_winner` for a ladder. See the [operator reference](orchestrator-v2/operator-job.md)
for scratch, offline replay, mixed boards and A/B.

The registration is under `runs/<topology>/orchestration/jobs/<run_id>/`.
Workflow steps, resolved configs, attempts, outputs and stop reasons are in
`orchestration/workflows/<run_id>/state.json` under the same topology.
Use `pause` or `stop` with the same arguments as `status`. Check the durable
state and controller lock before `resume`. For an interrupted controller
repeat the checked job with the same ID. Completed actions retain their
outputs. A durable failure or terminal stop requires investigation.
