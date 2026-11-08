#!/bin/bash
# Started by the VS Code extension over ssh. Runs the orchestrator inside the DuckyCode server's Slurm job (on
# its GPU node) with srun, so nothing of ours runs on the login node. If that job is not running yet, it says
# why instead, as a JSON status line the extension shows, and exits 3 (still queued) or 4 (no server job).
status() { printf '{"type":"status","state":"%s","text":"%s"}\n' "$1" "$2"; }

JOB=${DUCKY_JOBID:-$(cat ~/.duckycode/jobid 2>/dev/null)}
STATE=$([ -n "$JOB" ] && squeue -h -j "$JOB" -o %T 2>/dev/null)

if [ "$STATE" != "RUNNING" ]; then
  PENDING=$(squeue -h -u "$USER" -n duckycode -t PENDING -o "%i|%r|%S" 2>/dev/null | sort | head -1)
  if [ -n "$PENDING" ]; then
    IFS='|' read -r id reason start <<< "$PENDING"
    when=""
    [ -n "$start" ] && [ "$start" != "N/A" ] && when=", estimated start $(date -d "$start" +%H:%M 2>/dev/null || echo "$start")"
    status queued "Waiting for a GPU node: server job $id is queued ($reason)$when. It needs a few minutes to load once it starts."
    exit 3
  fi
  status nojob "No DuckyCode server is running. Start one with: sbatch /scratch/pathak.shr/demo_server.sbatch"
  exit 4
fi

exec srun --jobid="$JOB" --overlap -n1 -c2 --mem=1G --cpu-bind=none "$HOME/duckycode/target/release/duckycode"
