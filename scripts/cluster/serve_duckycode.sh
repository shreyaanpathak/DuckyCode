#!/bin/bash
# DuckyCode inference server: Qwen3-235B-A22B-Instruct-2507, attention on the GPU, all experts in CPU RAM (~4 tok/s).
#
# Runs on a GPU compute node (submit demo_server.sbatch). It listens on the cluster network, protected by an
# API key, and records its address and key in ~/.duckycode/ (home is shared across the cluster), so the
# orchestrator on the login node, started by the VS Code extension, finds and uses it with no configuration.
cd /scratch/pathak.shr
MODEL=${MODEL:-models/qwen3-235b-2507/Q4_K_M/Qwen3-235B-A22B-Instruct-2507-Q4_K_M-00001-of-00003.gguf}
PORT=${PORT:-8080}

umask 077
mkdir -p ~/.duckycode
chmod 700 ~/.duckycode
[ -s ~/.duckycode/api_key ] || openssl rand -hex 24 > ~/.duckycode/api_key
chmod 600 ~/.duckycode/api_key
echo "http://$(hostname -s):$PORT" > ~/.duckycode/server_url
# The extension runs the orchestrator inside this job with `srun --jobid=... --overlap`, so nothing of ours
# runs on a login node.
[ -n "$SLURM_JOB_ID" ] && echo "$SLURM_JOB_ID" > ~/.duckycode/jobid
echo "server will be at $(cat ~/.duckycode/server_url) (job ${SLURM_JOB_ID:-none})"

# Neural voice (Kokoro on this node's GPU), if its environment is installed. It listens on 127.0.0.1: the
# orchestrator runs on this node too (srun into this job). Without it, the editor's own system voice is used.
TTS_PY=/scratch/pathak.shr/envs/kokoro/bin/python
if [ -x "$TTS_PY" ] && "$TTS_PY" -c "import kokoro, soundfile" 2>/dev/null; then
  HF_HOME=/scratch/pathak.shr/.hf_cache "$TTS_PY" /home/pathak.shr/duckycode/tts/tts_server.py --port 8090 \
    > /scratch/pathak.shr/logs/duckycode_tts_${SLURM_JOB_ID:-local}.log 2>&1 &
  echo "http://127.0.0.1:8090" > ~/.duckycode/tts_url
  echo "neural voice starting (log: /scratch/pathak.shr/logs/duckycode_tts_${SLURM_JOB_ID:-local}.log)"
else
  rm -f ~/.duckycode/tts_url
fi

# Pull the shards into the page cache with parallel sequential reads first: ~3 min instead of the much slower
# page-fault-driven load from network storage. Instant if this node already has them cached.
# Progress goes to ~/.duckycode/load_progress as "<job> <percent>" so the editor can show it.
echo "prefetching model into page cache..."
T0=$(date +%s)
JOBTAG=${SLURM_JOB_ID:-local}
declare -A SIZE
TOTAL=0
PIDS=()
for f in "$(dirname "$MODEL")"/*.gguf; do
  dd if="$f" of=/dev/null bs=64M status=none &
  PIDS+=($!)
  SIZE[$!]=$(stat -c %s "$f")
  TOTAL=$(( TOTAL + SIZE[$!] ))
done
while :; do
  done_bytes=0 running=0
  for p in "${PIDS[@]}"; do
    if read -r _ r < <(grep '^rchar' /proc/$p/io 2>/dev/null) && kill -0 "$p" 2>/dev/null; then
      running=1
      done_bytes=$(( done_bytes + (r < SIZE[$p] ? r : SIZE[$p]) ))
    else
      done_bytes=$(( done_bytes + SIZE[$p] ))   # finished
    fi
  done
  echo "$JOBTAG $(( done_bytes * 100 / TOTAL ))" > ~/.duckycode/load_progress
  [ "$running" = 1 ] || break
  sleep 2
done
wait "${PIDS[@]}"   # only the readers: a bare `wait` would also wait for the voice server, which never exits
echo "prefetch: $(( $(date +%s) - T0 ))s"

# llama-server reports its own loading progress only in its log (a run of dots, about one per percent); record
# where that log is so the orchestrator on this node can turn it into a percentage for the editor.
echo "$JOBTAG $(readlink -f /proc/$$/fd/2)" > ~/.duckycode/server_log

# The build that has been verified on H200 nodes (demo_server.sbatch only asks for H200s).
SERVER_BIN=llama.cpp/build/bin/llama-server
echo "using $SERVER_BIN on $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"

# -lm none: load the weights into RAM up front (from the page cache, so quick) instead of memory-mapping them.
#   With mmap, the first requests page in ~130 GB of experts a page at a time, which is the long "warming up".
# --slot-save-path: prepared prompts (the pre-baked demo) are saved here and restored on the next start,
#   instead of being recomputed.
# The key is passed as a file so it never appears in the process list (visible to other users).
mkdir -p /scratch/pathak.shr/slot_cache
echo /scratch/pathak.shr/slot_cache > ~/.duckycode/slot_dir
exec "$SERVER_BIN" -m "$MODEL" \
  -ngl 99 -cmoe -t ${THREADS:-8} -c ${CTX:-8192} -lm none \
  --slot-save-path /scratch/pathak.shr/slot_cache \
  --reasoning off --host 0.0.0.0 --port "$PORT" --api-key-file ~/.duckycode/api_key
