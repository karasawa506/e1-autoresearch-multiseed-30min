#!/usr/bin/env bash
# Multi-seed paired run: d6 vs d8 @30min, matrix LR0.06, emb LR0.8, batch 2^18.
# New seeds 1,2,3 in strict alternation (the original seed42 pair already exists).
# Every run trains from scratch for exactly AR_TIME_BUDGET seconds.
# Each finished row is appended to CSV immediately, so an interrupted machine
# keeps all completed runs. Logs: seed{S}_d{D}.log ; summary: queue_seeds_dec1.log.
set -u
cd "$HOME/autoresearch" || exit 1
# shellcheck disable=SC1091
source .venv/bin/activate

QUEUE_LOG="queue_seeds_dec1.log"
CSV="seeds_30min.csv"
DONE_FLAG="SEEDS_DONE.flag"
rm -f "$DONE_FLAG"
if [ ! -f "$CSV" ]; then
  echo "depth,seed,bpb,tokens_M,steps,params_M,start,end,rc,log" > "$CSV"
fi

parse_field () {
  local log="$1"; local key="$2"
  grep -E "${key}:" "$log" | tail -1 | tr -d ' ' | cut -d: -f2
}

run_one () {
  local depth="$1" seed="$2"
  local tag="seed${seed}_d${depth}"
  local log="${tag}.log"
  local start end rc bpb tok steps params
  start=$(date '+%Y-%m-%d_%H:%M:%S')
  echo "=== START ${tag} ${start} ===" | tee -a "$QUEUE_LOG"
  AR_DEPTH="$depth" AR_SEED="$seed" AR_TIME_BUDGET=1800 \
  AR_TOTAL_BATCH=262144 AR_MATRIX_LR=0.06 AR_EMB_LR=0.8 \
    python -u train.py > "$log" 2>&1
  rc=$?
  end=$(date '+%Y-%m-%d_%H:%M:%S')
  bpb=$(parse_field "$log" val_bpb)
  tok=$(parse_field "$log" total_tokens_M)
  steps=$(parse_field "$log" num_steps)
  params=$(parse_field "$log" num_params_M)
  echo "${depth},${seed},${bpb},${tok},${steps},${params},${start},${end},${rc},${log}" >> "$CSV"
  echo "=== DONE ${tag} ${end} rc=${rc} bpb=${bpb} tokens_M=${tok} steps=${steps} params_M=${params} ===" | tee -a "$QUEUE_LOG"
}

for s in 1 2 3; do
  run_one 6 "$s"
  run_one 8 "$s"
done

echo "SEEDS_ALL_DONE $(date '+%Y-%m-%d_%H:%M:%S')" | tee -a "$QUEUE_LOG"
touch "$DONE_FLAG"
