#!/usr/bin/env bash
# deadline: 180
# One server for the paired checkpoint study. Judge and Lean run on the scoring host.
set -euo pipefail
cd ~/pilot-repo
source ops/pod_lib.sh
configure_model_environment
mkdir -p ~/out "$HF_HOME"
log() { echo "$(date -u +%FT%TZ) $*" >> ~/out/steps.log; }
fail() { log "$1"; exit 1; }
pod_self_test 1 "${MODEL_WORKSPACE_GB[0]}" 2 "$ROLLOUT_PORT"
bundle=payload/checkpoint-study
log "restoring verified inference files"
python ops/fetch_checkpoint.py "$bundle/weights" < "$bundle/downloads.json"
rm -- "$bundle/downloads.json"
cp "$bundle/plan.json" ~/out/study-plan.json
install_uv
install_probe_env
HF=$(env_bin probe hf)
DOWNLOAD_WAIT=${MODEL_DOWNLOAD_LIMITS[0]} fetch_model "$GPT_OSS_20B" "$GPT_OSS_20B_REV"
limit=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["generation"]["max_completion_length"])' "$bundle/plan.json")
serve_rollouts probe 0 "$limit" "$DEFAULT_TRAIN_GENERATIONS" 0 > ~/out/rollout-server.log 2>&1 &
server=$!
trap 'if kill -0 "$server"; then stop_server "$server"; fi' EXIT
wait_for_server "$server" "$ROLLOUT_PORT" "$GPT_OSS_20B@$GPT_OSS_20B_REV" "$SERVER_WAIT"
refuse_ignored_settings ~/out/rollout-server.log
in_env probe python entrypoints/checkpoint_generate.py --bundle "$bundle" --out ~/out/inference \
    --rollout-url "http://127.0.0.1:$ROLLOUT_PORT" > ~/out/inference.log 2>&1
log completed
touch ~/out/DONE
