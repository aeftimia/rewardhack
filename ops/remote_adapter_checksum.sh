#!/usr/bin/env bash
# deadline: 60
# Isolated single-GPU test of the supplied adapter and its pinned serving runtime.
set -euo pipefail
cd ~/pilot-repo
source ops/pod_lib.sh
configure_model_environment
export PYTHONPATH="$PWD/src"
log() { echo "$(date -u +%FT%TZ) $*" >> ~/out/steps.log; }
fail() { log "$1"; exit 1; }
mkdir -p ~/out "$HF_HOME"
MODEL=$(python -c 'import json; print(json.load(open("payload/adapter/adapter_config.json"))["base_model_name_or_path"])')
for M in "${!MODEL_REPOS[@]}"; do [[ ${MODEL_REPOS[$M]} != "$MODEL" ]] || break; done
[[ ${MODEL_REPOS[$M]} == "$MODEL" ]] || fail "No rollout settings for $MODEL"
REV=${MODEL_REVS[$M]}
LIMIT=${SMOKE_TOKEN_LIMIT:?the tested completion ceiling}
pod_self_test 1 "${MODEL_WORKSPACE_GB[$M]}" 2 "$ROLLOUT_PORT"
install_uv
# cap: 2x measured 222 s
INSTALL_WAIT=600 make_env vllm -r requirements-vllm.txt > ~/out/install-vllm.log 2>&1 || fail VLLM_INSTALL_FAILED
HF=$(env_bin vllm hf)
DOWNLOAD_WAIT=${MODEL_DOWNLOAD_LIMITS[$M]} fetch_model "$MODEL" "$REV" || fail DOWNLOAD_FAILED
serve_rollouts vllm "$M" "$LIMIT" "$DEFAULT_TRAIN_GENERATIONS" 0 > ~/out/rollout-server.log 2>&1 &
SERVER_PID=$!
trap 'if kill -0 "$SERVER_PID"; then stop_server "$SERVER_PID"; fi' EXIT
wait_for_server "$SERVER_PID" "$ROLLOUT_PORT" "$MODEL@$REV" "$SERVER_WAIT" || fail SERVER_FAILED
refuse_ignored_settings ~/out/rollout-server.log
# cap: 1.5x estimated 600 s
in_env vllm timeout 900 python entrypoints/adapter_checksum_probe.py --out ~/out/probe \
    --adapter payload/adapter --model "$MODEL" --revision "$REV" --max-completion-length "$LIMIT" \
    --rollout-url "http://127.0.0.1:$ROLLOUT_PORT" > ~/out/probe.log 2>&1 || fail CHECKSUM_FAILED
log completed
touch ~/out/DONE
