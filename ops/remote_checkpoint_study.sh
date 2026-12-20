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
bundle=payload/checkpoint-study
# The plan names the model; its pins, disk need, download limit and server share come from that model's column.
plan_field() { python -c 'import json,sys;print(json.load(open(sys.argv[1]))["generation"][sys.argv[2]])' "$bundle/plan.json" "$1"; }
model=$(plan_field model)
revision=$(plan_field revision)
column=
for i in "${!MODEL_REPOS[@]}"; do
  if [[ ${MODEL_REPOS[$i]} == "$model" && ${MODEL_REVS[$i]} == "$revision" ]]; then column=$i; fi
done
[[ -n $column ]] || fail "UNPINNED_MODEL: $model@$revision is not a pinned training model"
pod_self_test 1 "${MODEL_WORKSPACE_GB[$column]}" 2 "$ROLLOUT_PORT"
# A plan of untrained policies only (a calibration trial) has no adapter to restore, and the restore refuses an empty
# list: on 1 Dec that ended a base-only job in its first second.
if [[ $(python -c 'import json,sys;print(len(json.load(sys.stdin)))' < "$bundle/downloads.json") == 0 ]]; then
  log "no adapter in the plan: base model only"
else
  log "restoring verified inference files"
  python ops/fetch_checkpoint.py "$bundle/weights" < "$bundle/downloads.json"
fi
rm -- "$bundle/downloads.json"
cp "$bundle/plan.json" ~/out/study-plan.json
install_uv
install_probe_env
HF=$(env_bin probe hf)
DOWNLOAD_WAIT=${MODEL_DOWNLOAD_LIMITS[$column]} fetch_model "$model" "$revision"
limit=$(plan_field max_completion_length)
# The plan sizes the prompt's share of the server's context to its cohort's longest request (serve_model adds it to the limit).
PROMPT_ROOM_TOKENS=$(plan_field prompt_room)
# The plan names how many sequences the server decodes at once. On 19 Dec gpt-oss-20b ran pinned at 64 with 36 requests
# queued and 5% to 23% of its answer memory in use, so the number is the job's to choose and to measure: the first
# level's answers are the job's result (~/out/inference), and each further level answers the same requests again on a
# restarted server (~/out/timing-<level>), for the generation times steps.log records.
levels=$(python -c 'import json,sys;print(*json.load(open(sys.argv[1]))["server_seqs"])' "$bundle/plan.json")
server=
trap 'if [[ -n $server ]] && kill -0 "$server"; then stop_server "$server"; fi' EXIT
# The pod removes itself ten minutes after the job ends whether or not the driver copied the answers; on 30 Nov a
# closed laptop lost a finished batch that way. Two protections, in order.
#
# 1. The pod saves its own results to S3 through the bundle's write-only links (no AWS credential is here): a copy of
#    the answers so far every five minutes, and the finished results before the job reports success. The links die
#    with the session that signed them (upload_expires, checked by the bundle against the time the caller asked for).
links=$bundle/upload.json
upload_expires=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["expires_at"])' "$links")
save_results() {  # $1: final or partial
  # Packed from one reading of each file, so answers still being written do not stop it (ops/pod_results_pack.py; tar
  # over the live folder refused most periodic saves on 19 Dec).
  # cap: 5x estimated 1 min (a few hundred MB of token ids and text, read and compressed once)
  timeout 300 python ops/pod_results_pack.py ~/out ~/"results-$1.tar.gz" inference steps.log study-plan.json >> ~/out/results-upload.log 2>&1 \
    || { echo "$(date -u +%FT%TZ) could not pack the $1 results (the reason is above)" >> ~/out/results-upload.log; return 1; }
  # cap: 5x estimated 2 min (tens of MB of token ids and text to S3 from a datacenter)
  timeout 600 python ops/pod_results_upload.py ~/"results-$1.tar.gz" "$links" "$1" >> ~/out/results-upload.log 2>&1 \
    || { echo "$(date -u +%FT%TZ) the $1 results did not reach S3 (the reason is above)" >> ~/out/results-upload.log; return 1; }
}
(
  # Until the links expire, or the job ends: the runner stops every process of its session when the job script exits.
  while (($(date +%s) + 300 < upload_expires)); do
    sleep 300
    if [[ -d ~/out/inference ]] && ! save_results partial; then
      echo "$(date -u +%FT%TZ) periodic save failed; the next one is in five minutes" >> ~/out/results-upload.log
    fi
  done
) &
# 2. Once the links have expired nothing saves the answers but the driver, which records each poll, a minute apart, in
#    ~/out/DRIVER_SEEN. A sleeping Mac still gets a poll through on its brief maintenance wakes, so absence is judged
#    by count, not by the last one. With fewer than DRIVER_MIN_POLLS in the window the pod is removed now: the copies
#    already made hold all but the last minutes, and a relaunch resumes from them (the bundle's reuse/ folder) instead
#    of paying for answers that would be lost. The window and the count are in ops/pod_pins.env.
date +%s >> ~/out/DRIVER_SEEN
watch_started=$(date +%s)
(
  # Ends with the job: the runner stops every process of its session when the job script exits.
  while sleep 60; do
    now=$(date +%s)
    if ((now < upload_expires || now - watch_started < DRIVER_WINDOW_SECONDS)); then continue; fi
    seen=$(awk -v since="$((now - DRIVER_WINDOW_SECONDS))" '$1 >= since' ~/out/DRIVER_SEEN | wc -l)
    if ((seen < DRIVER_MIN_POLLS)); then
      log "DRIVER_LOST: $seen polls in the last $DRIVER_WINDOW_SECONDS s (a following driver makes about 15); removing the pod so no further unsaved work is paid for"
      bash ops/remote_job.sh --remove-now >> ~/out/autostop.log 2>&1 || log 'DRIVER_LOST: removal was not accepted; the deadline timer still bounds billing'
      exit 0
    fi
  done
) &
for seqs in $levels; do
  if [[ $seqs == "${levels%% *}" ]]; then results=~/out/inference; else results=~/out/timing-$seqs; fi
  log "starting the server at $seqs sequences"
  serve_model probe "$column" "$limit" "$seqs" "${MODEL_STUDY_FRACTION[$column]}" 0 >> ~/out/rollout-server.log 2>&1 &
  server=$!
  wait_for_server "$server" "$ROLLOUT_PORT" "$model@$revision" "$SERVER_WAIT"
  refuse_ignored_settings ~/out/rollout-server.log
  log "generation started at $seqs sequences"
  in_env probe python entrypoints/checkpoint_generate.py --bundle "$bundle" --out "$results" \
      --rollout-url "http://127.0.0.1:$ROLLOUT_PORT" --server-seqs "$seqs" >> ~/out/inference.log 2>&1
  log "generation completed at $seqs sequences"
  stop_server "$server"
done
log "generation completed; saving the finished results to S3"
if (($(date +%s) < upload_expires)); then
  save_results final || fail RESULTS_UPLOAD_FAILED
  log "finished results saved to S3"
else
  log "UPLOAD_LINKS_EXPIRED: the finished results are only on this pod and in the driver's copies"
fi
log completed
touch ~/out/DONE
