#!/bin/bash
# A training pod saves its own results to S3, with no laptop.
#   pod_self_upload.sh <links.json> <seconds between copies of the results>   the uploader
#   pod_self_upload.sh --wait                                                 block while an uploader is still saving
#
# The results are only on the pod until something copies them, and the pod removes itself a grace period after its job
# ends. The driver's archive needs this machine awake to sign every upload; a closed laptop lost adapters that way on
# 13 Dec. Here the links were signed once, at launch, for the pod's whole funded time (experiments._stage_pod_uploads):
# write-only, one object each, no AWS credential on the pod.
#   - Each adapter snapshot is sent by a background task of its own as soon as the trainer has finished writing it.
#   - A packed copy of the results so far is sent at the interval given.
#   - Once the job has ended: the finished results, the final adapter and any snapshot still to send; then it stops.
# entrypoints/checkpoint_recover.py --run fetches what was saved.
#
# The lock. While it runs, the uploader's process id is in $LOCK. The runner's removal a grace period after the job
# (ops/remote_job.sh) calls --wait first, which returns when that process is gone, so the pod is not removed in the middle
# of an upload. A dead uploader holds nothing, the wait has its own limit, and the timer set for the run's spending cap
# is not held by it.
#
# The job script starts the uploader in a session of its own (setsid): the runner stops every process of the job's
# session when the job ends, and the finished results are saved after that. It writes nothing under ~/out, whose files
# the driver's own archive hashes once the job has ended.
set -euo pipefail
LOCK=~/self-upload.lock
if [[ $# == 1 && $1 == --wait ]]; then
  # cap: 5x estimated 3 min (the finished results and four 740 MB snapshots at once, 16 s measured for the four, 16 Dec)
  for _ in $(seq 180); do
    if [[ ! -f $LOCK ]] || ! kill -0 "$(cat "$LOCK")"; then exit 0; fi
    sleep 5
  done
  echo "$(date -u +%FT%TZ) the uploader still held $LOCK after 900 s; no longer waiting for it"
  exit 1
fi
[[ $# == 2 && $2 =~ ^[1-9][0-9]*$ ]] || { echo 'usage: pod_self_upload.sh <links.json> <seconds between copies> | --wait' >&2; exit 2; }
[[ -f $1 ]] || { echo "usage: pod_self_upload.sh <links.json> <seconds between copies> | --wait: no links file at $1" >&2; exit 2; }
links=$(realpath "$1") every=$2
launch=$(cat ~/out/LAUNCH_ID)
work=~/self-upload/$launch
mkdir -p "$work"
log=$work/upload.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$log"; }
cd "$(dirname "$0")" || { say 'cannot enter the folder of pod_results_upload.py'; exit 1; }
expires=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["expires_at"])' "$links")
linked=$(python3 -c 'import json,sys;print(" ".join(json.load(open(sys.argv[1]))["urls"]))' "$links")
rm -f "$work"/sending-*  # left by an uploader that was stopped mid-upload: those snapshots are sent again
echo $$ > "$LOCK"
# Released on any exit, and only if it is still this process's: a later uploader may have taken it.
trap 'if [[ -f $LOCK && $(cat "$LOCK") == "$$" ]]; then rm -f "$LOCK"; fi' EXIT
put() {  # $1 file, $2 link name
  # cap: 5x estimated 3 min (a 740 MB adapter snapshot to S3 from a datacenter; 7 to 40 s measured, 16 Dec)
  timeout --kill-after=30 900 python3 pod_results_upload.py "$1" "$links" "$2" >> "$log" 2>&1
}
save_results() {  # $1: final or partial; returns 1 with the reason logged
  local code=0
  # Without the adapters (each has a link of its own), the server's working copies of them and the trainer's optimizer state.
  tar -czf "$work/results-$1.tar.gz" -C ~/out --exclude='./*/adapter' --exclude='./*/adapter-step*' --exclude='./*/adapter-rollout' \
    --exclude='./*/adapter-sync-check' --exclude='./*/trainer' . -C "$work" upload.log >> "$log" 2>&1 || code=$?
  # tar exits 1 when a file changed while it was read, which a copy of a running job expects; 2 is a failure.
  if ((code > 1)); then say "could not pack the $1 results (tar exit $code)"; return 1; fi
  if ! put "$work/results-$1.tar.gz" "$1"; then say "the $1 results did not reach S3 (reason above)"; return 1; fi
}
send_snapshot() {  # $1: a complete snapshot folder; leaves sent-<name> when it reached S3. Runs as a background task.
  local folder=$1 name
  name=$(basename "$folder")
  if tar -cf "$work/$name.tar" -C ~/out "${folder#"$HOME"/out/}" >> "$log" 2>&1 && put "$work/$name.tar" "$name"; then
    touch "$work/sent-$name"
  else
    say "$name did not reach S3 (reason above); it is tried again"
    date +%s > "$work/refused-$name"
  fi
  rm -f "$work/$name.tar" "$work/sending-$name"
}
PARALLEL=4  # snapshots in flight at once: four took 16 s where one after another took 48 (16 Dec)
complete_snapshots() {
  local marker
  # The trainer writes snapshot-files.json last: a folder with it is complete.
  for marker in ~/out/*/adapter-step*/snapshot-files.json; do
    if [[ -f $marker ]]; then dirname "$marker"; fi  # else the unexpanded pattern: no snapshot yet
  done
  # The final adapter has no such marker; it is complete once the job has ended.
  if [[ -f ~/out/EXIT_CODE ]]; then
    for marker in ~/out/*/adapter/adapter_model.safetensors; do
      if [[ -f $marker ]]; then dirname "$marker"; fi
    done
  fi
}
PENDING=0
# $1 start: a background task for each complete snapshot not sent or in flight. $1 count: none started.
# Either way PENDING is set to the linked snapshots not yet sent.
snapshots() {
  local folder name flying
  PENDING=0
  while read -r folder; do
    name=$(basename "$folder")
    if [[ -f $work/sent-$name || -f $work/unlinked-$name ]]; then continue; fi
    if [[ " $linked " != *" $name "* ]]; then
      say "$name has no upload link (links were signed for the snapshots the launch expected); only the driver can save it"
      touch "$work/unlinked-$name"
      continue
    fi
    PENDING=$((PENDING+1))
    flying=$(find "$work" -maxdepth 1 -name 'sending-*' | wc -l)
    if [[ $1 == count || -f $work/sending-$name ]] || ((flying >= PARALLEL)); then continue; fi
    # A refused snapshot waits one interval before its next attempt, so a standing refusal is not retried every few seconds.
    if [[ -f $work/refused-$name ]] && (($(date +%s) - $(cat "$work/refused-$name") < every)); then continue; fi
    touch "$work/sending-$name"
    send_snapshot "$folder" &
  done < <(complete_snapshots)
}
pause=$((every < 5 ? every : 5))
last_copy=0
say "started (pid $$) for launch $launch; links expire at $expires and cover: $linked"
# Until the job ends, another launch takes the output folder, or the links expire, whichever is first.
while (($(date +%s) + pause < expires)); do
  if [[ ! -f ~/out/LAUNCH_ID || $(cat ~/out/LAUNCH_ID) != "$launch" ]]; then
    say 'the output folder belongs to another launch now; stopping'
    wait
    exit 0
  fi
  if [[ -f ~/out/EXIT_CODE ]]; then
    say "job ended with $(cat ~/out/EXIT_CODE); saving the finished results"
    status=0
    save_results final || status=1
    # Each round starts up to PARALLEL of what is still to send, refused ones included, and waits for them. Twelve rounds
    # hold every snapshot of a 200-step run with a few retries; what is still unsent after them is reported.
    for _ in $(seq 12); do
      rm -f "$work"/refused-*
      snapshots start
      if ((PENDING == 0)); then break; fi
      wait
    done
    snapshots count
    if ((PENDING > 0)); then say "$PENDING snapshot(s) did not reach S3"; status=1; fi
    # Again, so the saved copy of this log names every snapshot that was sent.
    save_results final || status=1
    say "finished with status $status"
    exit "$status"
  fi
  snapshots start
  if (($(date +%s) - last_copy >= every)); then
    save_results partial || say "periodic save failed; the next one is in $every s"
    last_copy=$(date +%s)
  fi
  sleep "$pause"
done
say 'the links expired before the job ended; nothing more can be saved from here'
wait
exit 1
