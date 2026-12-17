#!/usr/bin/env bash
# Started by ops/pod_start.sh on a pod that starts its own job, once the launch bundle is unpacked in ~/pilot-repo. It
# does on the pod what ops/drive_runpod.sh otherwise does over SSH between a pod's first answer and the job's start:
# arm a proven removal timer, fetch a parent checkpoint, place the judge key, and start the job through the shared
# runner with the launch's own identity and settings. No machine has to connect for any of it. A driver that is awake
# follows the job by that identity (DRIVE_FOLLOW); one that is not leaves the pod to finish alone.
# Any failure here removes the pod at once: there is no job, and nobody is waiting to fix it.
set -euo pipefail
cd "$HOME"
# Before anything that can fail (on 17 Dec the pins below could not be read, and with no handler yet the pod sat idle
# until its first timer: results/self-start-20261216a).
# shellcheck disable=SC2329  # run by the EXIT trap below
remove_now() {
  echo "$(date -u +%FT%TZ) boot failed: removing this pod"
  # The runner's own removal first (a proven, detached, retried timer of one second); the start command's timer is still
  # running if that cannot be armed.
  bash pilot-repo/ops/remote_job.sh --remove-now
}
# shellcheck disable=SC2154  # `code` is assigned inside the trap's own text
trap 'code=$?; if [[ $code != 0 ]]; then remove_now; fi; exit $code' EXIT
# The pins read a file beside them by a path from the checkout's root.
cd "$HOME/pilot-repo"
# shellcheck source=ops/pod_pins.env
source ops/pod_pins.env
cd "$HOME"
# BOOT_LAUNCH_ID, BOOT_REMOTE, BOOT_DEADLINE_MINUTES and BOOT_LAUNCH_ENV, written by the launcher (runpod_ops.pack_bundle);
# the last is the settings line ops/drive_runpod.sh itself composes and prints (its check-only mode).
# shellcheck source=/dev/null  # written per launch; it exists only on the pod
source pilot-repo/.tools/boot-launch.env
DEADLINE=$BOOT_DEADLINE_MINUTES
# A registered run's spending cutoff is in this pod's environment from creation, so the runner and its timers below
# inherit it; its deadline is the funded time that is left.
if [[ -n ${RUNPOD_SPEND_END+set} ]]; then
  [[ $RUNPOD_SPEND_END =~ ^[1-9][0-9]{0,10}$ ]] || { echo 'invalid pod price cutoff'; exit 1; }
  remaining=$((RUNPOD_SPEND_END - $(date +%s)))
  ((remaining > 0)) || { echo 'pod price allowance exhausted during provisioning'; exit 1; }
  DEADLINE=$(((remaining+59)/60))
fi
# The proven timer. runpodctl is put into the container by the host and was once missing in the container's first
# second (results/boot-probe-20261216a), so the proof is asked for again within BOOT_PROOF_SECONDS.
PROOF_END=$((SECONDS + BOOT_PROOF_SECONDS))
until bash pilot-repo/ops/remote_job.sh --arm-only "$PROVISIONAL_SECONDS"; do
  ((SECONDS < PROOF_END)) || { echo "no proven removal timer within $BOOT_PROOF_SECONDS s"; exit 1; }
  sleep 5
done
echo "$(date -u +%FT%TZ) removal timer armed; starting launch $BOOT_LAUNCH_ID"
if [[ -f pilot-repo/.tools/parent-download.json ]]; then
  (cd pilot-repo && timeout "$SYNC_SECONDS" python3 ops/fetch_checkpoint.py .tools/experiment-parent < .tools/parent-download.json) \
    || { echo 'direct checkpoint fetch failed or exceeded the startup allowance; no job was launched'; exit 1; }
fi
# The API judge's key arrives in the pod's environment (there is no SSH session to send it through). The runner takes it
# from the same mode-600 file as ever and deletes it when the job ends; the job itself does not inherit the variable.
if [[ -n ${REWARDHACK_JUDGE_KEY+set} ]]; then
  (umask 077; printf '%s' "$REWARDHACK_JUDGE_KEY" > "$HOME/.judge_key.$BOOT_LAUNCH_ID")
  unset REWARDHACK_JUDGE_KEY
fi
# The job does not inherit the launch's links either.
STARTED_URL=$REWARDHACK_STARTED_URL
unset REWARDHACK_BUNDLE_URL REWARDHACK_STARTED_URL
# shellcheck disable=SC2086  # BOOT_LAUNCH_ENV is a line of NAME=value settings, each a word of its own
env $BOOT_LAUNCH_ENV nohup bash pilot-repo/ops/remote_job.sh --launch "$BOOT_LAUNCH_ID" "pilot-repo/$BOOT_REMOTE" "$((DEADLINE*60))" \
  > "launch.$BOOT_LAUNCH_ID.log" 2>&1 < /dev/null &
# The runner publishes out/LAUNCH_ID once it owns the output directory; until then nothing has started.
# cap: 2.5x estimated 18 s (stopping an earlier job and preparing its replacement; the driver's own wait for this receipt)
for _ in $(seq 45); do
  if [[ -r out/LAUNCH_ID && $(cat out/LAUNCH_ID) == "$BOOT_LAUNCH_ID" ]]; then
    echo "$(date -u +%FT%TZ) job started"
    # Tell the launcher, which may never connect: with this object in S3 it knows the pod has a proven timer and its job,
    # and leaves it alone when its own driver fails (runpod_ops.launch). Without it the launcher removes the pod, so a
    # failed report is worth three tries and is otherwise only logged: the job is running and its timers bound it.
    for attempt in 1 2 3; do
      # From a file, whose length curl states: S3 answers 501 to a body streamed from a pipe (pod hgysieufpnvmqe, 17 Dec).
      if curl -fsS --max-time "$ARM_SECONDS" -T out/LAUNCH_ID "$STARTED_URL"; then echo "$(date -u +%FT%TZ) start reported"; exit 0; fi
      echo "start report attempt $attempt failed"; sleep 5
    done
    echo 'the start report did not reach S3: a launcher whose driver fails will remove this pod'
    exit 0
  fi
  sleep 1
done
echo "the runner did not publish its receipt; see launch.$BOOT_LAUNCH_ID.log"
exit 1
