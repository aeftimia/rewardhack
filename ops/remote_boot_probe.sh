#!/usr/bin/env bash
# deadline: 5
# The check of a pod that starts its own job (ops/pod_start.sh, ops/pod_boot.sh): this job records how it came to run,
# then stays for two minutes so that a driver that is awake has a running job to follow. No model, no install: a pod
# with no card serves. Run once with the driver following and once with the launcher stopped right after the create
# request, when the pod must still start this job, finish it and remove itself (docs/notes-2026-11-21.md section 138).
set -euo pipefail
mkdir -p ~/out
{
  echo "== this job's ancestors (no sshd among them: nothing connected to start it)"
  pid=$$
  while [[ $pid != 0 ]]; do
    ps -o pid=,ppid=,args= -p "$pid"
    pid=$(ps -o ppid= -p "$pid" | tr -d ' ')
  done
  echo "== the judge key and the launch's links in this job's environment (each must be unset: they stay with the boot script)"
  if [[ -n ${REWARDHACK_JUDGE_KEY+set} ]]; then echo 'REWARDHACK_JUDGE_KEY: SET'; else echo 'REWARDHACK_JUDGE_KEY: unset'; fi
  if [[ -n ${REWARDHACK_BUNDLE_URL+set} ]]; then echo 'REWARDHACK_BUNDLE_URL: SET'; else echo 'REWARDHACK_BUNDLE_URL: unset'; fi
  if [[ -n ${REWARDHACK_STARTED_URL+set} ]]; then echo 'REWARDHACK_STARTED_URL: SET'; else echo 'REWARDHACK_STARTED_URL: unset'; fi
  echo "== boot log (~/boot.log)"
  cat ~/boot.log
  echo "== first timer's log (~/boot-timer.log)"
  cat ~/boot-timer.log
  echo "== removal timers running"
  pgrep -af '[r]unpodctl remove pod'
  echo "== seconds since this container's first process started"
  ps -o etimes= -p 1
} > ~/out/boot-probe.txt 2>&1
# cap: 1.5x estimated 80 s (long enough for a driver's first polls, which come 60 s apart)
sleep 120
