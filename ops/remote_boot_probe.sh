#!/usr/bin/env bash
# deadline: 5
# What a pod's start command did before anyone connected: the facts a pod that starts its own job rests on. The pod is
# created with a start command (`args`) that writes ~/boot-probe.log and an environment value (`env`); this job, started
# by the driver in the usual way, copies what it finds into ~/out. No model, no install: a pod with no card serves.
set -euo pipefail
mkdir -p ~/out
report=~/out/boot-probe.txt
# The start command may put a process in the background before the image's own startup; it leaves ~/boot-probe.late
# when it has written its entry. A start command that does not is reported as such below.
# cap: 1.5x estimated 60 s (that process's own pause, less the time the pod took to accept SSH)
for _ in $(seq 90); do
  if [[ -e ~/boot-probe.late ]]; then break; fi
  sleep 1
done
cp /start.sh ~/out/image-start.sh
{
  echo "== background entry finished"
  if [[ -e ~/boot-probe.late ]]; then echo yes; else echo 'NO: no ~/boot-probe.late after 90 s'; fi
  echo "== this job: PATH and runpodctl"
  echo "$PATH"
  type -a runpodctl
  echo "== process 1"
  tr '\0' ' ' < /proc/1/cmdline; echo
  echo "== start command's log (~/boot-probe.log)"
  if [[ -f ~/boot-probe.log ]]; then cat ~/boot-probe.log; else echo 'ABSENT: the start command left no log'; fi
  echo "== BOOT_PROBE_VALUE in process 1's environment"
  if [[ -r /proc/1/environ ]]; then tr '\0' '\n' < /proc/1/environ | sed -n 's/^BOOT_PROBE_VALUE=//p'; else echo 'UNREADABLE'; fi
  echo "== BOOT_PROBE_VALUE in this job's environment"
  if [[ -n ${BOOT_PROBE_VALUE+set} ]]; then echo "$BOOT_PROBE_VALUE"; else echo 'UNSET'; fi
  echo "== processes"
  ps -eo pid,ppid,etimes,args
} > "$report" 2>&1
