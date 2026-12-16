#!/usr/bin/env bash
# deadline: 5
# What a pod's start command did before anyone connected: the facts a pod that starts its own job rests on. The pod is
# created with a start command (`args`) that writes ~/boot-probe.log and an environment value (`env`); this job, started
# by the driver in the usual way, copies what it finds into ~/out. No model, no install: a pod with no card serves.
set -euo pipefail
mkdir -p ~/out
report=~/out/boot-probe.txt
{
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
