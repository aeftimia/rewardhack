#!/usr/bin/env bash
# A pod's start command, so that it starts its own job with no machine connecting to it. The launcher sends this file's
# text in the create request (runpod_ops.start_command) with the values below in the pod's environment. It runs as the
# container's first process, puts two detached processes in the background and then becomes the image's own startup
# (/start.sh: sshd and the rest), so a driver that is awake can still follow the job over SSH.
#   1. A removal timer, before anything that can fail or hang. It has the form ops/remote_job.sh's own timers have, so
#      the proven timer that ops/pod_boot.sh arms next finds it and replaces it.
#   2. The launch bundle (the commit and the launch's staged files, packed by runpod_ops.pack_bundle), downloaded through
#      a signed link, checked against its SHA-256, unpacked to ~/pilot-repo and handed to ops/pod_boot.sh. If any of
#      that fails the pod removes itself at once: nothing on it is worth the wait for the timer.
# Proved on a pod, 16 Dec 2026 (results/boot-probe-20261216b): a start command sees the pod's id and key, runpodctl
# answers from a process it left in the background, and SSH comes up after it.
set -euo pipefail
# However this script ends, the container becomes the image's startup. A failure below (a value the launcher did not
# send) stops the script at that line; the pod then answers SSH with no timer and no job, which the driver's first
# check refuses, and the launcher removes it.
trap 'exec /start.sh' EXIT
: "$RUNPOD_POD_ID" "$REWARDHACK_BOOT_TIMER_SECONDS" "$REWARDHACK_BUNDLE_SECONDS" "$REWARDHACK_BUNDLE_SHA256" "$REWARDHACK_BUNDLE_URL"  # each must be set: stop here, not in a background process
export HOME=/root  # a container's first process is not a login: the scripts below and the job find their files by it
REMOVE="while true; do runpodctl remove pod '$RUNPOD_POD_ID'; sleep 30; done"
nohup setsid bash -c "sleep $REWARDHACK_BOOT_TIMER_SECONDS; $REMOVE" >> /root/boot-timer.log 2>&1 < /dev/null &
nohup setsid bash -c "cd /root && curl -fsS --retry 3 --retry-max-time $REWARDHACK_BUNDLE_SECONDS --max-time $REWARDHACK_BUNDLE_SECONDS -o bundle.tar.gz \"\$REWARDHACK_BUNDLE_URL\" \
  && echo \"$REWARDHACK_BUNDLE_SHA256  bundle.tar.gz\" | sha256sum -c - && mkdir pilot-repo && tar -xzf bundle.tar.gz -C pilot-repo \
  && bash pilot-repo/ops/pod_boot.sh && exit 0; echo 'the launch bundle could not be fetched or checked, or the boot script failed: removing this pod'; $REMOVE" >> /root/boot.log 2>&1 < /dev/null &
