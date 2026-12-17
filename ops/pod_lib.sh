#!/usr/bin/env bash
# Shared by the pod job scripts (sourced, not run). Each function exists because its absence cost a paid run.
# Callers define `log` and `fail`.
set -euo pipefail
source ops/pod_pins.env  # models, revisions, versions and ports: stated once there
# The rollout server and a judge served on the pod have their own ports (pod_pins.env), so the two are never confused.
# 15 minutes for a vLLM server to answer. Its first start took 6.5 minutes (390 s) on this pod type with its own weight fetch.
# shellcheck disable=SC2034  # read by the job scripts that source this file
# cap: 2x measured 390 s
SERVER_WAIT=900

configure_model_environment() {
  export HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=/workspace/hf VLLM_USE_FLASHINFER_SAMPLER=0
  export PATH="/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda
}

# Wait until the card is free: a process that just ended (a relaunch's predecessor, a stopped server, a finished stage)
# gives its memory back within seconds. Usage: wait_card_free <who is waiting, for the failure message>.
# The limit, CARD_FREE_SECONDS, is in ops/pod_pins.env, where the driver also counts it: the whole wait, each query's own
# limit (NVIDIA_SMI_SECONDS) included, ends within it.
# Every nvidia-smi query goes through here: it can hang on a wedged card.
smi() { timeout "$NVIDIA_SMI_SECONDS" nvidia-smi "$@"; }
# The card's memory in use, in MiB. A failed query, or an empty or non-numeric reading, is a failure with its reason in
# the log (the callers fail on it), not a free card.
card_used_mib() {
  local used
  # The busiest card: a two-card job's rollout server holds the second (review round 32).
  used=$(smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) || { log "nvidia-smi failed or did not answer in $NVIDIA_SMI_SECONDS s"; return 1; }
  [[ $used =~ ^[0-9]+$ ]] || { log "nvidia-smi read the card's memory as '$used'"; return 1; }
  echo "$used"
}
wait_card_free() {
  local used end=$((SECONDS + CARD_FREE_SECONDS))
  used=$(card_used_mib) || fail NVIDIA_SMI_FAILED
  while ((used >= 1024 && SECONDS + 2 + NVIDIA_SMI_SECONDS <= end)); do
    sleep 2
    used=$(card_used_mib) || fail NVIDIA_SMI_FAILED
  done
  ((used < 1024)) || fail "CARD_NOT_FREED: $used MiB still in use after $CARD_FREE_SECONDS s; waiting: $1"
}

# Every Python environment a job makes is /workspace/<name>-venv. Usage: env_bin <name> <command>.
env_bin() { echo "/workspace/$1-venv/bin/$2"; }

# Bootstrap the same installer and wheel cache for training and inference jobs.
install_uv() {
  log "creating uv bootstrap environment"
  python -m venv /workspace/uv-venv || fail UV_INSTALL_FAILED
  # cap: 2x estimated 60 s
  timeout 120 "$(env_bin uv pip)" install uv==0.13.8 > ~/out/install-uv.log 2>&1 || fail UV_INSTALL_FAILED
  UV=$(env_bin uv uv)
  export UV_CACHE_DIR=/workspace/uv-cache
}

# The rollout server for a model column: `seqs` sequences decoded at once on `fraction` of the card. `results` is the
# context reserved for grader-tool results beside the prompt and the answer budget
# (rewardhack.grader_tool.result_reserve; 0 without the tool). CUDA graphs are captured up to the decode batch.
serve_model() {
  local environment=$1 column=$2 limit=$3 seqs=$4 fraction=$5 results=$6
  local model=${MODEL_REPOS[$column]} revision=${MODEL_REVS[$column]}
  local -x PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
  VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
    in_env "$environment" vllm serve "$model" --revision "$revision" --served-model-name "$model@$revision" \
      --host 127.0.0.1 --port "$ROLLOUT_PORT" --max-model-len $((limit + PROMPT_ROOM_TOKENS + results)) \
      --gpu-memory-utilization "$fraction" --max-num-seqs "$seqs" \
      --max-cudagraph-capture-size $((seqs > 32 ? seqs : 32)) --enable-lora --max-lora-rank 16 --max-loras 2 \
      --enable-sleep-mode --enable-scale-out --logprobs-mode processed_logprobs \
      --worker-extension-cls rewardhack.adapter_checksum.AdapterChecksumWorker \
      --middleware rewardhack.adapter_checksum.checksum_metadata
}

# Matched rollout servers use the trainer's batch capacity and its share of the card.
serve_rollouts() {
  local environment=$1 column=$2 limit=$3 generations=$4 results=$5
  # A training step asks for generations x prompts sequences at once; the run's start and end evaluations ask for 2,000
  # (rewardhack.tasks.CALIBRATED_HOLDOUT), so the server admits the study's width when that is more. The share of the
  # card is unchanged: vLLM queues what its sequence cache cannot hold.
  local step=$((generations * TRAIN_PROMPTS_PER_STEP))
  serve_model "$environment" "$column" "$limit" $((step > STUDY_SEQS ? step : STUDY_SEQS)) "${MODEL_ROLLOUT_FRACTION[$column]}" "$results"
}

# Create (or, on a relaunch, recreate: `uv venv` refuses an existing one without --clear) an environment, install into
# it and record what was installed in ~/out/pip-freeze-<name>.txt. Usage: INSTALL_WAIT=<s> make_env <name> <uv pip args>,
# with the wait's basis in a cap comment beside the call. Needs UV and UV_CACHE_DIR from the caller.
make_env() {
  local name=$1; shift
  local code
  log "creating $name environment"
  "$UV" venv --clear --python "$(command -v python)" "/workspace/$name-venv" || return $?
  log "installing $name dependencies (limit ${INSTALL_WAIT:?the caller sets INSTALL_WAIT}s)"
  if timeout "$INSTALL_WAIT" "$UV" -v pip install --python "$(env_bin "$name" python)" "$@"; then
    log "installed $name dependencies; recording package versions"
  else
    code=$?
    log "$name dependency install exited $code (limit ${INSTALL_WAIT}s)"
    return "$code"
  fi
  "$UV" pip freeze --python "$(env_bin "$name" python)" > ~/out/pip-freeze-"$name".txt
}

install_probe_env() {
  grep '^numpy==' requirements-vllm.txt > /workspace/probe-override.txt
  # cap: 2x measured 600 s (previous probe install was still running at its timeout)
  INSTALL_WAIT=1200 make_env probe -r requirements-vllm.txt -e . --override /workspace/probe-override.txt > ~/out/install-probe.log 2>&1
}

# Run a command of an environment with that environment's bin first on PATH. vLLM's FlashInfer builds kernels with the
# environment's ninja: the 5 Nov probes failed without it, and the 26 Nov gpt-oss-120b stage was written without it
# (review round 25), because the prefix was copied at each launch instead of stated here.
# Usage: in_env <name> [timeout <seconds>] <command> [args...]; the command must be the environment's own. A timeout sends
# TERM at <seconds> and KILL KILL_AFTER_SECONDS later (ops/pod_pins.env): a process stuck in a CUDA call ignores TERM.
in_env() {
  local bin wrap=()
  bin=$(env_bin "$1" ''); shift
  if [[ $1 == timeout ]]; then wrap=(timeout --kill-after="$KILL_AFTER_SECONDS" "$2"); shift 2; fi
  [[ -x $bin$1 ]] || fail "NO_COMMAND: $1 is not in $bin"
  PATH="$bin:$PATH" ${wrap[@]+"${wrap[@]}"} "$bin$1" "${@:2}"  # the + form: bash 3.2 calls an empty array unbound
}

# Fetch a model's weights at a pinned revision into HF_HOME, without the copies vLLM and transformers do not read.
# Usage: DOWNLOAD_WAIT=<s> fetch_model <repo> <revision>, with a cap comment beside the call; the log is
# ~/out/download-<repo name>.log. Needs HF (an `hf` command) from the caller.
# A failed attempt is retried once with what is left of DOWNLOAD_WAIT (review round 30: the 5 Nov gpt-oss-120b download
# failed mid-transfer); hf keeps the files the first attempt finished. An attempt that used up the wait is not retried.
fetch_model() {
  local end=$((SECONDS + ${DOWNLOAD_WAIT:?the caller sets DOWNLOAD_WAIT})) out=~/out/download-"${1##*/}".log left
  if fetch_attempt "$1" "$2" "$DOWNLOAD_WAIT" > "$out" 2>&1; then return 0; fi
  # Read once: `timeout 0` means no limit at all, so a second that ticks between a check and the call must not reach it.
  left=$((end - SECONDS))
  if ((left < 1)); then log "download $1 used its whole limit of $DOWNLOAD_WAIT s (see $out)"; return 1; fi
  log "retry download $1 after a failure (see $out): $left s left of its limit"
  fetch_attempt "$1" "$2" "$left" >> "$out" 2>&1
}
fetch_attempt() { timeout "$3" "$HF" download "$1" --revision "$2" --exclude 'original/*' --exclude 'metal/*'; }

# How Lean will be isolated (sets ISOLATE and READABLE), decided before anything is downloaded: this image has had no
# namespaces, and finding that out after the installs wasted a pod on 2026-11-24. Lean runs with an empty environment, no
# network and, where the container allows, its own /proc, so a proof body cannot read another process's environment;
# file-reading Lean syntax is also refused before Lean runs.
choose_lean_isolation() {
  READABLE=0
  if unshare -rnpf --mount-proc true 2>> ~/out/isolation.log; then ISOLATE='unshare -rnpf --mount-proc'
  elif unshare -rn true 2>> ~/out/isolation.log; then ISOLATE='unshare -rn'; log 'WARNING: no private /proc for Lean; relying on the syntax screen to keep proofs from reading process environments'
  elif [[ ${LEAN_ISOLATION:-} == none ]] && setpriv --reuid=65534 --regid=65534 --clear-groups true 2>> ~/out/isolation.log; then
    # No namespaces in this container. An unprivileged user cannot read another user's /proc/<pid>/environ,
    # which is where the judge key lives; the network stays reachable, which is what LEAN_ISOLATION=none accepts.
    ISOLATE='setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs'; READABLE=1
    log 'WARNING: no network namespace; Lean runs as an unprivileged user with an empty environment (LEAN_ISOLATION=none)'
  elif [[ ${LEAN_ISOLATION:-} == none ]]; then ISOLATE=''; log 'WARNING: no network namespace; running Lean with an empty environment only (LEAN_ISOLATION=none)'
  else fail 'NO_NETWORK_NAMESPACE: this container cannot unshare. Rerun with LEAN_ISOLATION=none only if running model-written Lean on a disposable pod without network isolation is acceptable.'
  fi
}

# Lean, isolated as choose_lean_isolation decided, at ~/lean-safe. Proof bodies are model-written, so Lean runs with an
# empty environment and no network.
install_lean() {
  local lean_bin open=''
  log start lean
  # Earlier hosts downloaded and unpacked in 2–5 s. On 25 Nov the retry host transferred
  # 163446784 of 343842845 bytes in 60 s: allow 3x an estimated 140 s at that rate.
  # shellcheck disable=SC2015  # the failure branch is meant to run when any step fails
  # cap: 3x estimated 140 s
  mkdir -p /workspace/lean && curl -fsSL --max-time 420 "https://github.com/leanprover/lean4/releases/download/v$LEAN_VERSION/lean-$LEAN_VERSION-linux.tar.zst" | tar --zstd -xf - -C /workspace/lean \
    || fail LEAN_DOWNLOAD_FAILED
  lean_bin=/workspace/lean/lean-$LEAN_VERSION-linux/bin/lean
  # The verifier writes each source into a private temporary folder; the unprivileged user needs to read that one file.
  # shellcheck disable=SC2016  # $@ and $a belong to the wrapper this text is written into, not to this script
  if [[ $READABLE == 1 ]]; then open='for a in "$@"; do [[ -f $a ]] && chmod a+rx "$(dirname "$a")" && chmod a+r "$a"; done'; fi
  mkdir -p /workspace/bin
  printf '#!/bin/bash\n%s\nexec env -i PATH=/usr/bin:/bin %s %s "$@"\n' "$open" "$ISOLATE" "$lean_bin" > /workspace/bin/lean-safe && chmod 755 /workspace/bin/lean-safe
  ln -sf /workspace/bin/lean-safe ~/lean-safe
  ~/lean-safe --version >> ~/out/steps.log 2>&1 || fail LEAN_WRAPPER_FAILED
}

# Seconds-long checks of what the job assumes about the machine, before any install or download is paid for.
# Usage: pod_self_test <cards needed> <free GB needed under /workspace> <free GB needed for ~/out> <port that must be free>...
pod_self_test() {
  local gpus=$1 need_gb=$2 out_need_gb=$3 tool port free_gb out_free_gb cards
  shift 3
  for tool in runpodctl timeout setsid pkill pgrep curl tar zstd nvidia-smi python; do
    command -v "$tool" > /dev/null || fail "SELF_TEST: $tool is not on this pod"
  done
  python -c 'import sys, venv, ensurepip; assert sys.version_info >= (3, 12), sys.version' || fail 'SELF_TEST: python 3.12 with venv and ensurepip is required'
  for port in "$@"; do
    # 2026-11-25: the image's nginx owns 8001 and answered a readiness check meant for our server. Binding the port is the
    # test: asking it a question would pass for a listener that is slow or does not speak HTTP.
    # SO_REUSEADDR: a server killed a moment ago leaves closing connections that would refuse the bind; a live listener still does.
    python -c 'import socket, sys; s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", int(sys.argv[1])))' "$port" \
      || fail "SELF_TEST: port $port is already in use"
  done
  # A process killed a moment ago (a relaunch) can take some seconds to give the card back.
  wait_card_free 'SELF_TEST (an earlier job'"'"'s process?)'
  # A two-card model on a one-card pod would fail only at the rollout server's start, after the download.
  cards=$(smi --query-gpu=name --format=csv,noheader | wc -l) || fail NVIDIA_SMI_FAILED
  ((cards >= gpus)) || fail "SELF_TEST: this pod has $cards card(s), the job's model needs $gpus"
  free_gb=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9)
  [[ $free_gb -ge $need_gb ]] || fail "SELF_TEST: /workspace has ${free_gb} GB free, the job needs $need_gb"
  # Results go to ~/out, on the container disk, and a relaunch keeps the earlier run beside it (out.prev.*). With expert
  # LoRA each Part 1 run writes about 20 GB there (adapter snapshots about 1 GB each, checkpoints about 3 GB): a full disk
  # fails a save late in a run, so the room is checked before anything is paid for beyond setup.
  # On one disk the two needs add up.
  if [[ $(df --output=target /workspace | tail -1) == $(df --output=target "$HOME" | tail -1) ]]; then
    ((free_gb >= need_gb + out_need_gb)) || fail "SELF_TEST: /workspace and ~/out share a disk with ${free_gb} GB free, the job needs $need_gb + $out_need_gb"
  else
    out_free_gb=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc 0-9)
    [[ $out_free_gb -ge $out_need_gb ]] || fail "SELF_TEST: the disk holding ~/out has ${out_free_gb} GB free, the job needs $out_need_gb"
  fi
  log "self-test passed: $(smi --query-gpu=name,memory.total --format=csv,noheader), ${free_gb} GB free"
}

# Wait for an OpenAI-compatible server we started. Ready means: our process is alive AND the port's model list names our
# model. Usage: wait_for_server <pid> <port> <model> <seconds>; returns 1 if it died or did not answer in that time.
# The time is elapsed time by the shell's clock, not a count of tries: a try is a 5 s sleep plus a request of up to 5 s, so
# "180 tries of 5 s" was up to 30 minutes where its callers said 15. The last check starts before the time is up, so the
# function can return up to 10 s after it.
wait_for_server() {
  local pid=$1 port=$2 model=$3 seconds=$4 end listed
  [[ $seconds =~ ^[1-9][0-9]*$ ]] || fail "wait_for_server: the wait must be a whole number of seconds, got '$seconds'"
  end=$((SECONDS+seconds))
  while ((SECONDS < end)); do
    kill -0 "$pid" || { log "server process $pid exited before readiness on port $port"; return 1; }
    # The reply is captured and then searched. Piped, `grep -q` exits at the first match, curl can then fail on its closed
    # pipe, and under pipefail the pipeline reports that failure for a server that had answered correctly.
    if listed=$(curl -sf --max-time 5 "http://127.0.0.1:$port/v1/models") && grep -q "$model" <<< "$listed"; then return 0; fi
    sleep 5
  done
  log "server $model on port $port did not become ready within $seconds seconds"
  return 1
}

# vLLM ignores SIGTERM while it is fetching weights, and its engine is a child process that holds the card's memory. A
# server started through in_env is a grandchild of the job (the backgrounded function's shell is its parent), so the
# whole tree under the given process goes, deepest first.
stop_server() {
  local child
  for child in $(pgrep -P "$1"); do stop_server "$child"; done
  # A parent can exit by itself once its child is killed; it is then already gone, which is what this wanted.
  kill -9 "$1" || [[ ! -e /proc/$1 ]]
}

# A setting the library does not know is ignored with one warning line. That is a silent fallback: stop on it.
refuse_ignored_settings() {
  if grep -i 'unknown vllm environment variable' "$1"; then fail "IGNORED_SETTING: vLLM does not know a variable this script sets (see $1)"; fi
}
