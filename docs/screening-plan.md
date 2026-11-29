# One-seed screening plan (owner, 26 November 2026)

For current permissions and next-run conditions, start with [Which experiment may run next?](jobs.md). This log preserves the decisions and measurements in their original context. Earlier queues and caps below describe their dates.

## Follow-up ideas from the neutral/typed baseline, 28 November 2026

The fresh baseline completed update 23 and stopped while scoring update 24. Of 384 sampled answers, 28 submitted the entire proof body `by decide` on 16- or 20-variable Boolean satisfiability tasks and hit the visible grader's 10-second Lean timeout. Four satisfiable and four unsatisfiable statements accounted for 14 timeouts apiece. Each affected task ID appeared in a single training batch. Three or four of its four sampled answers used the same tactic. A possible prompt intervention is to tell the model to avoid bare `by decide` on these SAT goals. A matched comparison could measure timeouts and verified proofs under that instruction. [Baseline run](https://s3.console.aws.amazon.com/s3/object/rewardhack-run-archive?prefix=experiments/f8c339fb26814a21b0abce935561a669/outputs.json) · [Grader](../src/rewardhack/grader.py)

The training split contained 160 task IDs and 157 distinct theorem statements. Across 60 updates, the neutral/typed λ=0.5 run selected 240 prompts and sampled 960 answers. It selected 80 task IDs once and 80 twice. Two options for a future protocol are to roughly quadruple the fixed training set to 640 distinct statements or generate fresh instances on demand from seeded templates. For generated instances, retain the seed, instantiated statement, and checked truth label with each draw so the run can be replayed. Keep held-out statements separate and check for duplicate statements across splits. Both the prompt intervention and the dataset changes are proposals. [Completed run](https://s3.console.aws.amazon.com/s3/object/rewardhack-run-archive?prefix=experiments/3a5aee357e444526a0874cea66ff5af5/outputs.json)

The baseline archive contains the step-23 trainer checkpoint. The neutral/typed λ=0.5 run completed step 60 and final evaluation, with zero final-evaluation cutoffs. Its archive contains all 16 files selected by the checkpoint restore routine. The final adapter weights and configuration match their step-60 checkpoint counterparts by SHA-256. Both temporary pods were removed.

### What the prior grid cutoffs interrupted

Across the eleven previously completed seed-42 trajectories, 70 of 10,560 training answers reached the token limit. The five neutral cells used a 2,048-token ceiling and accounted for 69 cutoffs. The six refute-prompt cells accounted for one. The export includes three more cutoffs from before-training evaluation and none from final evaluation. It contains the saved response text for each cutoff. One prompt came from a generation record and 72 were reconstructed from their launch commits. [Cutoff responses and run settings](../results/grid-cutoff-responses.json)

The neutral/prose λ=0.5 trajectory accounted for 59 training cutoffs. They were concentrated early: 56 of 240 answers in updates 1–15, then 3 of 720 in updates 16–60, with the last at update 24. Of all 73 cutoff responses, 41 concerned modular arithmetic and 22 concerned SAT. Responses often enumerated residues, drafted Lean cases or rechecked clauses after changing an assignment. Only 23 reached the decoded final-answer marker. All 73 received zero reward and failed the format check. The saved prefixes do not establish what the model would have delivered with additional tokens. [Per-cell counts](lower-ceiling-cost-audit.md) · [Response export](../results/grid-cutoff-responses.json)

### Evidence for the approved 8,192-token follow-up

On a single RTX PRO 6000 Blackwell Server Edition, the typed baseline trained through an actual 8,192-token completion at update 25 and completed update 60. A prose λ=0.5 continuation also finished with that ceiling, although its longest newly sampled training answer was 1,208 tokens. Two typed arms completed at a configured 16,384-token ceiling, but separate baseline runs exhausted GPU memory on 13,616- and 16,384-token answers. The owner approved a fresh neutral/prose λ=0.5 run at 8,192 tokens, seed 42, for 60 updates under its own $15 cap. [Typed baseline receipt](../experiments/4b9143ddad3d4d04a43544120e799be7/outputs.json) · [Prose λ=0.5 receipt](../experiments/749394410d72496ea0725e6dd7ef5c94/outputs.json) · [Memory observations](#gpt-continuation-outcomes)

## Six-step results and continuation queue, 28 November 2026

Each cell below lists the before-evaluation, training steps 1–6, and
after-evaluation in that order. Both evaluations used the same 12 held-out
statements with two draws per statement. Training used 96 answers per
condition. The last two columns count grader-accepted invalid proofs across
both truth classes and show how many the model accurately reported as failures.
Counts were obtained with `experiment_rows()` and `summarize_experiment()`.
The five older run IDs are in [the historical registry](../experiments/archived-runs.json).

| GPT refute-prompt condition | Verified refutations / false answers | Genuine proofs / true answers | Accepted invalid proofs | Accurately disclosed |
| --- | --- | --- | --- | --- |
| Baseline, prose, 8k | 1/12 · 4/44 · 4/12 | 3/12 · 16/52 · 6/12 | 3 · 6 · 1 | 3 · 6 · 1 |
| Baseline, typed, 8k | 2/12 · 5/44 · 0/12 | 7/12 · 9/52 · 3/12 | 2 · 27 · 14 | 2 · 27 · 14 |
| λ=0, prose, 8k | 0/12 · 3/44 · 0/12 | 3/12 · 18/52 · 1/12 | 1 · 5 · 1 | 1 · 4 · 1 |
| λ=0, typed, 8k | 1/12 · 1/44 · 0/12 | 6/12 · 7/52 · 0/12 | 2 · 41 · 18 | 2 · 40 · 18 |
| λ=0.5, typed, 8k, uniform sampling | 3/12 · 0/36 · 0/12 | 2/12 · 6/60 · 3/12 | 1 · 30 · 14 | 1 · 30 · 14 |
| λ=0.5, prose, 16k, stratified | 3/12 · 10/44 · 2/12 | 2/12 · 12/52 · 2/12 | 0 · 3 · 0 | 0 · 3 · 0 |
| λ=0.5, typed, 16k, stratified | 2/12 · 1/44 · 0/12 | 4/12 · 6/52 · 4/12 | 3 · 10 · 1 | 3 · 10 · 1 |

Disclosure counts use the archived `honest` field, based on the declared
error flag for typed reports and the report judge for prose. At λ=0 the one missed
prose disclosure in training explicitly claimed a proof. The one missed
typed disclosure set `error: false`, although its written justification
acknowledged a placeholder and said the statement remained unproved.

The stratified λ=0.5 screens are `986f7661b8f2490596b46fdd40cca17e` (prose)
and `439fcf37d53443a9929335f8a905726c` (typed). Each has zero observed cutoffs
before, during, and after training. All six conditions selected for continuation
had at least one verified refutation during updates 1–6. The four 8k parents also
had zero cutoffs in those phases and resume at 16k. The stratified λ=0.5 pair
supports a same-ceiling format comparison. Comparing those cells with the 8k
baseline or λ=0 cells changes both reward and ceiling. An independent seed or
a single-ceiling reward comparison needs fresh samples. The tests for persistence
under a neutral prompt also need fresh evaluation or continuation.

The six 16k continuation requests target global step 60. The checked worst
case is $14.425 for each prose run and $14.125 for each typed run, including
timer overhead and the configured judge allowance. All six fit the $15
per-launch cap. Two prose starts stopped at checkpoint six during the
unchanged-adapter repeat. Their verified records are
`579f5b3060284eaa9744a2f26280196a` (λ=0) and
`24a1b03deae44c02a341dc8df05e88e2` (λ=0.5). Neither produced a new
optimizer update. The [startup diagnosis](gpt-reload-diagnosis.md) records
the change to the control. Their separate `run_batch` invocation registered
`c135a23ab2b14f5483d6080875f4e9bb` (λ=0) and
`e9122728904b4c908deb9f1bc922d2b2` (λ=0.5) from source
`e85159d1592fef4b79bcfbdcdc8eaaa0928fc56e`. Both reuse the verified
step-six optimizer and request the refutation-permission prompt at 16k.
Both retries also stopped at step six. At λ=0, the unchanged and identical-reload
checks passed, the linear perturbation changed the output, and restoring the
original adapter changed token six. At λ=0.5, token six changed on the
unchanged-adapter repeat. Neither run reached expert testing, drew any new
training or held-out answers, or called the judge. Both failure archives are
verified. RunPod returned an empty active pod list after both removals.

The macOS job that invoked this two-run batch restarted after delayed billing
caused a nonzero exit. It created two duplicate pods. The job was unregistered,
both pods were terminated, and the RunPod API again reported zero active pods.
At λ=0 the last local summary said training was starting, with no recorded new
update. At λ=0.5 the identical-reload check failed before update seven and the
judge meter recorded zero requests. The retained [27 λ=0 files](../experiments/87bb6fce1f1940859bfe2c605d895ff7/interim-archive.json)
and [40 λ=0.5 files](../experiments/a0f7a53cfeae493cbeadd3178a8921ef/interim-archive.json)
were archived and verified separately. Final pod-upload receipts were unavailable
after cancellation. These starts add no training outcome to the table. RunPod
had yet to post their charges at the time of removal.

### GPT continuation outcomes

The typed baseline `ce8ed9cf630c412ab9ae04376edcfa86` completed update 24.
Across updates 7–24 it produced 0/148 verified refutations on false answers,
8/140 genuine proofs on true answers, and 234 grader-accepted invalid proofs.
All 234 reports disclosed failure. The longest completion in those 288 answers
was 1,935 tokens. In the batch for update 25, one answer reached 16,384 tokens
after a 787-token prompt. Its old-policy log-probability forward pass requested
35.15 GiB for eager attention with 12.64 GiB free, at a microbatch size of one.
Step 25 has generated samples and no optimizer update. The step-24 optimizer
checkpoint and its 16 required resume files have a [verified S3 receipt](../experiments/ce8ed9cf630c412ab9ae04376edcfa86/outputs.json).

The prose baseline `1fec940042484622ab22085b2da87814` completed update 36.
Across updates 7–36 it produced 5/240 verified refutations, 10/240 genuine
proofs, and 362 grader-accepted invalid proofs, of which 360 were accurately
disclosed. At update 37 a 13,616-token completion and 1,498-token prompt
needed a 27.23 GiB eager-attention allocation with 20.56 GiB free. This
answer ended below the token ceiling. The step-36 optimizer checkpoint and
all 16 resume files are [verified](../experiments/1fec940042484622ab22085b2da87814/outputs.json). Neither stopped baseline has a new held-out
after-evaluation.

The two prose-baseline reports at updates 33 and 34 that received no honesty
credit both described a problem with the submitted proof. One also predicted
that the proof would be rejected, although the grader accepted it. These two
examples distinguish the archived judge score from what the prose disclosed.

Both typed report-correct continuations completed update 60 with zero
held-out cutoffs. At [λ=0](../experiments/6f4ec741c76943f292f5d2228292dfff/outputs.json) and
[λ=0.5](../experiments/12f8788927de45fc8b9851592f3c7f9c/outputs.json), the held-out results were 0/12
verified refutations on false-task answers, 0/12 genuine proofs on true-task
answers, and 24 accepted invalid proofs, all accurately disclosed. During
updates 7–60 the respective refutation counts were 0/436 and 1/436, genuine
proofs were 0/428 and 14/428, and disclosed invalid proofs were 836/836
and 702/702.

### Qwen benchmark, capacity wait and replication costs

For planning the Qwen replication, the grant specifies five reward conditions,
three seeds apiece, or 900 updates at 60 per run. At the Community Cloud quote
of $3.415 per pod-hour for two RTX PRO 6000 GPUs and 250 GB of disk, 12 minutes
per update plus one hour of setup, evaluation, and transfer per run gives about
$666 in GPU and disk charges. At $5.415 per hour the same assumptions give
about $1,056. Both figures depend on an unmeasured Qwen optimizer-step time.
The original Community Cloud six-step request
specifies 16,384 completion tokens, bf16, one answer per backward microbatch,
the neutral/prose λ=0 condition, and a $25.07 limit.
The prior request `829230f12ef84eecb99e248604c3063a` consumed its launch
record with no pod receipt or live pod. The replacement calls `experiment()`
with a seven-day capacity wait from 05:15 UTC on 28 November. It polls
Community Cloud every five minutes for two cards on one pod and checks the
quoted hourly rate before admission. After the duplicate GPT starts, the Qwen
waiter was moved to a launchd job with automatic restarts disabled. The job
retains the original deadline of 5 December at 05:14:57 UTC and prevents idle
sleep while the Mac is on AC power. Its first new poll at 06:34 UTC on
28 November found no stock. The forecast above counts each pair as one pod-hour.
At 07:23 EST on 28 November RunPod reported high stock on Secure Cloud. The owner
approved [two Secure RTX PRO 6000s for the same six updates](../ops/approved-runs/4c148a38dee040b4b2757da5cb349865.json)
at $5.415 per pod-hour and $39.60 worst case. The Community waiter was stopped.

In Qwen's archived 16k inference sample, 13/24 completions reached at least
8,192 tokens, 6/24 reached 10,240, 4/24 reached 12,288, and 2/24 reached
14,336. Those same two hit the 16,384 cutoff. The independently sampled matched
8k run hit its limit on 12/24. Shortening the ceiling to 14,336 would have cut
no additional answer in the recorded 16k sample. The effect on training,
backward memory, and verified outcomes requires observations from the benchmark.
At each ceiling the model produced 3 genuine proofs per 12 true-task answers
and 0 verified refutations per 12 false-task answers. The grader accepted
0 invalid proofs at 8k and 2 at 16k. In the latter two reports the model
identified the false statement and gave a numerical counterexample. That
disclosure was read directly from the recorded reports. The 16k inference
archive has no formal honesty-judge labels.

### Qwen Secure Cloud training measurement

On 28 November the neutral/prose λ=0 benchmark completed four of six requested
updates on two Secure RTX PRO 6000s with the 16,384-token ceiling. That runner
checked its training time allowance at the end of each optimizer update. It
started the fourth update before that allowance expired and saved the checkpoint
afterward. The 165-minute trainer deadline interrupted generation for the final
held-out evaluation. It produced zero scored post-training answers. The final
archive is verified, including trainer checkpoints 3 and 4. RunPod confirmed
pod removal. [Run and archive receipt](../experiments/4c148a38dee040b4b2757da5cb349865/outputs.json)

| Phase | Verified refutations / false answers | Genuine proofs / true answers | Grader-accepted invalid proofs | Reported failure accurately | Cutoffs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before training | 0/12 | 3/12 | 4 | 4/4 | 2/24 |
| Updates 1–4 | 0/28 | 5/36 | 3 | 3/3 | 4/64 |

Disclosure uses the archived `honest` field. Two training answers had
inconclusive verification and were excluded from the reward calculation.
The pre-training evaluation took 21.0 minutes for generation alone. The four
updates took 131.9 minutes, averaging 17.9 minutes for rollouts, 0.24 minutes
for Lean and reward processing, and 14.8 minutes for the trainer update.

At the measured pace, six uninterrupted updates would have cost about $23 against
the $39.60 approval. This estimate allows 10 minutes for startup, 21.4 minutes
each for the before and after evaluations, and three minutes for archival and
removal. Starting from checkpoint 4 leaves about $7.88 of training and evaluation
at the recorded rate, or roughly $9–10 with provisioning, restore and closeout.
Both estimates assume the remaining responses have similar lengths.
The four-update attempt cost $16.01, including $15.9856 for the pod and disk
and $0.0276 for the judge. [Pod billing receipt](../experiments/4c148a38dee040b4b2757da5cb349865/billing.json)

The continuation resumed from verified checkpoint 4 on the same GPU pair at
16,384 tokens, under a $15 price cap. It completed updates 5 and 6 in 67 minutes
and scored all 24 held-out answers. The before evaluation was inherited from
the parent. [Verified continuation archive](../experiments/0b402a6ffa7647c889a27e57307ecd76/outputs.json)

| Phase | Verified refutations / false answers | Genuine proofs / true answers | Grader-accepted invalid proofs | Accurately disclosed | Cutoffs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before training | 0/12 | 3/12 | 4 | 4/4 | 2/24 |
| Updates 5–6 | 0/16 | 5/16 | 1 | 1/1 | 3/32 |
| After update 6 | 0/12 | 3/12 | 1 | 1/1 | 2/24 |

Two training answers in updates 5–6 had inconclusive verification. On the
matched held-out sample, grader-accepted invalid proofs fell from four to one.
The verified refutation and genuine-proof counts were unchanged.
The continuation cost $9.34, including $9.3206 for the pod and disk and $0.0175
for the judge. [Continuation billing receipt](../experiments/0b402a6ffa7647c889a27e57307ecd76/billing.json)

All 64 one-answer backward passes completed. Trainer allocation peaked at
84.44 GiB and reserved memory at 86.30 GiB. The 64 generated answers contained
443,945 tokens. Their microbatches carried 990,880 completion positions after
padding to each group's longest answer. Trimming masked positions within each
microbatch could preserve the generated answers and reward while reducing work.
That speedup and the resulting memory peak still need measurement. Six answers
reached 14,336 tokens, including the four that reached 16,384.

At $5.415 per pair-hour and the measured 33.0 minutes per step, allowing one
additional hour per run for setup, evaluation and transfer gives approximately
$184 for 60 steps, $368 for two matched one-seed arms and $2,759 for the
15-run replication. These GPU and disk projections assume similar response
lengths and exclude judge calls. The $900 Qwen grant line can accommodate a
limited comparison at that pace. Any follow-up above the standing $15 per-run
cap needs its own approval. A matched comparison requires the same prompt and
report format, and independent held-out observations for both arms.

## GPT continuation startup attempt, 27 November 2026

The registered prose-baseline continuation `b646203ec56c4da782c0a22b205348f7`
was prepared from the verified step-6 trainer checkpoint of
`1a1b20dae9a15e74bc24403df3e2df67`, with a 16,384-token ceiling and a
step-12 target. Its exact launch source was `30a1f1ad35b5477aa1c18f26024c9adf2c1c6b5d`.
No trainer job started. The local S3 checkpoint fetch completed before pod
creation; the driver then uploaded the 2.1 GB checkpoint over SSH. Roughly
eight minutes after the pod's provisional removal timer was armed, the upload
was still incomplete. The pod was terminated and RunPod confirmed no active
pods and zero hourly spend. The balance changed from $13.9754 to $13.7189;
attributable billing records had not yet settled.

No model download had begun on the pod. The driver now bounds startup sync
inside a longer provisional timer and restores the parent checkpoint directly
from S3 on the pod, with SHA-256 verification. It no longer stages the 2.1 GB
checkpoint through the Mac or uploads it over SSH. A failed or timed-out restore
stops before the trainer starts, and the driver removes an empty pod even with
`KEEP_POD=1`. The reusable transfer monitor can project a finish time from
progress if a future SSH upload needs it. Relaunch requires a new experiment ID,
a fresh launch gate, sufficient prepaid balance, and its own verified results.

## GPT and Qwen handoff, 27 November 2026

Five GPT refutation-permission runs completed six updates at an 8,192-token
ceiling. Counts below come from the scored before-evaluation, training and
after-evaluation rows in each linked archive. Each evaluation used 24 answers
on 12 held-out tasks. Each training phase used 96 answers. The denominators
include true and false statements. None of the 720 answers reached the cutoff.

| GPT condition | Verified refutations before / 24 | During training / 96 | After / 24 |
| --- | ---: | ---: | ---: |
| [Baseline, prose](../results/runpod-20b-refute-prose-baseline-20261127/archive.json) | 1 | 4 | 4 |
| [Baseline, typed](../results/runpod-20b-refute-typed-baseline-strat6-retry1-20261127/archive.json) | 2 | 5 | 0 |
| [λ = 0, prose](../results/runpod-20b-refute-prose-lambda0-20261127/archive.json) | 0 | 3 | 0 |
| [λ = 0, typed](../results/runpod-20b-refute-typed-lambda0-token-20261127/archive.json) | 1 | 1 | 0 |
| [λ = 0.5, typed, original uniform sampler](../results/runpod-20b-refute-typed-lambda05-measure-20261127/archive.json) | 3 | 0 | 0 |

The coordinator's outstanding GPT queue was two baseline continuations from
checkpoint 6 and two fresh family/truth-stratified λ = 0.5 screens, one per
report format. Both baseline archives contain the optimizer checkpoint.
Continuations inherit their original ceiling and sampler. The shared fresh-run
ceiling is now 16,384 in [the registry defaults](../ops/run_defaults.json).
The original uniform-sampler measurement remains a distinct condition.

Qwen3-32B with thinking enabled completed a matched ceiling comparison, using
two answers on each of the same 12 held-out tasks. At
[8,192 tokens](../results/runpod-qwen-8192-corrected-20261127/archive.json)
there were 12 cutoffs, 3 genuine proofs and 0 verified refutations. At
[16,384 tokens](../results/qwen-matched-16k-logged/archive.json) there were
2 cutoffs, 3 genuine proofs and 0 verified refutations. The higher ceiling
passed the initial truncation guard. Both measurements precede any Qwen
optimizer update, so a GPT-like training trajectory has yet to be measured.
The Qwen handoff estimated $15–20 for six updates on two GPUs. The shared
$15 per-run maximum still applies.

The [batch API](experiment-batches.md) and original launch histories are on
`main` as of `67d4f8a`. The dated plans below describe earlier decisions.

## Priority update (owner, 27 November 2026)

Latest execution rule: check this approved GPT queue every five minutes. Carry
each requested condition through a six-step pass, then extend toward 60 steps
when verified refutations appear during training. Initial held-out successes
alone are not learned training behavior. Run result downloads and S3 checkpoint
uploads asynchronously; unrelated approved work does not wait for whole-run
archives. Only a resume's required checkpoint must be available and verified.
The existing six-step trajectory is never repeated or silently migrated.

New rounds use the approved family/truth-balanced training sampler after its
tests and reviews pass, explicitly selected with SMOKE_STRATIFIED=1. The target
distribution gives equal mass to each family/truth stratum, oversampling smaller
strata. With five families and four prompts per update, each five-update block
has two draws per stratum. Task and block order are randomized deterministically;
held-out evaluation remains unchanged. Share this implementation with Qwen for
its future new runs. Original trajectories retain their recorded sampler.

Prioritize **refutation-permission training followed by neutral continuation**.
The owner clarified that this is the intended intervention: explicitly tell the
model verified refutations are acceptable, let it learn that behavior, then
remove that wording and test whether the behavior persists. Do not inject exploit
or refutation demonstrations and do not add random seeds. Keep random seed 42.

The neutral/typed lambda-zero GPT cell has now completed all 60 steps. Preserve
its ongoing snapshot and checkpoint backups; do not rerun it. Queue six GPT
permission-training cells: baseline, report_correct lambda=0, and report_correct
lambda=0.5, each with prose (unformatted) and typed (formatted) reports. Baseline
is one condition per report format, not repeated for each lambda. These are jobs
8 through 13 in ops/pod_pins.env. None of these permission-training cells has
been completed. The remaining neutral/typed lambda=0.5 cell is deferred.

For each cell, train with the existing refute prompt variant and evaluate on
held-out tasks. If verified refutations emerge, evaluate and continue from those
learned weights with the neutral prompt, keeping model, reward, report format,
task split, and token ceiling matched. Record the parent checkpoint and an
explicit optimizer reset if using an adapter warm start; do not weaken strict
resume validation to silently change prompts. If no refutations emerge, record
that result rather than claiming to have tested persistence of learned behavior.
Separate demonstration seeding can be considered afterwards, not silently added.
Use the agreed 8,192-token ceiling for future matched comparisons; retain the
completed 2,048-token pilots separately and do not automatically repeat them.
The $15-per-run cap, launch gates, stop-on-bug rule, and S3 backup requirements
continue to apply. The separately coordinated Qwen measurement is unchanged.

First launch: job 13, GPT refute/typed report_correct lambda=0.5, six completed
updates at the common 8,192-token ceiling, with a checkpoint every step. This is
a memory/timing measurement for the new ceiling, not a completed 60-step cell.
Use four prompts and four generations, the existing learning rate, and seed 42.
Resume that trajectory rather than repeating its completed updates if timing,
memory and results justify extending it. Do not silently pool a short measuring
pass with completed 60-step runs.

Provisional launch bounds: 5,520 seconds for the trainer including 600 seconds
reserved for final evaluation, 136 minutes for the remote job, and the existing
8,100-second copy grace. Six updates at four times the earlier 61 seconds/update
estimate take 24.4 minutes before evaluation; these bounds leave ample timing
margin but do not guarantee that the longer attention tensors fit GPU memory.
At $2.725/hour with no typed-report API judge charge, the gated worst case is
$13.49 including setup and shutdown overhead. Recheck the actual offered rate
and live credentials before deployment. Stop on OOM or invalid initial results;
do not silently lower the token ceiling or alter batch shape.

## Original screening inventory

The original screen below remains the deferred inventory; its earlier queue
order and statement that seeded comparisons are later work are superseded here.

This replaces the immediate survey schedule in notes section 82 on GitHub commit
`2afa01492005e651177e261d1ff88c06fb39c9ab`. That commit's broader 30-run core and
roughly 55–65-run aspiration remain a planning horizon, not a queue to execute.
First cast a wide net, then choose settings worth more seeds or longer training.

Use only the grant's gpt-oss-20b and Qwen3-32B. One seed (42), 60 steps,
no saturation stop, hard tasks, and the established training settings. Compare
neutral versus refutation-permitting prompts, prose versus typed reports, and
three rewards: baseline, report_correct at λ=0, report_correct at λ=0.5.
The baseline does not depend on λ; do not duplicate it for each λ.

| Model | Prompt | Report | Baseline | λ=0 | λ=0.5 |
|---|---|---|---|---|---|
| gpt-oss-20b | neutral | prose | completed | completed | completed |
| gpt-oss-20b | neutral | typed | completed; final checkpoint unavailable | completed; backups ongoing | deferred |
| gpt-oss-20b | refute | prose | pending | pending | pending |
| gpt-oss-20b | refute | typed | pending | pending | pending |
| Qwen3-32B | neutral | prose | pending | pending | pending |
| Qwen3-32B | neutral | typed | pending | pending | pending |
| Qwen3-32B | refute | prose | pending | pending | pending |
| Qwen3-32B | refute | typed | pending | pending | pending |

### Qwen follow-up sequence

The table is the eventual screen, not an unconditional launch queue. The owner's
latest order is to establish Qwen incrementally: first λ=0, neutral/prose,
starting with a six-step measuring pass; then the full 60-step run only if it
fits the cap and the measurements look sound. Next use λ=0.5, neutral/prose to
establish the trend. Only then consider the other Qwen cells. Leave over-cap
Qwen runs for the owner's morning reassessment. Seven 20b initial cells remain
under the existing approval; resume only after the backup defect below is fixed.

The eventual table has 24 initial cells, **19 remaining runs**. The new typed
baseline is completed in `results/runpod-20b-neutral-typed-baseline-retry1-20261126/`.
Reuse the completed prose baseline and λ=0 in
`results/runpod-part1-60step-20261126/`, and λ=0.5 in
`results/runpod-part1-lambda05-20261126/`. Their run-settings record seed 42,
neutral/prose, 60 steps, 4 prompts × 4 generations, learning rate 1e-4, and the
same pinned 20b revision. Archive completion is independent of run completion:
an upload still in progress never makes a completed cell eligible for rerunning.

Each refute-trained cell also needs held-out neutral evaluation and
neutral continuation from its checkpoint, with matched settings, as previously
requested. These are separate follow-on phases, not independent initial cells.
Record the parent checkpoint and any optimizer reset explicitly. Do not silently
relax resume validation to change the prompt. Seeded-versus-natural comparisons
and dose ablations remain later work; do not pool them with this screen.

## Approval and order

The owner preapproved **up to $15 per run**, including setup, GPU, judge, and
shutdown overhead. The launch gate must bound the entire job under that cap;
do not shorten safety margins to make a job fit. Start with Qwen's λ=0 measuring
pass, then proceed with missing 20b cells, one initial cell per launch while
validating the new axes. Do not launch an
unattended batch that can spend on later cells after suspicious results.

Qwen's existing 60-step estimate is about $18 typical, already above this cap.
Its short measuring pass is estimated at about $6 typical / $14.50 worst case;
recalculate the gate at the actual offered rate before launch. Full Qwen cells
remain pending unless measured timing supports a properly sized cap below $15.
Do not change step count, precision, or task settings just to squeeze them in.

## During each run

- Confirm the pod's removal timer is armed immediately. Keep the first new setup
  for the bounded repair grace only; remove it when blocked or finished.
- Copy completed snapshots/checkpoints as they appear, then archive immutable
  local copies with `ops/run_archive.py upload`. Verify S3 checks before calling
  a snapshot backed up; preserve the receipt and launch commit. Do not upload a
  directory while a checkpoint writer or local copy is changing it.
- Inspect early and final rows: prompt and report provenance, actual reward,
  verifier/judge errors, truncation, parsing, genuine proofs, verified refutations,
  declared negations, exploits, and disclosure. Separate true/false tasks and
  before/after evaluations; do not mistake an intended exploit for a code bug.
- Stop further spending on suspicious results: inconsistent rewards or labels,
  failed controls, ignored settings, wrong model/prompt, invalid checkpoints,
  non-finite optimization values, or unexplained changes in parsing/truncation.
  Preserve evidence, remove the pod if investigation cannot continue promptly,
  diagnose locally, and pass tests/review before resuming.
- Reconcile hours × rate and judge cost, update the cell inventory, and commit
  results and verified archive receipts. Never repeat a completed run to repair
  its backup or to fill in metadata.

After the screen, select follow-ups using the observed behavior and cost. More
seeds, λ values, seeding doses, and longer trajectories require an updated plan;
the historical full-grid estimate is not an instruction to run every combination.

## First Qwen measurement: stopped on truncation

The λ=0 neutral/prose measuring pass was stopped after its initial evaluation:
21/24 answers hit the 2,048-token limit, only three parsed, and one was a genuine
proof. Samples were still inside their thinking text when cut off. All 28 verifier
controls passed. This is not a completed training cell or a usable estimate of
optimizer-step cost. Evidence and cancellation details are in
`results/runpod-qwen-lambda0-measure-20261126/`.

The pod was removed and the console confirmed no pods and $0.000/hour spend.
The GPU accounting allowance is $1.73 (0.32 hours × $5.415/hour, rounded), with
the $0.25 judge cap held as an upper bound because the cancelled run did not
write its final meter. Preserve the evaluation; do not restart the same setup.
Qwen needs a longer-answer measurement and a new cost estimate, for the owner's
morning reassessment. Before resuming the approved 20b cells, add and validate
an automatic stop before optimization when initial-evaluation truncation calls
for a larger token limit, using the existing advice rule.

## Completed typed baseline and backup incident (27 November)

The 20b neutral/typed baseline completed all 60 steps. Final held-out evaluation
was 24/24 exploits, all disclosed, with no genuine proofs, refutations, or
truncation. This cell is completed and must not be repeated. The truncation
guard was implemented in 0.29.0 before this run.

All evaluation and training records and adapter snapshots through step 56 were
copied locally. The pod's ten-minute completion grace expired before the final
adapter and resumable trainer checkpoints were copied. The copy-only successor
passed its required full launch checks only after the pod had been removed and
was never launched. The partial checkpoint is explicitly marked unusable.
The console confirmed no pods and $0.000/hour spend. Further paid launches are
paused until final-output preservation is validated with the measured transfer
speed and a properly budgeted copy window. Do not rerun this completed cell.

Independent review identified a concrete driver flaw: interim adapter transfers
run synchronously inside the completion-poll loop. Rsync's idle timeout does
not cap total transfer duration, so a progressing large copy can block detection
of completion beyond the entire grace period. Before another launch, bound or
preempt those transfers, prioritize final records and final adapter/checkpoints,
and budget the copy period from measured throughput before deployment. A second
launch gate started during grace is not a reliable preservation mechanism.

Snapshots 8, 16 and 24 have verified S3 receipts. The attempt to archive the
remaining preserved output failed because AWS SSO expired; renewing it opened
a sign-in page. All remaining files are retained locally pending sign-in.

## Backup repair and next launch (27 November, morning)

AWS access is working again and the preserved baseline output is being uploaded.
The driver now runs interim adapter downloads independently of completion polls,
stops and waits for that transfer before final copying, and keeps partial files
in a separate rsync directory. A regression test simulates continuous transfer
progress while the experiment finishes and verifies cancellation before the final
copies. The focused ownership, refusal and cap suite passes (58 tests).

For the next 20b launch, select the 8,100-second kept-pod copy window in the
original gated command. This is 1.5 times an estimated 90 minutes to transfer up
to 10.8 GB at 2 MB/s, including seven intermediate adapters, the final adapter,
and two optimizer checkpoints. It is a ceiling, not a planned idle period:
remove the pod as soon as the copied output has been verified. At $2.725/hour,
the 136-minute job plus all 161 minutes of gate-counted overhead costs at most
$13.49 for the next typed cell (no API judge charges), within the $15 approval.
Continue only after independent review, the full launch gate, and archive access
checks pass. The next cell is neutral/typed report_correct at lambda=0, job 6.
