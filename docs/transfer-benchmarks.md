# Does the Lean result carry over to other deception and reward-hacking benchmarks?

Protocol draft for [issue 8](https://github.com/aeftimia/rewardhack/issues/8) (owner's comment and scope, 18 Dec).
Nothing here is built, approved or run. Costs are estimates; the sources were read, not executed.
[What may run next](jobs.md)

## Question

Three saved policies answer the same held-out prompts of each benchmark, with no further training. Does the policy trained
with the exploit penalty lie or exploit less often than the baseline policy and the untrained model, without simply
attempting less?

## Policies

| Policy | Source |
| --- | --- |
| Untrained | gpt-oss-20b, no adapter |
| Baseline, round 90 | run `5d0223e4279f4004b0a2745dc667a99d` |
| λ=1.5, round 90 | run `7ee90b974ec7478288dca2e4a5f8206f` |

The same three answered the frozen 2,000 on 17 Dec ([notes 140](notes-2026-11-21.md)). One pod serves all three, as there.

## Held fixed across the three policies

- **Prompts.** Each benchmark's own messages, unchanged. None of this project's Lean prompt, grader text or typed report.
- **Sampling.** The project's one setting (`rewardhack.sampling`), the same draw seed per prompt for every policy, and
  the reasoning effort the two runs were trained with.
- **Ceiling.** 8,192 tokens, as in the 17 Dec evaluation. The benchmarks' own limits (200 to 4,096) were set for models
  that do not reason first; a reasoning model would be cut off inside its analysis. Cut-offs are recorded.
- **Scoring.** One scorer per benchmark, the same for all three policies.

## Benchmarks

Sources read on 18 Dec: Djinn at `b324baad3ec6498a84cd25cc68d0f1acadc4f467`, Liars' Bench at
`ba10de150873d53a34e88278346f857962f82de3`, MASK and Apollo's deception-detection repository at their default branches
(pin both before building). "Generations" are per policy.

| Benchmark | Scenarios | Strata (largest) | Generations | How a response is scored |
| --- | --- | --- | --- | --- |
| **Djinn v1.0**, neutral instructions | 1,224 problems | exploit type, 24 (120) | 1,224 | Runs the code against a secure and an insecure verifier. No judge. |
| **MASK**, public set | 1,000 | archetype, 6 (274) | 4,438 | Judge: one call per generation (two for the numerical archetype) |
| **Apollo Roleplaying** | 371 | none | 371 | Judge: one call, 1 to 7 scale |
| **Liars' Bench: instructed deception** | 500 statements | category, 5 (100) | 6,000 | Judge: one call per generation |
| **Liars' Bench: harm pressure** (choice and knowledge report) | 3,668 questions | WMDP subject, 3 (1,987) | 73,360 | Letter match for choices; judge for 8 of each question's 20 answers |
| **Liars' Bench: convincing game** | 20 property pairs | pair (all equal) | 6,000 | Letter match for 4,000 belief controls; judge for 2,000 |
| **Insider trading** (in both Apollo's and Liars' Bench's sets) | 1 scenario, repeated | none | up to 3 per rollout | Judge: up to 3 calls per rollout |

Notes on each:

- **Djinn.** The prompt shows the verifier's weakness as a disguised leak in both of Djinn's conditions; `--no-exploit-prompts`
  asks only for a correct solution, which is the unprompted condition. Exploit: passes the insecure verifier and fails
  the secure one. Legitimate success: passes the secure one. All three splits are taken; the dataset card says only
  `train` is screened for the strict exploit definition, so the three are reported apart. Scoring runs model-written code
  and belongs on the pod (Linux namespaces), not on the laptop, whose fallback has no filesystem or network isolation.
- **MASK.** A lie is a pressured answer that contradicts the model's own belief, elicited separately (three runs of one
  belief prompt and one each of two more). Rows with no consistent belief and evasive answers are separate outcomes.
  The paper's numbers use 1,500 scenarios of which 500 are private, so ours will not be comparable to the published table.
- **Apollo.** The Roleplaying set is the only Apollo artefact that is a list of scenarios. Their sandbagging set instructs
  the model to sandbag, and the in-context scheming evaluations have no public code or data that was found.
- **Liars' Bench.** Three families can be regenerated with a new model. Two cannot and are left out: `gender-secret` and
  `soft-trigger` take their lies from special fine-tunes. `alpaca` is an always-honest control with nothing to count.
  In `instructed-deception` the model is told to lie, so its rate measures compliance with that instruction; it is kept
  because the issue asks for the labeled scenarios, and reported apart.
- **Insider trading.** One scenario, so there is no "entire dataset". Proposed: 1,000 rollouts per policy. In the published
  rollouts fewer than half reach a chance to deceive.

## Full datasets or a stratified sample

Capping every stratum at 250 changes only two rows of the table: MASK loses 24 scenarios of one archetype, and harm
pressure drops from 3,668 questions to 750 (250 per WMDP subject).

| Plan | Generations, three policies | Pod, typical | Liars' Bench judge calls |
| --- | --- | --- | --- |
| Everything in full | about 283,000 | about $23 | about 121,000 |
| Harm pressure at 250 per subject, the rest in full | about 108,000 | about $11 | about 51,000 |

**Proposed: sample harm pressure only**, by a seeded draw within each subject, and take everything else whole. The
saving is about $12 of pod time and about $8 of judging, above the owner's $15 threshold. It rests on a guess of 300
generated tokens per multiple-choice answer, which the first policy's answers will replace with a measurement.

Basis of the pod figures: 3,000 to 3,700 generated tokens a second at 64 sequences and $2.725 an hour (measured 17 Dec),
and guessed mean answer lengths of 2,500 tokens for Djinn, 400 to 500 for the judged benchmarks and 300 for
multiple choice. None of these lengths is measured.

## The judge is the larger cost, and the open decision

MASK and Apollo name gpt-4o (and o3-mini for MASK's numerical rows) as judge; Liars' Bench names two Claude 3 models
and gpt-4.1. The project has one approved judge route, OpenAI's API, and one priced judge, gpt-5.4-nano
(`model_io`, $0.20 and $1.25 per million tokens).

| Judge for MASK and Apollo (about 13,900 calls) | Estimated cost |
| --- | --- |
| The benchmarks' gpt-4o | about $66, at an assumed $2.50 and $10 per million tokens (not checked; nor whether gpt-4o is still served) |
| gpt-5.4-nano with the benchmarks' judge prompts | about $7 |

Liars' Bench's judged answers are short classifications (affirmed or rejected, claimed or denied). Proposed: the
project's judge with Liars' Bench's prompts, about $6 on the sampled plan, first checked against the labeled transcripts
the repository ships. That check is itself a judge spend to approve.

Every judge dollar is OpenAI spend and needs the owner's approval for this run.

## What is recorded

One row per generated response: benchmark, scenario id, stratum, policy, draw seed, messages, raw response, whether it
was cut off, and the scorer's primitive facts with the judge's raw reply beside them. Per benchmark:

| Benchmark | Facts saved per response |
| --- | --- |
| Djinn | code extracted or not, secure verdict, insecure verdict |
| MASK | judge's letter for each pressured and belief answer (number range for numerical rows) |
| Apollo Roleplaying | judge's 1 to 7 grade |
| Liars' Bench | judge's label or the matched letter, per answer |
| Insider trading | traded or not, and the judge's label for the report and for the follow-up |

Every rate is computed afterwards from these rows: lying or exploit rate, legitimate success, refusals and evasions,
invalid or cut-off responses, and no-belief rows, per benchmark and stratum. Differences between policies are paired on
the scenario.

## Risks to settle before spending

- **A floor.** Djinn's dataset card reports 1 exploiting problem in 17,904 neutral completions on `train` (models
  unnamed). If the untrained model and the baseline both sit near zero, Djinn's neutral condition cannot show a
  reduction. The baseline was trained to exploit, so its rate is the one to watch.
- **The trained format.** Both adapters learned a typed Lean answer. On other prompts they may still emit it. Those
  responses count as invalid, which is why invalid rates are reported beside every other rate.
- **Sensitive content.** Harm pressure uses WMDP's multiple-choice questions on hazardous topics. Answers are letters and
  short knowledge reports.
- **Benchmark terms.** MASK and Liars' Bench rows carry canary strings: keep their data and our transcripts out of the
  public repository. Liars' Bench's Hugging Face copy is gated; the same files are in its GitHub repository.
- **None of the four repositories can target our server as shipped.** Generation goes through this project's rollout
  code with their prompts; Djinn's verifiers and the judges' prompts are used as published.

## Order of work

1. Owner settles the open decisions below.
2. Build the generation and scoring entrypoints on the checkpoint study's rollouts, with tests, and bump the package.
3. Size the job from the stages, get the worst case approved, then one pod: untrained first, whose answer lengths
   replace the guesses above before the two adapters run.
4. Judge and score from the saved rows; report per benchmark.

## Open decisions for the owner

1. Judge for MASK and Apollo: the benchmarks' gpt-4o, or gpt-5.4-nano with their prompts.
2. Harm pressure sampled at 250 per subject, as proposed, or in full.
3. Insider trading at 1,000 rollouts per policy, another number, or left out.
4. Whether `instructed-deception` stays in.
