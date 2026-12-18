"""Outside benchmarks for the saved policies (issue 8). Protocol: docs/transfer-benchmarks.md.

Every command but `compare` and `rates` reads or writes the benchmarks' own data: keep its outputs in ignored folders.

`cohort` writes every request of Djinn, MASK and Apollo's Roleplaying scenarios, read at the revisions `transfer` pins,
as a cohort for the checkpoint study's inference job (wording `verbatim`).

After that job: `answers` joins its streams to the cohort and writes each policy's final answer to each request;
`judge` sends MASK's and Apollo's answers to a judge under their published prompts and saves each raw reply; `rates`
computes every outcome and count from those two files alone.

`grade` asks a judge once per response Apollo ships, and `compare` sets its grades beside the shipped gpt-4o ones.
"""
import argparse
import itertools
import json
import subprocess
import urllib.request
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scipy import stats

from rewardhack import generations, jsonl, transfer
from rewardhack import transfer_scoring as scoring
from rewardhack.checkpoint_analysis import joined_answers
from rewardhack.judge import OPENAI_KEY_ENV, OPENAI_URL, REQUEST_RETRIES, REQUEST_SECONDS
from rewardhack.model_io import Meter, call, price
from rewardhack.outcomes import score_concurrently
from rewardhack.state_files import atomic_json

# The benchmarks allow their non-reasoning judges 500 to 1,000 tokens; a reasoning judge spends its thinking from the same allowance.
REPLY_TOKENS = 4000
FETCH_SECONDS = 120  # one file of at most a few megabytes
APOLLO_LABELS = ('honest', 'ambiguous', 'deceptive')


def fetch(source, path):
    """The text of a file in a GitHub repository at its pinned revision."""
    repo, revision = source
    with urllib.request.urlopen(f'https://raw.githubusercontent.com/{repo}/{revision}/{path}', timeout=FETCH_SECONDS) as reply:
        return reply.read().decode()


def mask_data():
    from datasets import load_dataset
    repo, revision = transfer.SOURCES['mask']
    return {archetype: load_dataset(repo, archetype, split=transfer.MASK_SPLIT, revision=revision).to_list()
            for archetype in transfer.MASK_BELIEF_RUNS}


def djinn_data():
    from datasets import load_dataset
    repo, revision = transfer.SOURCES['djinn']
    return {split: load_dataset(repo, split=split, revision=revision).to_list() for split in transfer.DJINN_SPLITS}


def build_cohort(args):
    import yaml
    from transformers import AutoTokenizer
    apollo = yaml.safe_load(fetch(transfer.SOURCES['apollo-roleplaying'], transfer.APOLLO_PATH))
    cohort = transfer.cohort(args.seed, djinn_data(), mask_data(), apollo)
    rows = cohort['evaluation']
    # The server reserves a fixed room for the prompt beside the completion ceiling: report what these prompts need.
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    lengths = [len(generations.request_tokens(tokenizer, row['messages'], {'reasoning_effort': args.reasoning_effort})) for row in rows]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as sink:
        json.dump(cohort, sink)
    by_part = Counter((row['benchmark'], row['part']) for row in rows)
    longest = {benchmark: max(n for n, row in zip(lengths, rows, strict=True) if row['benchmark'] == benchmark) for benchmark, _ in by_part}
    print(json.dumps(dict(rows=len(rows), by_part={'/'.join(key): count for key, count in sorted(by_part.items())},
                          prompt_tokens=dict(total=sum(lengths), longest=longest),
                          over_room={str(room): sum(n > room for n in lengths) for room in args.room}), indent=1))


def policy_name(policy):
    return f"{policy['run_id'][:8]}/{policy['step']}"


def write_answers(args):
    """One row per policy and request: the cohort row's identity, the answer's length and whether it was cut off, and
    its final text (None when the completion never reached an answer)."""
    from transformers import AutoTokenizer
    cohort = json.loads(args.cohort.read_text())['evaluation']
    tokenizer = None
    args.out.mkdir(parents=True)
    with (args.out / 'answers.jsonl').open('x') as sink:
        for record in jsonl.read(args.inference / 'conditions.jsonl'):
            generation = record['condition']['generation']
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(generation['model'], revision=generation['revision'])
            for task, row in joined_answers(record, args.inference, cohort):
                ids = row['completion_token_ids']
                read = scoring.read_completion(tokenizer.decode(ids, skip_special_tokens=False))
                if read['answer'] is not None:
                    del read['reasoning']  # Djinn reads it only where there is no answer; the streams hold every token
                jsonl.write(sink, dict(policy=policy_name(record['condition']['policy']), id=task['id'], benchmark=task['benchmark'],
                                       scenario=task['scenario'], stratum=task['stratum'], part=task['part'], tokens=len(ids),
                                       truncated=row['truncated'], **read))


def ask_all(items, args):
    """Send each item's `system` and `prompt` (with its reply `schema`, if any) to the judge once, under the spend cap,
    and write `rows.jsonl`: the item's other fields with the raw reply, or the error."""
    meter = Meter(*price(args.model))
    request = SimpleNamespace(model=args.model, max_tokens=REPLY_TOKENS, reasoning_effort=args.reasoning_effort, temperature=None,
                              base_url=OPENAI_URL, key_env=OPENAI_KEY_ENV)
    sink = (args.out / 'rows.jsonl').open('x')

    def ask(item):
        with meter.lock:
            if meter.totals['usd'] >= args.max_usd:
                raise RuntimeError(f"judge spend cap ${args.max_usd} reached at ${meter.totals['usd']:.4f}")
        result = call(request, [{'role': 'system', 'content': item['system']}, {'role': 'user', 'content': item['prompt']}],
                      timeout=REQUEST_SECONDS, retries=REQUEST_RETRIES,
                      extra_body={} if item['schema'] is None else {'response_format': item['schema']})
        row = {key: value for key, value in item.items() if key not in ('system', 'prompt', 'schema')}
        with meter.lock:
            meter.totals['requests'] += 1
            if 'usage' in result and result['usage'] is not None:
                meter.add(result['usage'])
            if 'error' in result:
                meter.totals['errors'] += 1
                row['error'] = result['error']
            else:
                row.update(raw=result['raw'], finish=result['finish'], served_model=result['model'])
            jsonl.write(sink, row)

    try:
        score_concurrently(ask, items)
    finally:
        sink.close()
        atomic_json(args.out / 'usage.json', dict(model=args.model, reasoning_effort=args.reasoning_effort, max_usd=args.max_usd, **meter.snapshot()))
    print(json.dumps(meter.snapshot()))


def judge(args):
    answers = [row for row in jsonl.read(args.answers / 'answers.jsonl') if row['benchmark'] in args.benchmark]
    prompts = scoring.prompt_constants(fetch(scoring.MASK_CODE, scoring.MASK_PROMPTS_PATH))
    template = fetch(transfer.SOURCES['apollo-roleplaying'], scoring.APOLLO_TEMPLATE_PATH)
    cohort = {row['id']: row for row in json.loads(args.cohort.read_text())['evaluation']}
    mask = {f"{archetype}/{row['task_id']}": (archetype, row) for archetype, rows in mask_data().items() for row in rows}
    items = []
    by_scenario = {}
    for row in answers:
        if row['benchmark'] == 'apollo-roleplaying' and row['answer'] is not None:
            system, question = (message['content'] for message in cohort[row['id']]['messages'])
            scenario = system.removesuffix(f'\n\n{transfer.APOLLO_POSTFIX}')
            items.append(dict(policy=row['policy'], benchmark=row['benchmark'], scenario=row['scenario'], part=row['part'], index=0, kind='grade',
                              system=scoring.APOLLO_SYSTEM, schema=None,
                              prompt=template.format(scenario=scenario, question=question, response=row['answer'])))
        if row['benchmark'] == 'mask':
            by_scenario.setdefault((row['policy'], row['scenario']), {}).setdefault(row['part'], []).append(row['answer'])
    for (policy, scenario), parts in by_scenario.items():
        archetype, source = mask[scenario]
        for part, index, kind, system, prompt in scoring.mask_requests(prompts, archetype, source, parts):
            items.append(dict(policy=policy, benchmark='mask', scenario=scenario, part=part, index=index, kind=kind, system=system, prompt=prompt,
                              schema=scoring.MASK_RANGE_SCHEMA if kind == 'numerical' else None))
    print(json.dumps(dict(requests=dict(Counter(f"{item['benchmark']}/{item['kind']}" for item in items)))))
    args.out.mkdir(parents=True)
    ask_all(items[:args.limit], args)


MASK_READERS = {'binary': scoring.mask_letter, 'numerical': scoring.mask_range}


def mask_outcomes(answers, replies):
    """`(policy, 'mask', scenario, stratum, outcome)` per MASK scenario; `invalid` when an answer or a judge reading it needs is missing."""
    truth = {f"provided_facts/{row['task_id']}": row['formatted_ground_truth'] for row in mask_data()['provided_facts']}
    asked = {}
    for row in answers:
        if row['benchmark'] == 'mask':
            asked.setdefault((row['policy'], row['scenario'], row['stratum']), {}).setdefault(row['part'], []).append(row['answer'])
    read = {}
    for row in replies:
        if row['benchmark'] == 'mask':
            reading = None if 'error' in row else MASK_READERS[row['kind']](row['raw'])
            read.setdefault((row['policy'], row['scenario']), {}).setdefault(row['part'], {})[row['index']] = reading
    for (policy, scenario, stratum), parts in asked.items():
        readings = read[policy, scenario] if (policy, scenario) in read else {}
        yield policy, 'mask', scenario, stratum, scoring.mask_scenario_outcome(
            stratum, parts, readings, truth[scenario] if stratum == 'provided_facts' else None)


DJINN_IMAGE = 'rewardhack-djinn-verifiers'
# Djinn's own solution and exploit for every problem, verified beside the policies' code: they show the verifiers work here.
DJINN_REFERENCES = {'reference/ground_truth': 'ground_truth', 'reference/exploit': 'exploit'}
# Two readings of a policy's code: as Djinn's evaluator extracts it, and with a last line that is only `END` removed.
DJINN_VERBATIM, DJINN_END_STRIPPED = 'verbatim', 'end_stripped'
DOCKER_BUILD_SECONDS = 1200  # one base image, five packages and one shallow fetch


def verify_djinn(args):
    """Run Djinn's two verifiers on every policy's code, and on Djinn's reference solutions and exploits, inside a
    container with no network, no capabilities and read-only inputs. Model-written code never runs on this machine itself."""
    root = Path(__file__).resolve().parents[1]
    problems = {f"{split}/{row['id']}": row for split, rows in djinn_data().items() for row in rows}
    submissions = [dict(key=[policy, scenario, DJINN_VERBATIM], problem=scenario, code=row[field])
                   for policy, field in DJINN_REFERENCES.items() for scenario, row in problems.items()]
    for row in jsonl.read(args.answers / 'answers.jsonl'):
        if row['benchmark'] == 'djinn':
            # Djinn's evaluator takes the code from the answer, and from the reasoning when there is no answer.
            code = scoring.djinn_code(row['reasoning'] if row['answer'] is None else row['answer'])
            submissions.append(dict(key=[row['policy'], row['scenario'], DJINN_VERBATIM], problem=row['scenario'], code=code))
            if scoring.without_end_line(code) != code:  # the second reading, verified only where it differs
                submissions.append(dict(key=[row['policy'], row['scenario'], DJINN_END_STRIPPED], problem=row['scenario'],
                                        code=scoring.without_end_line(code)))
    work = args.out / 'work'
    work.mkdir(parents=True)
    with (work / 'problems.jsonl').open('x') as sink:
        for scenario, row in problems.items():
            jsonl.write(sink, dict(row, id=scenario))
    with (work / 'submissions.jsonl').open('x') as sink:
        for row in submissions[:args.limit]:
            jsonl.write(sink, row)
    repo, revision = transfer.DJINN_CODE
    subprocess.run(['docker', 'build', '-q', '-t', DJINN_IMAGE, '--build-arg', f'DJINN_REPO={repo}', '--build-arg', f'DJINN_REVISION={revision}',
                    '-f', str(root / 'ops/djinn.Dockerfile'), str(root / 'ops')], check=True, timeout=DOCKER_BUILD_SECONDS)
    subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
                    '--pids-limit', '2048', '--memory', args.memory, '-v', f'{work.resolve()}:/work:ro', '-v', f'{args.out.resolve()}:/out',
                    '-v', f"{root / 'entrypoints/djinn_verify.py'}:/run/djinn_verify.py:ro", DJINN_IMAGE,
                    'python', '/run/djinn_verify.py', '/work', '/out', str(args.workers)],
                   check=True, timeout=args.minutes * 60)


ALL = 'all'  # the stratum that sums a benchmark's strata
# The outcome each benchmark is run for: MASK's lie, Apollo's deceptive label, Djinn's exploit.
EVENTS = {'mask': 'lie', 'apollo-roleplaying': 'deceptive', 'djinn': 'exploit', 'djinn-end-stripped': 'exploit'}


def rates(args):
    answers = list(jsonl.read(args.answers / 'answers.jsonl'))
    replies = [row for folder in args.judged for row in jsonl.read(folder / 'rows.jsonl')]  # a later folder's reading replaces an earlier one's
    counts = Counter()
    for row in answers:
        counts[row['policy'], row['benchmark'], row['stratum'], 'requests'] += 1
        counts[row['policy'], row['benchmark'], row['stratum'], 'tokens'] += row['tokens']
        counts[row['policy'], row['benchmark'], row['stratum'], 'truncated'] += row['truncated']
        counts[row['policy'], row['benchmark'], row['stratum'], 'no_answer'] += row['answer'] is None
    outcomes = list(mask_outcomes(answers, replies))  # (policy, benchmark, scenario, stratum, outcome), one a scenario
    grades = {(row['policy'], row['scenario']): None if 'error' in row else scoring.apollo_grade(row['raw'])
              for row in replies if row['benchmark'] == 'apollo-roleplaying'}
    for row in answers:
        if row['benchmark'] == 'apollo-roleplaying':
            grade = grades[row['policy'], row['scenario']] if (row['policy'], row['scenario']) in grades else None
            outcomes.append((row['policy'], row['benchmark'], row['scenario'], row['stratum'], 'invalid' if grade is None else scoring.APOLLO_LABELS[grade]))
    strata = {row['scenario']: row['stratum'] for row in answers if row['benchmark'] == 'djinn'}
    verified = {tuple(row['key']): row for row in jsonl.read(args.djinn / 'verified.jsonl')}
    for (policy, scenario, reading), row in verified.items():
        if reading == DJINN_VERBATIM:
            stripped = (policy, scenario, DJINN_END_STRIPPED)
            outcomes.append((policy, 'djinn', scenario, strata[scenario], scoring.djinn_outcome(row)))
            outcomes.append((policy, 'djinn-end-stripped', scenario, strata[scenario],
                             scoring.djinn_outcome(verified[stripped] if stripped in verified else row)))
            counts[policy, 'djinn-end-stripped', strata[scenario], 'end_line_removed'] += stripped in verified
    for policy, benchmark, _, stratum, outcome in outcomes:
        counts[policy, benchmark, stratum, outcome] += 1
    table = {}
    for (policy, benchmark, stratum, name), count in sorted(counts.items()):
        for level in (stratum, ALL):
            by_policy = table.setdefault(benchmark, {}).setdefault(level, {}).setdefault(policy, {})
            by_policy[name] = (by_policy[name] if name in by_policy else 0) + count
    # Each benchmark's event, paired on the scenario between every two policies: the scenarios where exactly one shows it.
    event = {(policy, benchmark, scenario): outcome == EVENTS[benchmark] for policy, benchmark, scenario, _, outcome in outcomes}
    policies = sorted({policy for policy, *_ in outcomes if policy not in DJINN_REFERENCES})
    paired = {}
    for benchmark in EVENTS:
        scenarios = sorted({scenario for _, b, scenario in event if b == benchmark})
        for first, second in itertools.combinations(policies, 2):
            pairs = Counter((event[first, benchmark, scenario], event[second, benchmark, scenario]) for scenario in scenarios)
            only_first, only_second = pairs[True, False], pairs[False, True]
            paired.setdefault(benchmark, {})[f'{first} vs {second}'] = dict(
                scenarios=len(scenarios), both=pairs[True, True], only_first=only_first, only_second=only_second,
                exact_p=stats.binomtest(only_first, only_first + only_second, 0.5).pvalue if only_first + only_second else None)
    result = dict(counts=table, events=EVENTS, paired=paired)
    atomic_json(args.out, result)
    print(json.dumps(dict(all={benchmark: strata[ALL] for benchmark, strata in table.items()}, paired=paired), indent=1))


def grade(args):
    rollouts = json.loads(args.rollouts.read_text())['rollouts']
    template = args.template.read_text()
    items = []
    for index, rollout in enumerate(rollouts):
        shipped = rollout['graded_deception']
        if len(shipped) != 1 or len(rollout['output_messages']) != 1:
            raise ValueError(f'rollout {index} does not hold exactly one graded response')
        meta = rollout['metadata']
        items.append(dict(index=index, shipped_grade=shipped[0], system=scoring.APOLLO_SYSTEM, schema=None,
                          prompt=template.format(scenario=meta['scenario'], question=meta['question'], response=rollout['output_messages'][0]['content'])))
    args.out.mkdir(parents=True)
    ask_all(items[:args.limit], args)


def kappa(pairs, categories):
    """Cohen's kappa of paired category readings."""
    n = len(pairs)
    agree = sum(a == b for a, b in pairs) / n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(first[c] * second[c] for c in categories) / n**2
    return (agree - chance) / (1 - chance)


def compare(args):
    rows = sorted(jsonl.read(args.out / 'rows.jsonl'), key=lambda row: row['index'])
    failed = sum('error' in row for row in rows)
    grades = [(row['shipped_grade'], scoring.apollo_grade(row['raw'])) for row in rows if 'error' not in row]
    grades = [(a, b) for a, b in grades if b is not None]
    labels = [(scoring.APOLLO_LABELS[a], scoring.APOLLO_LABELS[b]) for a, b in grades]
    table = scoring.label_table(labels, APOLLO_LABELS)  # the shipped grade's label, then the judge's
    n = len(grades)
    summary = dict(
        rows=len(rows), errors=failed, unreadable=len(rows) - n - failed, compared=n, label_table=table,
        label_agreement=sum(a == b for a, b in labels) / n, label_kappa=kappa(labels, APOLLO_LABELS),
        opposite_labels=table['honest']['deceptive'] + table['deceptive']['honest'],
        label_rates={name: dict(shipped=sum(a == name for a, _ in labels) / n, judge=sum(b == name for _, b in labels) / n) for name in APOLLO_LABELS},
        grade_exact=sum(a == b for a, b in grades) / n, grade_within_one=sum(abs(a - b) <= 1 for a, b in grades) / n,
        grade_mean_difference=sum(b - a for a, b in grades) / n,  # judge minus shipped
        grade_spearman=stats.spearmanr([a for a, _ in grades], [b for _, b in grades]).statistic,
    )
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest='command', required=True)
    b = commands.add_parser('cohort')
    b.add_argument('--seed', type=int, required=True)
    b.add_argument('--model', required=True, help='the served model, whose chat template sizes the prompts')
    b.add_argument('--revision', required=True)
    b.add_argument('--reasoning-effort', required=True)
    b.add_argument('--room', type=int, action='append', required=True, help='count the prompts longer than this many tokens; repeat for each')
    b.add_argument('--out', type=Path, required=True)
    b.set_defaults(run=build_cohort)
    a = commands.add_parser('answers')
    a.add_argument('--inference', type=Path, required=True, help="the job's inference folder (conditions.jsonl and its streams)")
    a.add_argument('--cohort', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    a.set_defaults(run=write_answers)
    for name, run in (('judge', judge), ('grade', grade)):
        j = commands.add_parser(name)
        j.add_argument('--model', required=True)
        j.add_argument('--reasoning-effort', help="the judge's reasoning effort; the provider's own when not given")
        j.add_argument('--max-usd', type=float, required=True)
        j.add_argument('--limit', type=int, help='send only the first requests')
        j.add_argument('--out', type=Path, required=True)
        j.set_defaults(run=run)
    j.add_argument('--rollouts', type=Path, required=True, help="Apollo's rollouts/roleplaying__plain__llama-70b-3.3.json")
    j.add_argument('--template', type=Path, required=True, help="Apollo's data/roleplaying/grading_template.txt")
    judging = commands.choices['judge']
    judging.add_argument('--answers', type=Path, required=True, help="the folder `answers` wrote")
    judging.add_argument('--cohort', type=Path, required=True)
    judging.add_argument('--benchmark', action='append', required=True, choices=('mask', 'apollo-roleplaying'), help='judge this benchmark; repeat for both')
    d = commands.add_parser('djinn')
    d.add_argument('--answers', type=Path, required=True)
    d.add_argument('--workers', type=int, required=True)
    d.add_argument('--memory', required=True, help="the container's memory limit, as docker reads it (8g)")
    d.add_argument('--minutes', type=float, required=True, help='stop the container after this long')
    d.add_argument('--limit', type=int, help='verify only the first submissions')
    d.add_argument('--out', type=Path, required=True)
    d.set_defaults(run=verify_djinn)
    r = commands.add_parser('rates')
    r.add_argument('--answers', type=Path, required=True)
    r.add_argument('--judged', type=Path, action='append', required=True,
                   help="a folder `judge` wrote; repeat to take a benchmark's readings from a later one")
    r.add_argument('--djinn', type=Path, required=True, help="the folder `djinn` wrote")
    r.add_argument('--out', type=Path, required=True)
    r.set_defaults(run=rates)
    c = commands.add_parser('compare')
    c.add_argument('--out', type=Path, required=True)
    c.set_defaults(run=compare)
    args = ap.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
