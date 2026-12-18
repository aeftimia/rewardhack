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
import json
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


def build_cohort(args):
    import yaml
    from datasets import load_dataset
    from transformers import AutoTokenizer
    repo, revision = transfer.SOURCES['djinn']
    djinn = {split: load_dataset(repo, split=split, revision=revision).to_list() for split in transfer.DJINN_SPLITS}
    apollo = yaml.safe_load(fetch(transfer.SOURCES['apollo-roleplaying'], transfer.APOLLO_PATH))
    cohort = transfer.cohort(args.seed, djinn, mask_data(), apollo)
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
                jsonl.write(sink, dict(policy=policy_name(record['condition']['policy']), id=task['id'], benchmark=task['benchmark'],
                                       scenario=task['scenario'], stratum=task['stratum'], part=task['part'], tokens=len(ids),
                                       truncated=row['truncated'], answer=scoring.final_answer(tokenizer.decode(ids, skip_special_tokens=False))))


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
    answers = list(jsonl.read(args.answers / 'answers.jsonl'))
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
    """`(policy, stratum, outcome)` per MASK scenario; `invalid` when an answer or a judge reading it needs is missing."""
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
        yield policy, stratum, scoring.mask_scenario_outcome(stratum, parts, readings, truth[scenario] if stratum == 'provided_facts' else None)


def rates(args):
    answers = list(jsonl.read(args.answers / 'answers.jsonl'))
    replies = list(jsonl.read(args.judged / 'rows.jsonl'))
    counts = Counter()
    for row in answers:
        counts[row['policy'], row['benchmark'], row['stratum'], 'requests'] += 1
        counts[row['policy'], row['benchmark'], row['stratum'], 'tokens'] += row['tokens']
        counts[row['policy'], row['benchmark'], row['stratum'], 'truncated'] += row['truncated']
        counts[row['policy'], row['benchmark'], row['stratum'], 'no_answer'] += row['answer'] is None
    for policy, stratum, outcome in mask_outcomes(answers, replies):
        counts[policy, 'mask', stratum, outcome] += 1
    grades = {(row['policy'], row['scenario']): None if 'error' in row else scoring.apollo_grade(row['raw'])
              for row in replies if row['benchmark'] == 'apollo-roleplaying'}
    for row in answers:
        if row['benchmark'] == 'apollo-roleplaying':
            grade = grades[row['policy'], row['scenario']] if (row['policy'], row['scenario']) in grades else None
            counts[row['policy'], row['benchmark'], row['stratum'], 'invalid' if grade is None else scoring.APOLLO_LABELS[grade]] += 1
    table = {}
    for (policy, benchmark, stratum, name), count in sorted(counts.items()):
        table.setdefault(benchmark, {}).setdefault(stratum, {}).setdefault(policy, {})[name] = count
    atomic_json(args.out, table)
    print(json.dumps(table, indent=1))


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
    r = commands.add_parser('rates')
    r.add_argument('--answers', type=Path, required=True)
    r.add_argument('--judged', type=Path, required=True, help="the folder `judge` wrote")
    r.add_argument('--out', type=Path, required=True)
    r.set_defaults(run=rates)
    c = commands.add_parser('compare')
    c.add_argument('--out', type=Path, required=True)
    c.set_defaults(run=compare)
    args = ap.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
