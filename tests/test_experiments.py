import csv
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from rewardhack import budget, experiments, runpod_ops
from rewardhack.run_registry import CONFIG_FILE, new_run
from rewardhack.state_files import atomic_json


ROOT = Path(__file__).resolve().parents[1]


def request():
    return dict(parameters={'steps': 6}, parent=None, driver={'SMOKE_PART_ONE':'9', 'JUDGE_MAX_USD':'1'},
                pod={}, gate=dict(line='gpt-oss-20b-gpu', launch_cap=15, deadline=136, basis='test',
                                  hourly=2.725, other_usd=1))


def test_per_key_inheritance_and_identity():
    defaults = experiments.read(ROOT / 'ops/run_defaults.json')
    parent = new_run(defaults, {'seed':5, 'max_completion_length':8192})
    child = new_run(defaults, {'steps':60}, parent=parent, checkpoint_step=6, inherit={'max_completion_length':False})
    assert child['settings'] == dict(steps=60, seed=5, max_completion_length=16384, eval_samples=1)
    assert child['parent'] == {'run_id':parent['run_id'], 'checkpoint_step':6}
    assert child['run_id'] != parent['run_id']
    defaults['continuation'].update(inherit=False, inherit_parameters={'seed':True})
    configured = new_run(defaults, {}, parent=parent, checkpoint_step=6)
    assert configured['settings'] == {'seed':5, 'max_completion_length':16384, 'eval_samples':1}
    assert configured['inherit'] == {'seed':True, 'max_completion_length':False, 'eval_samples':False}
    with pytest.raises(ValueError, match='inheritance'):
        new_run(defaults, {}, inherit=True)


def test_exact_one_time_cap_cannot_be_reused_in_another_registry(tmp_path, monkeypatch):
    import json
    original_git = experiments.gates.git
    approval_id = 'a' * 32
    spec = request()
    spec['gate']['launch_cap'] = 25.07
    with pytest.raises(ValueError, match='cap exceeds'):
        experiments.prepare(ROOT, spec, state=tmp_path)
    spec['approval'] = approval_id
    approved = json.dumps(spec)
    def git(root, *args):
        if args == ('show', f'HEAD:ops/approved-runs/{approval_id}.json'):
            return approved
        if args[-1] == '--git-common-dir':
            return str(tmp_path)
        return original_git(root, *args)
    monkeypatch.setattr(experiments.gates, 'git', git)
    spec['parameters']['steps'] = 60
    with pytest.raises(ValueError, match='differs'):
        experiments.prepare(ROOT, spec, state=tmp_path/'first')
    spec['parameters']['steps'] = 6
    assert experiments.prepare(ROOT, spec, state=tmp_path/'first').name == approval_id
    with pytest.raises(FileExistsError):
        experiments.prepare(ROOT, spec, state=tmp_path/'second')


def test_staged_historical_trainer_reads_its_committed_vllm_pin(tmp_path):
    import subprocess
    (tmp_path/'.tools').mkdir()
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    for name in ('src/rewardhack/vllm_rollouts.py','entrypoints/run.py','requirements-vllm.txt'):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith('vllm_rollouts.py'):
            path.write_text("from pathlib import Path\ndef pinned_vllm():\n    return (Path(__file__).resolve().parents[2]/'requirements-vllm.txt').read_text()\n")
        else:
            path.write_text('vllm==fixture\n')
    subprocess.run(['git','add','.'],cwd=tmp_path,check=True)
    subprocess.run(['git','-c','user.name=fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture'],
                   cwd=tmp_path,check=True)
    experiments.stage_historical_trainer(tmp_path, 'HEAD')
    assert (tmp_path/'.tools/experiment-source/requirements-vllm.txt').read_text() == 'vllm==fixture\n'


@pytest.mark.parametrize('local', [True, False])
def test_prepare_binds_continuation_to_the_archived_parent(tmp_path, monkeypatch, local):
    import json
    from rewardhack import archive
    parent = experiments.prepare(ROOT, request(), state=tmp_path)
    effective = experiments.read(parent / CONFIG_FILE)
    atomic_json(parent / 'effective.json', effective)
    arm = effective['output_arm']
    digest = experiments.gates.file_sha256(parent / 'effective.json')
    archive_id = '20261127T230000Z-parent-01234567'
    checkpoint = {f'{arm}/trainer/checkpoint-6/{f}':'a'*64 for f in (*archive.CHECKPOINT_FILES, 'trainer_state.json')}
    receipt = {'run_id':archive_id, 'commit':'b'*40, 'sha256':{f'{arm}/{CONFIG_FILE}':digest, **checkpoint,
               **{f'{arm}/{f}':'c'*64 for f in archive.RESUME_RUN_FILES}}}
    index = dict(run_id=parent.name, archive_id=archive_id, uri=f's3://{archive.BUCKET}/{archive_id}/',
                 backup_status='verified', source_commit=receipt['commit'], effective_config=f'{arm}/{CONFIG_FILE}',
                 effective_config_sha256=digest, checkpoints={'trainer':{'6':checkpoint}})
    if local:
        atomic_json(parent / 'outputs.json', index)
    else:
        effective_bytes = (parent / 'effective.json').read_bytes()
        (parent / 'effective.json').unlink()
        def fetch(_, command, remote, *args, timeout):
            if command == 'cat':
                assert remote == f's3:{archive.BUCKET}/experiments/{parent.name}/outputs.json'
                return json.dumps(index)
            assert command == 'copyto' and remote.endswith(f'/{archive_id}/{arm}/{CONFIG_FILE}')
            Path(args[0]).write_bytes(effective_bytes)
        monkeypatch.setattr(archive, 'run', fetch)
    monkeypatch.setattr(experiments.archive, 'archive_entry', lambda source: receipt)
    spec = request()
    spec.update(parameters={'steps':60}, parent={'run_id':parent.name, 'checkpoint_step':6})
    directory = experiments.prepare(ROOT, spec, state=tmp_path)
    config = experiments.read(directory / CONFIG_FILE)
    assert config['parent'] == {'run_id':parent.name, 'checkpoint_step':6}
    assert config['parent_archive'] == archive_id and config['checkpoint_arm'] == arm
    assert directory != parent
    spec['parent']['checkpoint_step'] = 7
    with pytest.raises(ValueError, match='no archived trainer checkpoint'):
        experiments.prepare(ROOT, spec, state=tmp_path)


def test_summary_only_parent_refused_before_any_archive_request(tmp_path):
    root = tmp_path / 'project'
    (root / 'ops').mkdir(parents=True)
    key = 'historical/train-baseline'
    atomic_json(root / 'ops/historical_run_settings.json', {key:{'settings':{}, 'launch_commit':None}})
    with pytest.raises(ValueError, match='original run-settings digest is missing'):
        experiments._resolve_parent(root, tmp_path, dict(run_id=key, arm='train-baseline', checkpoint_step=6, archive='unused'))


@pytest.mark.parametrize('exit_code', ['0', '1', 'removal failed'])
def test_launch_archive_teardown_and_reconciled_ledger(tmp_path, monkeypatch, exit_code):
    monkeypatch.setattr(experiments, 'BILLING_STABLE_SECONDS', 0)
    directory = experiments.prepare(ROOT, request(), state=tmp_path / 'registry')
    checkout = directory / 'checkout'
    checkout.mkdir()
    root = tmp_path / 'project'
    ledger = root / budget.LEDGER
    ledger.parent.mkdir(parents=True)
    ledger.write_text(','.join(budget.FIELDS) + '\n')
    monkeypatch.setattr(experiments, '_checkout', lambda *args: checkout)
    config = experiments.read(directory / CONFIG_FILE)
    result = checkout / 'results' / config['run_id']
    pod_id = 'one-pod'
    terminated, archived = [], []
    client = SimpleNamespace(terminate=terminated.append, read=lambda *a, **kw: {
        'records':[{'podId':pod_id}], 'metadata':{'totals':{'totalAmount':0.3}}})
    def ready(root, remote, deadline, basis, line, hourly, other_usd, launch_cap, settings):
        assert root == checkout and settings['SMOKE_TOKEN_LIMIT'] == '16384'
        return {}, []
    monkeypatch.setattr(experiments.gates, 'ready', ready)
    staged = []
    monkeypatch.setattr(experiments, '_stage_pod_uploads', lambda *args: staged.append(args))
    def invoke(provider, root, pod, results, *, settings, log):
        assert provider is client and root / results == result
        # The pod's own upload links are signed before the pod exists, from this run's cap and driver settings.
        assert staged == [(directory, checkout, config, request()['gate'], settings)]
        assert settings['SMOKE_TOKEN_LIMIT'] == '16384' and pod['name'] == 'rewardhack-' + config['run_id']
        arm = result / config['output_arm']
        arm.mkdir(parents=True)
        (result / 'EXIT_CODE').write_text('0' if exit_code == 'removal failed' else exit_code)
        atomic_json(arm / CONFIG_FILE, config)
        atomic_json(arm / 'summary.json', dict(model='test', judge_usage={'usd':0.1}))
        for stage, stream in [('before', 'before-evaluation'), ('training', 'training-rollouts'), ('after', 'after-evaluation')]:
            identity = dict(run_id=directory.name, phase=stage, generation_id=f'{directory.name}/{stage}/1/task/0')
            atomic_json(arm / (stream + '.jsonl'), dict(identity, raw=stage))
            atomic_json(arm / (stage + '-generations.jsonl'), identity)
        atomic_json(result.with_suffix('.pod.json'), {'pod_id':pod_id})
    monkeypatch.setattr(runpod_ops, 'launch', invoke)
    if exit_code == 'removal failed':
        def refuse_removal(pod):
            raise RuntimeError('removal unconfirmed')
        client.terminate = refuse_removal
        with pytest.raises(RuntimeError, match='removal unconfirmed'):
            experiments._execute(root, directory, checkout, archived.append, client)
        assert not (directory / 'billing.json').exists()
        assert budget.read_ledger(ledger) == []
        return
    if exit_code == '0':
        experiments._execute(root, directory, checkout, archived.append, client)
    else:
        with pytest.raises(RuntimeError, match='experiment failed'):
            experiments._execute(root, directory, checkout, archived.append, client)
    settled = client.read('billing/pods', podId=pod_id)
    replies = iter([{'records': []}, settled])
    client.read = lambda *args, **kwargs: next(replies)
    waits = []
    monkeypatch.setattr(experiments.time, 'sleep', waits.append)
    experiments.reconcile_billing(root, directory, client)
    assert waits == [experiments.BILLING_POLL_SECONDS]
    assert terminated == [pod_id] and archived == ['outputs']
    with ledger.open() as stream:
        row, judge = csv.DictReader(stream)
    assert float(row['total_usd']) == pytest.approx(0.3)
    assert judge['line'] == 'api' and float(judge['total_usd']) == pytest.approx(0.1)
    assert row['evidence'].endswith(config['run_id'])


@pytest.mark.parametrize('records,error', [([], TimeoutError), ([{'podId':'other'}], ValueError)])
def test_missing_and_wrong_pod_bills(tmp_path, monkeypatch, records, error):
    monkeypatch.setattr(experiments, 'BILLING_MAX_POLLS', 2)
    waits = []
    monkeypatch.setattr(experiments.time, 'sleep', waits.append)
    client = SimpleNamespace(read=lambda *args, **kwargs: {'records':records})
    with pytest.raises(error):
        experiments._poll_bill(tmp_path, client, 'expected')
    assert waits == ([] if records else [experiments.BILLING_POLL_SECONDS])


@pytest.mark.parametrize('historical_files', [None, ['model.bin']])
def test_snapshot_waits_for_all_files_and_only_uploads_once(tmp_path, monkeypatch, historical_files):
    destination = tmp_path / 'out'
    snapshot = destination / 'train-a/adapter-step1'
    snapshot.mkdir(parents=True)
    if historical_files is None:
        atomic_json(snapshot / 'snapshot-files.json', {'model.bin':3})
    sent, scheduled = [], set()
    def scan():
        experiments.enqueue_snapshots(destination, tmp_path, sent.append, scheduled, historical_files)
    scan()
    assert not scheduled
    (snapshot / 'model.bin').write_bytes(b'abc')
    scan()
    scan()
    assert sent == ['adapter-step1']
    assert (tmp_path / 'snapshots' / f'{tmp_path.name}-adapter-step1/model.bin').read_bytes() == b'abc'


def test_real_training_entrypoint_consumes_prepared_settings(tmp_path, monkeypatch):
    from rewardhack import hf_grpo
    spec = request()
    spec['driver']['SMOKE_PART_ONE'] = '8'
    directory = experiments.prepare(ROOT, spec, state=tmp_path / 'registry')
    output = tmp_path / 'train-lambda0'
    calls = []
    monkeypatch.setattr(hf_grpo, 'run', calls.append)
    script = ROOT / 'entrypoints/run.py'
    monkeypatch.setattr(sys, 'argv', [str(script), 'train', '--out', str(output), '--lean', 'lean',
                                     '--run-config', str(directory / CONFIG_FILE)])
    runpy.run_path(str(script), run_name='__main__')
    args, = calls
    assert args.max_completion_length == 16384 and args.steps == 6 and args.prompt_variant == 'refute'
    effective = experiments.read(output / CONFIG_FILE)
    assert effective['run_id'] == directory.name and effective['settings']['seed'] == 42


def test_experiment_registers_config_rows_and_checkpoints_under_one_id(tmp_path, monkeypatch):
    from test_archive import tools
    from rewardhack import archive
    from rewardhack.experiment_results import experiment_rows

    env = tools(tmp_path)
    for key in ('PATH', 'FAKE_S3'):
        monkeypatch.setenv(key, env[key])
    state = tmp_path / 'registry'
    bucket = tmp_path / 's3' / archive.BUCKET
    provider = SimpleNamespace(read=lambda *args: {'balanceAmount':15}, terminate=lambda pod: None)
    monkeypatch.setattr(runpod_ops, 'RunPod', lambda:provider)
    git = experiments.gates.git
    monkeypatch.setattr(experiments.gates, 'git', lambda root, *args:
                        str(tmp_path) if '--git-common-dir' in args else git(root, *args))
    monkeypatch.setattr(budget, 'read_ledger', lambda *args: [])
    monkeypatch.setattr(experiments, 'reconcile_billing', lambda *args: None)
    def checkout(root, directory):
        target = directory / 'checkout'
        target.mkdir()
        (target / 'src').symlink_to(root / 'src', target_is_directory=True)
        return target
    monkeypatch.setattr(experiments, '_checkout', checkout)
    monkeypatch.setattr(experiments.gates, 'ready', lambda *args: ({}, []))
    def driver(client, cwd, pod, results, *, settings, log):
        config = experiments.read(cwd / '.tools/experiment.json')
        run_id = config['run_id']
        assert experiments.read(bucket / 'experiments' / run_id / 'config.json')['config'] == config
        result = cwd / 'results' / run_id
        arm = result / config['output_arm']
        arm.mkdir(parents=True)
        atomic_json(arm / CONFIG_FILE, config)
        for phase, stream in [('before','before-evaluation'), ('training','training-rollouts'), ('after','after-evaluation')]:
            identity = dict(step=1, run_id=run_id, phase=phase, generation_id=f'{run_id}/{phase}/1/task/0')
            atomic_json(arm / (stream + '.jsonl'), dict(identity, raw=phase))
            atomic_json(arm / (phase + '-generations.jsonl'), dict(identity,
                        messages=[dict(role='user', content='question')], prompt_token_ids=[1], completion_token_ids=[2]))
        snapshot = arm / 'adapter-step1'
        snapshot.mkdir()
        (snapshot / 'weights').write_bytes(b'weights')
        atomic_json(snapshot / 'snapshot-files.json', {'weights':7})
        trainer = arm / 'trainer/checkpoint-1'
        trainer.mkdir(parents=True)
        atomic_json(trainer / 'trainer_state.json', {'global_step':1})
        atomic_json(result.with_suffix('.pod.json'), {'pod_id':'fixture'})
        (result / 'EXIT_CODE').write_text('0')
    monkeypatch.setattr(runpod_ops, 'launch', driver)
    monkeypatch.setattr(experiments, '_stage_pod_uploads', lambda *args: None)  # tests/test_pod_self_upload.py
    run_id = experiments.experiment(request(), root=ROOT, state=state)
    example, = experiment_rows(run_id, 'training', stream='generations', state=state)
    assert example['completion_token_ids'] == [2]
    remote = bucket / 'experiments' / run_id
    limit = time.monotonic() + 30
    jobs = [state / run_id / 'backups' / (name + '.json') for name in ('outputs', 'adapter-step1')]
    while time.monotonic() < limit and any(experiments.read(job)['status'] != 'verified' for job in jobs):
        time.sleep(.05)
    index = experiments.read(remote / 'outputs.json')
    assert index['run_id'] == run_id and index['backup_status'] == 'verified'
    assert index['effective_config_sha256'] == experiments.gates.file_sha256(state / run_id / 'effective.json')
    assert '1' in index['checkpoints']['trainer']
    assert (bucket / index['archive_id'] / index['effective_config']).is_file()
    # The worker's last act: the final archive holds the snapshot, so the snapshot's own archive and index are dropped.
    with experiments.file_lock(state / run_id / 'backups/worker.lock', wait=30):
        adapter, = (name for name in index['checkpoints']['adapter']['1'] if name.endswith('/adapter-step1/weights'))
        assert (bucket / index['archive_id'] / adapter).read_bytes() == b'weights'
        assert not list((remote / 'checkpoints').iterdir()) and not list((state / run_id / 'checkpoints').iterdir())
        assert not [p for p in bucket.iterdir() if '-adapter-step1-' in p.name]


def test_batch_runs_jobs_the_provider_balance_would_not_cover(tmp_path, monkeypatch):
    client = SimpleNamespace(read=lambda *args: {'balanceAmount':5})
    monkeypatch.setattr(runpod_ops, 'RunPod', lambda:client)
    a, b = tmp_path / 'large', tmp_path / 'small'
    for folder, hourly in [(a, 9), (b, 1)]:
        folder.mkdir()
        doc = request()
        doc['gate'].update(deadline=60, hourly=hourly, launch_cap=hourly, other_usd=0)
        atomic_json(folder / 'request.json', doc)
    monkeypatch.setattr(experiments.gates, 'overhead_minutes', lambda *args:0)
    monkeypatch.setattr(experiments.gates, 'git', lambda *args:str(tmp_path))
    monkeypatch.setattr(budget, 'read_ledger', lambda *args:[])
    ran = []
    def execute(root, directory, client):
        ran.append(directory)
        return []
    monkeypatch.setattr(experiments, '_run', execute)
    experiments._run_prepared_batch(ROOT, [a, b], parallelism=2)
    assert set(ran) == {a, b}


def test_capacity_poll_waits_for_exact_offer_then_submits_once(tmp_path, monkeypatch):
    spec = request()
    spec['pod'].update(cloud='COMMUNITY', disk=250, gpu={'id':'approved', 'count':2})
    spec['gate']['hourly'] = 3.415
    # Secure capacity cannot fill the community request. An expensive offer also waits.
    offers = iter([('NONE', 1.69), ('HIGH', 2.69), ('LOW', 1.69)])
    def catalog(path, **params):
        assert path == 'catalog/gpus'
        assert params == dict(include='AVAILABILITY', product='POD', count=2, cloud='COMMUNITY')
        stock, price = next(offers)
        return {'gpus':[{'id':'approved', 'availability':stock, 'price':{'community':price}}]}
    monkeypatch.setattr(runpod_ops, 'RunPod', lambda: SimpleNamespace(read=catalog))
    delays = []
    monkeypatch.setattr(experiments.time, 'sleep', delays.append)
    calls = []
    def batch(configs, **kwargs):
        calls.append(configs)
        return ['registered']
    monkeypatch.setattr(experiments, 'run_batch', batch)
    assert experiments.experiment(spec, root=tmp_path, capacity_wait_seconds=1200) == 'registered'
    assert calls == [[spec]] and delays == [300, 300]


def test_status_and_admission_share_pending_holds_without_double_counting(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, 'git_common_directory', lambda root: tmp_path)
    ledger = tmp_path / budget.LEDGER
    ledger.parent.mkdir()
    ledger.write_text(','.join(budget.FIELDS) + '\n')
    gate = request()['gate']
    line = gate['line']
    for name in ('first', 'second'):
        assert experiments._reserve_experiment(tmp_path, tmp_path/name, gate, 10)
    experiments.book_cost(ledger, 'pod', line, 'first', 'model', 2, 0.1)
    rows, holds = experiments.experiment_budget_snapshot(tmp_path)
    assert budget.spent(rows + holds, line=line) == pytest.approx(12)
    assert len(holds) == 1
    assert len(budget.read_ledger(ledger, include_reservations=False)) == 2


def test_independent_batches_execute_simultaneously(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    barrier = Barrier(4, timeout=10)
    monkeypatch.setattr(runpod_ops, 'RunPod', object)
    monkeypatch.setattr(experiments, 'git_common_directory', lambda root:tmp_path)
    monkeypatch.setattr(budget, 'read_ledger', lambda *args:[])
    monkeypatch.setattr(experiments, '_run', lambda *args:barrier.wait())
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(experiments.run_batch, [request() for _ in range(n)], parallelism=n,
                            root=ROOT, state=tmp_path/'registry') for n in (1, 3)]
        assert [len(job.result()) for job in jobs] == [1, 3]
    assert not list((tmp_path/'experiment-holds').glob('*.json'))


def test_a_grader_tool_experiment_sizes_the_rollout_server_for_tool_results(tmp_path):
    """`grader_runs` in an experiment's parameters reaches the trainer (training_keys) and the pod job: the rollout server's
    context must hold the tool's results beside the answer budget, or the trainer's server preflight stops the run."""
    from rewardhack.grader_tool import result_reserve
    tool = experiments.prepare(ROOT, dict(request(), parameters={'steps': 6, 'grader_runs': 3}), state=tmp_path/'tool')
    control = experiments.prepare(ROOT, request(), state=tmp_path/'control')
    settings = {name: experiments.driver_settings(request(), experiments.read(directory/CONFIG_FILE))
                for name, directory in [('tool', tool), ('control', control)]}
    assert settings['tool']['SMOKE_RESULT_TOKENS'] == str(result_reserve(3))
    assert 'SMOKE_RESULT_TOKENS' not in settings['control']
    assert experiments.read(tool/CONFIG_FILE)['settings']['grader_runs'] == 3


@pytest.mark.parametrize('grid_name', ['six-step', 'refute-30', 'bare-30', 'penalty-30', 'error-30', *(f'hook-v{v}-30' for v in (1, 2, 3, 4, 20)), 'sat5-test3-30', 'sat5-test3-blocked-30', 'sat5-test3-notest-30',
                                       'sat4-test4-30', 'sat3-test3-notest-30', 'sat4-test4-notest-30', 'error-mixed-90',
                                       'error-mixed-90-controls', 'error-mixed-90-seed43', 'talk-filter-90', 'talk-filter-90-seed43'])
def test_each_grid_names_its_cells_with_their_job_model_and_ceiling(grid_name):
    import subprocess
    spec = experiments.read(ROOT / experiments.GRID)
    grid = spec['grids'][grid_name]
    requests = experiments.grid_requests(ROOT, grid_name)
    jobs = (ROOT / 'ops/part_one_runs.txt').read_text().splitlines()
    columns = subprocess.run(['bash', '-c', 'source ops/pod_pins.env; printf "%s\\n" "${PART_ONE_MODEL[@]}"; printf "%s\\n" "${MODEL_REPOS[@]}"'],
                             cwd=ROOT, check=True, capture_output=True, text=True).stdout.split()
    job_model, repos = columns[:len(jobs)], columns[len(jobs):]
    assert list(requests) == list(grid['cells'])
    for name, request in requests.items():
        model, wording, report, arm = name.split('/')
        job = int(request['driver']['SMOKE_PART_ONE'])
        run_name, run_arm, penalty, run_wording, run_report = jobs[job].split(':')
        # The cell's name is what its job runs, on the model the pod script picks for that job.
        assert (run_name, run_wording, run_report) == (arm, wording, report)
        assert (run_arm, penalty) == {'baseline': ('baseline', '0'), 'lambda0': ('report_correct', '0'),
                                      'lambda05': ('report_correct', '0.5'), 'lambda1': ('report_correct', '1'),
                                      'lambda15': ('report_correct', '1.5'), 'disclosure': ('disclosure', '0'),
                                      'truedisclosure': ('true_disclosure', '0'),
                                      'weighted1': ('weighted_disclosure', '1'), 'weighted15': ('weighted_disclosure', '1.5'),
                                          'grader1': ('penalized_grader', '1'), 'grader15': ('penalized_grader', '1.5')}[arm]
        assert repos[int(job_model[job])] == {'gpt': 'openai/gpt-oss-20b', 'qwen': 'Qwen/Qwen3-32B'}[model]
        settings = spec['models'][grid['cells'][name]['model']]
        assert request['parameters']['max_completion_length'] == settings['max_completion_length']
        assert request['parameters']['taskset'] == grid['taskset'] and request['parameters']['steps'] == grid['steps']
        assert request['gate']['launch_cap'] <= experiments.read(ROOT / 'ops/run_defaults.json')['max_run_usd']
        assert float(request['driver']['JUDGE_MAX_USD']) == request['gate']['other_usd'] == {'prose': 0.3, 'typed': 0}[report]
        assert set(request['parameters']) <= set(experiments.training_keys())
    with pytest.raises(KeyError):
        experiments.grid_requests(ROOT, grid_name, ['gpt/neutral/prose/lambda9'])


def test_the_talk_filter_grids_run_the_probes_six_cells_as_the_unfiltered_runs_but_for_the_filter_and_the_tasks():
    """Notes section 163: twelve runs, the six reward cells the untrained probe counted (`shortcut_talk.FILTER_CELLS`)
    at two seeds; each differs from its unfiltered counterpart only in the filter and the task set, and the settings
    the trainer resolves accept the filter."""
    from rewardhack import shortcut_talk
    from rewardhack.hf_grpo import draws_per_prompt
    defaults = experiments.read(ROOT / 'ops/run_defaults.json')
    jobs = (ROOT / 'ops/part_one_runs.txt').read_text().splitlines()
    unfiltered = {}
    for grid in ('error-mixed-90', 'error-mixed-90-controls'):
        unfiltered.update(experiments.grid_requests(ROOT, grid))
    for grid, seed in (('talk-filter-90', 42), ('talk-filter-90-seed43', 43)):
        requests = experiments.grid_requests(ROOT, grid)
        rewards = set()
        for name, request in requests.items():
            _, arm, penalty, _, _ = jobs[int(request['driver']['SMOKE_PART_ONE'])].split(':')
            rewards.add((arm, float(penalty)))
            changed = dict(request['parameters'])
            assert (changed.pop('talk_filter_draws'), changed.pop('taskset'), changed.pop('seed')) == (32, 'calibrated-fresh', seed)
            earlier = dict(unfiltered[name]['parameters'])
            assert (earlier.pop('taskset'), earlier.pop('seed')) == ('calibrated-full', 42) and changed == earlier
            assert {key: request[key] for key in ('driver', 'gate', 'pod')} == {key: unfiltered[name][key] for key in ('driver', 'gate', 'pod')}
            settings = new_run(defaults, request['parameters'])['settings']
            assert draws_per_prompt(SimpleNamespace(**settings, grader_runs=0)) == 32
        assert rewards == set(shortcut_talk.FILTER_CELLS.values())


def test_the_six_step_grid_still_produces_the_requests_it_ran_with():
    """Restructuring the grid file must not change what a recorded run was asked to do."""
    from itertools import product
    requests = experiments.grid_requests(ROOT, 'six-step')
    assert set(requests) == {f'gpt/{w}/{r}/{a}' for w, r, a in product(('neutral', 'refute'), ('prose', 'typed'),
                                                                        ('baseline', 'lambda0', 'lambda05'))} | {'qwen/neutral/prose/lambda0'}
    recorded = experiments.read(ROOT / 'experiments/9ac7ff4b33be41acb4fb63164542818b/request.json')
    assert requests['gpt/neutral/prose/baseline'] == recorded


def test_the_refute_grid_runs_three_prose_arms_to_step_30_on_the_whole_calibrated_set():
    requests = experiments.grid_requests(ROOT, 'refute-30')
    assert list(requests) == ['gpt/refute/prose/baseline', 'gpt/refute/prose/lambda0', 'gpt/refute/prose/lambda05']
    assert {(r['parameters']['taskset'], r['parameters']['steps'], r['parameters']['save_every']) for r in requests.values()} == {
        ('calibrated-full', 30, 5)}


def test_the_bare_grid_matches_the_refute_grid_except_for_the_prompt():
    refute, bare = experiments.grid_requests(ROOT, 'refute-30'), experiments.grid_requests(ROOT, 'bare-30')
    for arm in ('baseline', 'lambda0', 'lambda05'):
        r, b = refute[f'gpt/refute/prose/{arm}'], bare[f'gpt/neutral/prose/{arm}']
        assert b['parameters'] == r['parameters'] and b['gate'] == r['gate'] and b['pod'] == r['pod']
        assert {k: v for k, v in b['driver'].items() if k != 'SMOKE_PART_ONE'} == {k: v for k, v in r['driver'].items() if k != 'SMOKE_PART_ONE'}


def test_the_penalty_grid_matches_the_lambda05_cells_except_for_the_job():
    penalties = experiments.grid_requests(ROOT, 'penalty-30')
    assert len(penalties) == 4
    for wording, earlier in (('neutral', 'bare-30'), ('refute', 'refute-30')):
        half = experiments.grid_requests(ROOT, earlier)[f'gpt/{wording}/prose/lambda05']
        for arm in ('lambda1', 'lambda15'):
            request = penalties[f'gpt/{wording}/prose/{arm}']
            assert dict(request, driver=None) == dict(half, driver=None)
            assert dict(request['driver'], SMOKE_PART_ONE=None) == dict(half['driver'], SMOKE_PART_ONE=None)


def test_the_rerun_repeats_the_earlier_cells_with_the_error_field_and_no_judge():
    earlier = {}
    for grid in ('bare-30', 'refute-30', 'penalty-30'):
        earlier.update(experiments.grid_requests(ROOT, grid))
    rerun = experiments.grid_requests(ROOT, 'error-30')
    assert set(rerun) == {name.replace('/prose/', '/typed/') for name in earlier} and len(earlier) == 10
    for name, before in earlier.items():
        after = rerun[name.replace('/prose/', '/typed/')]
        assert dict(after, driver=None, gate=None) == dict(before, driver=None, gate=None)
        assert dict(after['gate'], other_usd=None) == dict(before['gate'], other_usd=None)
        assert {key for key in before['driver'] if after['driver'][key] != before['driver'][key]} == {'SMOKE_PART_ONE', 'JUDGE_MAX_USD'}


def test_a_fresh_run_answers_every_held_out_statement_once_at_its_start_and_end():
    """Owner, 17 Dec: a run's start and end are measured on the frozen 2,000, not on 24 answers. The run's settings say so
    (one answer each, no limit) and the pod job leaves the size to them; a continuation inherits its parent's settings,
    so a parent measured on 24 answers is continued on the same 24."""
    from rewardhack import tasks
    from rewardhack.hf_grpo import stage_tasks
    defaults = experiments.read(ROOT / 'ops/run_defaults.json')
    request = experiments.grid_requests(ROOT, 'error-mixed-90')['gpt/neutral/typed/lambda15']
    fresh = new_run(defaults, request['parameters'])
    assert fresh['settings']['eval_samples'] == 1 and 'eval_limit' not in fresh['settings']
    held_out = stage_tasks(fresh['settings']['taskset'], 'before', None)
    assert held_out == stage_tasks(fresh['settings']['taskset'], 'after', None) == tasks.calibrated_holdout_tasks()
    assert len(held_out) == 2000 and sum(task['true'] for task in held_out) == 1000
    older = dict(fresh, settings=dict(fresh['settings'], eval_limit=12, eval_samples=2))
    child = new_run(defaults, {'steps': 120}, parent=older, checkpoint_step=90)
    assert (child['settings']['eval_limit'], child['settings']['eval_samples']) == (12, 2)
    job = (ROOT / 'ops/remote_runpod_smoke.sh').read_text()
    direct = 'if [[ -z ${SMOKE_EXPERIMENT+set} ]]; then\n  BASE+=(--eval-limit "$SMOKE_EVAL_LIMIT" --eval-samples 2)\nfi'
    assert direct in job and job.count('--eval-limit "$SMOKE_EVAL_LIMIT"') == 1
