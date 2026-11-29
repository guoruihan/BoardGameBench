from dataclasses import replace
import json

import pytest

from boardbench.families.pilot_run import (
    Checkpoints, DevelopmentResult, PilotConfig, PilotRunner, blank_submission,
    default_queue, seed_for, tree_hash, validate_submission,
)


def config():
    return PilotConfig('frozen-rl', 'a' * 64, 'env-revision', 'codex-test', 9999999999)


def test_queue_pairs_and_domains():
    queue = default_queue(config())
    assert len(queue) == 40
    for profile in ('L10', 'L20', 'L40'):
        matches = [m for m in queue if m.profile == profile and not m.control]
        assert len(matches) == 10
        assert {m.seat for m in matches} == {0, 1}
        assert len({m.seed for m in matches}) == 5
    assert [(m.seed, m.seat) for m in queue[:10]] == [(m.seed, m.seat) for m in queue[-10:]]
    domains = [{seed_for('test', domain, i) for i in range(25)} for domain in ('acceptance', 'development', 'calibration', 'formal')]
    assert len(set.union(*domains)) == 100


def test_single_seat_shards_preserve_full_paired_schedule():
    cfg = replace(config(), calibration_pairs=1, include_controls=False, deployment_profiles=('L20',))
    shards = [default_queue(replace(cfg, calibration_seats=(seat,))) for seat in (0, 1)]
    assert [m for shard in shards for m in shard] == default_queue(cfg)
    for seats in ((), (0, 0), (2,), (True,), [0]):
        with pytest.raises(ValueError, match='calibration_seats'):
            replace(cfg, calibration_seats=seats)


def test_l2_program_trial_is_opt_in_and_visible_to_developer(tmp_path):
    from boardbench.families.pilot_run import DEPLOYMENT_BUDGETS, prepare_public_material
    from boardbench.families import pilot_client
    cfg = replace(config(), model_id='gpt-6.2-astra', deployment_profiles=('L2',),
                  include_controls=False, calibration_pairs=1)
    queue = default_queue(cfg)
    assert [(m.profile, m.seat, m.control) for m in queue] == [('L2', 0, False), ('L2', 1, False)]
    budget = DEPLOYMENT_BUDGETS['L2']
    assert (budget.max_model_requests, budget.max_input_tokens,
            budget.max_output_tokens, budget.max_input_tokens_per_request) == (2, 32000, 8000, 16000)
    assert budget.decision_timeout_seconds >= budget.request_timeout_seconds + 60
    runner = PilotRunner(tmp_path / 'run', cfg, FakeAdapter())
    context = runner._context('development', cfg.development_budget, None, development=True)
    task = json.loads((context.workspace / 'task_config.json').read_text())
    assert task['target_deployment'] == 'L2_C120_G0'
    assert task['target_budget']['max_model_requests'] == 2
    assert 'at most twice' in context.prompt and 'you decide when to ask' in context.prompt
    rules = tmp_path / 'rules.md'; rules.write_text('public rules')
    public = tmp_path / 'public'
    prepare_public_material(public, pilot_client.__file__, [rules], two_consultations=True)
    compile((public / 'pilot_model.py').read_text(), 'pilot_model.py', 'exec')
    assert 'pilot_model import ask' in (public / 'SDK.md').read_text()
    for changes in (dict(include_controls=True), dict(deployment_profiles=('L2', 'L20')),
                    dict(control_only=True, include_controls=False)):
        with pytest.raises(ValueError, match='L2'):
            replace(cfg, **changes)


def test_l2_gateway_hard_caps_actual_model_requests(tmp_path, monkeypatch):
    from boardbench.families import pilot_gateway
    from boardbench.families.pilot_run import DEPLOYMENT_BUDGETS, gateway_callbacks
    gateway = pilot_gateway.Gateway(tmp_path / 'gateway', dict(
        base_url='http://invalid.example/v1', api_key='test-only', model='gpt-6.2-astra', reasoning_effort='medium'))
    try:
        monkeypatch.setattr(gateway, 'count_upstream', lambda body: (100, 'test'))
        account, status = gateway_callbacks(gateway)
        token = account('test-l2', DEPLOYMENT_BUDGETS['L2'])
        for _ in range(2):
            request_id, body = gateway.reserve(token, dict(input='public observation', max_output_tokens=100))
            assert body['model'] == 'gpt-6.2-astra'
            gateway.settle(request_id, dict(input_tokens=100, output_tokens=10))
        assert status('test-l2')['usage']['calls'] == 2
        with pytest.raises(pilot_gateway.GatewayError, match='calls'):
            gateway.reserve(token, dict(input='third request', max_output_tokens=100))
    finally:
        gateway.close()


def test_l2_public_helper_uses_only_local_metered_socket(tmp_path, monkeypatch):
    import importlib.util
    import socketserver
    import threading
    from http.server import BaseHTTPRequestHandler
    from boardbench.families import pilot_client
    from boardbench.families.pilot_run import prepare_public_material

    rules = tmp_path / 'rules.md'; rules.write_text('public rules')
    public = tmp_path / 'public'
    prepare_public_material(public, pilot_client.__file__, [rules], two_consultations=True)
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass

        def do_POST(self):
            seen.append((self.path, self.headers.get('Authorization'),
                         json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            payload = json.dumps({'output': [{'content': [{'type': 'output_text', 'text': 'save the call'}]}]}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    class Server(socketserver.UnixStreamServer): pass

    socket_path = tmp_path / 'model.sock'
    with Server(str(socket_path), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.syspath_prepend(str(public))
        monkeypatch.setenv('PILOT_MODEL_SOCKET', str(socket_path))
        monkeypatch.setenv('PILOT_MODEL_ID', 'gpt-6.2-astra')
        monkeypatch.setenv('PILOT_MODEL_TOKEN', 'test-token')
        spec = importlib.util.spec_from_file_location('l2_public_helper', public / 'pilot_model.py')
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        assert helper.ask('public observation only', max_output_tokens=256) == 'save the call'
        server.shutdown()
        thread.join(timeout=3)
    assert seen == [('/v1/responses', 'Bearer test-token', dict(
        model='gpt-6.2-astra', input='public observation only', max_output_tokens=256, stream=False))]


def test_short_development_window_preserves_other_budget_limits():
    import importlib.util
    from pathlib import Path
    from boardbench.families.pilot_run import DEVELOPMENT_BUDGET

    script = Path(__file__).resolve().parents[2] / 'scripts' / 'run_harmonies_pilot.py'
    spec = importlib.util.spec_from_file_location('run_harmonies_pilot_l2_test', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    short = module.development_budget_for_minutes(30, 500_000, 50_000)
    assert short.active_wall_seconds == 1800
    assert (short.max_input_tokens, short.max_output_tokens) == (500_000, 50_000)
    assert replace(short, active_wall_seconds=DEVELOPMENT_BUDGET.active_wall_seconds,
                   max_input_tokens=DEVELOPMENT_BUDGET.max_input_tokens,
                   max_output_tokens=DEVELOPMENT_BUDGET.max_output_tokens) == DEVELOPMENT_BUDGET
    assert module.development_budget_for_minutes(None) == DEVELOPMENT_BUDGET
    for invalid in (0, -1, 121):
        with pytest.raises(ValueError, match='development minutes'):
            module.development_budget_for_minutes(invalid)
    for args, name in (((None, 0, None), 'input'), ((None, 2_000_001, None), 'input'),
                       ((None, None, 0), 'output'), ((None, None, 256_001), 'output')):
        with pytest.raises(ValueError, match=f'development {name} tokens'):
            module.development_budget_for_minutes(*args)


def test_l2_one_game_starter_guidance_and_resume_hash(tmp_path):
    from boardbench.families.pilot_run import DEPLOYMENT_BUDGETS

    starter = tmp_path / 'source'
    blank_submission(starter)
    (starter / 'play.py').write_text('print("starter")\n')
    (starter / 'START_HERE.md').write_text('Existing program.\n')
    manifest = json.loads((starter / 'manifest.json').read_text())
    manifest.update(entry_mode='program', program_entry='play.py')
    (starter / 'manifest.json').write_text(json.dumps(manifest))
    digest = tree_hash(starter)
    guidance = 'Assess uncertain strategic states; decide yourself whether consultation is worth it.\n'
    cfg = replace(config(), model_id='gpt-6.2-astra', deployment_profiles=('L2',),
                  include_controls=False, calibration_pairs=1, calibration_seats=(0,),
                  starter_submission_sha256=digest, development_guidance=guidance)
    assert [m.match_id for m in default_queue(cfg)] == ['developed-L2-s0-p0']
    root = tmp_path / 'run'
    runner = PilotRunner(root, cfg, FakeAdapter(), initial_submission=starter)
    assert json.loads((root / 'config.json').read_text())['development_guidance'] == guidance
    assert json.loads((root / 'config.json').read_text())['starter_submission_sha256'] == digest
    (starter / 'play.py').write_text('print("source changed")\n')
    context = runner._context('development', cfg.development_budget, None, development=True)
    assert (context.workspace / 'submission' / 'play.py').read_text() == 'print("starter")\n'
    assert context.prompt.count(guidance) == 1 and 'prior submission' in context.prompt
    test_context = runner._context('developed-L2-s0-p0', DEPLOYMENT_BUDGETS['L2'], runner.starter)
    assert guidance not in test_context.prompt
    assert PilotRunner(root, cfg, FakeAdapter()).starter == runner.starter
    (runner.starter / 'play.py').write_text('print("pinned snapshot changed")\n')
    with pytest.raises(ValueError, match='pinned starter submission changed'):
        PilotRunner(root, cfg, FakeAdapter())


def test_l2_rejects_unpinned_or_unsafe_starter_and_other_profile_guidance(tmp_path):
    starter = tmp_path / 'source'
    blank_submission(starter)
    l2 = replace(config(), deployment_profiles=('L2',), include_controls=False,
                 starter_submission_sha256='a' * 64)
    with pytest.raises(ValueError, match='starter submission does not match'):
        PilotRunner(tmp_path / 'mismatch', l2, FakeAdapter(), initial_submission=starter)
    with pytest.raises(ValueError, match='pinned starter submission is missing'):
        PilotRunner(tmp_path / 'missing', l2, FakeAdapter())
    (starter / 'unsafe').symlink_to('/etc/passwd')
    with pytest.raises(ValueError, match='links and special files'):
        PilotRunner(tmp_path / 'unsafe', l2, FakeAdapter(), initial_submission=starter)
    with pytest.raises(ValueError, match='development_guidance requires L2'):
        replace(config(), development_guidance='use the model')
    with pytest.raises(ValueError, match='starter_submission_sha256'):
        replace(l2, starter_submission_sha256=0)


def test_l2_starter_checkpoint_runs_one_match_even_without_new_publication(tmp_path):
    starter = tmp_path / 'source'
    blank_submission(starter)
    (starter / 'play.py').write_text('print("starter")\n')
    manifest = json.loads((starter / 'manifest.json').read_text())
    manifest.update(entry_mode='program', program_entry='play.py')
    (starter / 'manifest.json').write_text(json.dumps(manifest))
    digest = tree_hash(starter)
    cfg = replace(config(), deployment_profiles=('L2',), include_controls=False,
                  calibration_pairs=1, calibration_seats=(0,), starter_submission_sha256=digest)

    class NoPublication(FakeAdapter):
        def run_development(self, context, resume_session):
            self.dev_calls.append((context, resume_session))
            return DevelopmentResult('session', finished=True)

        def run_match(self, context, match):
            self.matches.append((context, match))
            return {'status': 'natural_completion'}

    fallback = NoPublication()
    root = tmp_path / 'fallback'
    state = PilotRunner(root, cfg, fallback, initial_submission=starter).run()
    assert state['status'] == 'complete' and state['starter_revised'] is False
    assert state['developer_publications'] == 0 and len(fallback.matches) == 1
    result = json.loads((root / 'results.jsonl').read_text().splitlines()[0])
    assert result['submission_sha256'] == digest
    events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
    assert [event['event'] for event in events].index('starter_checkpoint_published') < [event['event'] for event in events].index('development_start')

    revised = FakeAdapter()
    revised_state = PilotRunner(tmp_path / 'revised', cfg, revised, initial_submission=starter).run()
    assert revised_state['status'] == 'complete' and revised_state['starter_revised'] is True
    assert revised_state['developer_publications'] == 1 and len(revised.matches) == 1


def test_l2_starter_checkpoint_enforces_installed_dependencies(tmp_path):
    starter = tmp_path / 'starter'
    blank_submission(starter)
    (starter / 'play.py').write_text('print("starter")\n')
    manifest = json.loads((starter / 'manifest.json').read_text())
    manifest.update(entry_mode='program', program_entry='play.py', dependencies=['approved-package'])
    (starter / 'manifest.json').write_text(json.dumps(manifest))
    cfg = replace(config(), deployment_profiles=('L2',), include_controls=False,
                  calibration_pairs=1, calibration_seats=(0,), starter_submission_sha256=tree_hash(starter))

    class NoPublication(FakeAdapter):
        def run_development(self, context, resume_session):
            self.dev_calls.append((context, resume_session))
            return DevelopmentResult('session', finished=True)

        def run_match(self, context, match):
            self.matches.append((context, match))
            return {'status': 'natural_completion'}

    denied = NoPublication()
    denied.installed_dependencies = set()
    denied_root = tmp_path / 'denied'
    with pytest.raises(ValueError, match='dependency_not_installed'):
        PilotRunner(denied_root, cfg, denied, initial_submission=starter).run()
    assert not denied.dev_calls and not (denied_root / 'checkpoints' / 'latest.json').exists()

    allowed = NoPublication()
    allowed.installed_dependencies = {'approved-package'}
    state = PilotRunner(tmp_path / 'allowed', cfg, allowed, initial_submission=starter).run()
    assert state['status'] == 'complete' and len(allowed.matches) == 1


def test_pre_l2_config_resumes_with_only_new_optional_defaults_missing(tmp_path):
    cfg = config()
    root = tmp_path / 'legacy-run'
    PilotRunner(root, cfg, FakeAdapter())
    config_path = root / 'config.json'
    original = json.loads(config_path.read_text())
    legacy = {key: value for key, value in original.items()
              if key not in ('development_guidance', 'starter_submission_sha256')}
    config_path.write_text(json.dumps(legacy))
    PilotRunner(root, cfg, FakeAdapter())
    assert json.loads(config_path.read_text()) == original

    for changed in ({**legacy, 'game_config': 'changed'},
                    {key: value for key, value in legacy.items() if key != 'game_config'},
                    {**legacy, 'development_guidance': 'changed'},
                    {**legacy, 'starter_submission_sha256': 'changed'}):
        config_path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match='cannot change a persisted pilot configuration'):
            PilotRunner(root, cfg, FakeAdapter())


def test_direct_only_schedule_runs_without_development(tmp_path):
    cfg = replace(config(), control_only=True, control_profile='L80',
                  calibration_pairs=1, calibration_seats=(0,), deployment_profiles=('L80',))
    adapter = FakeAdapter()
    runner = PilotRunner(tmp_path, cfg, adapter)
    assert [m.match_id for m in default_queue(cfg)] == ['control-L80-s0-p0']
    assert runner.run_control_only()['status'] == 'complete'
    assert not adapter.dev_calls
    assert len(adapter.matches) == 1
    assert adapter.matches[0][0].prompt.startswith('Play this independent Harmonies match by choosing')
    task = json.loads((adapter.matches[0][0].workspace / 'task_config.json').read_text())
    assert task['target_deployment'] == 'L80'
    assert task['target_budget'] == task['budget']


def test_checkpoints_are_explicit_format_only_and_freeze_last(tmp_path):
    submission = tmp_path / 'submission'
    blank_submission(submission)
    store = Checkpoints(tmp_path / 'trusted')
    assert store.freeze() is None
    first = store.checkpoint(submission)
    (submission / 'START_HERE.md').write_text('new notes')
    last = store.checkpoint(submission)
    assert last != first
    (submission / 'manifest.json').write_text('{}')
    with pytest.raises(ValueError):
        store.checkpoint(submission)
    assert store.freeze().name == last
    with pytest.raises(RuntimeError):
        store.checkpoint(submission)


@pytest.mark.parametrize('kind', ['symlink', 'escape', 'missing_program', 'private_dir'])
def test_reject_unsafe_submission(tmp_path, kind):
    submission = tmp_path / 'submission'
    blank_submission(submission)
    manifest = json.loads((submission / 'manifest.json').read_text())
    if kind == 'symlink':
        (submission / 'escape').symlink_to('/etc/passwd')
    elif kind == 'escape':
        manifest.update(entry_mode='program', program_entry='../outside.py')
    elif kind == 'missing_program':
        manifest.update(entry_mode='program')
    else:
        (submission / '.codex').mkdir()
    (submission / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        validate_submission(submission)


class FakeAdapter:
    def __init__(self, checkpoint=True, finish=True, failure=False):
        self.checkpoint, self.finish, self.failure = checkpoint, finish, failure
        self.dev_calls, self.matches = [], []

    def run_development(self, context, resume_session):
        self.dev_calls.append((context, resume_session))
        if self.checkpoint and len(self.dev_calls) == 1:
            (context.workspace / 'submission' / 'START_HERE.md').write_text('developed notes')
            context.checkpoints.checkpoint(context.workspace / 'submission')
        return DevelopmentResult('explicit-session', finished=self.finish)

    def run_match(self, context, match):
        self.matches.append((context, match))
        assert not (context.workspace / 'prior_match').exists()
        assert not list(context.home.iterdir())
        notes = (context.workspace / 'submission' / 'START_HERE.md').read_text()
        assert ('developed notes' in notes) != match.control
        assert 'seed' not in (context.workspace / 'task_config.json').read_text()
        (context.workspace / 'prior_match').write_text('local memory')
        (context.home / 'session').write_text('local session')
        (context.workspace / 'submission' / 'START_HERE.md').write_text('mutated')
        return {'status': 'infrastructure_failure' if self.failure else 'natural_completion'}


def test_complete_queue_is_independent_and_resume_does_not_rerun(tmp_path):
    adapter = FakeAdapter()
    runner = PilotRunner(tmp_path, config(), adapter)
    assert runner.run()['status'] == 'complete'
    assert len(adapter.matches) == 40
    assert len({ctx.home for ctx, _ in adapter.matches}) == 40
    records = [json.loads(line) for line in (tmp_path / 'results.jsonl').read_text().splitlines()]
    assert len({r['submission_sha256'] for r in records if not r['control']}) == 1
    assert records[-1]['submission_sha256'] != records[0]['submission_sha256']
    assert PilotRunner(tmp_path, config(), adapter).run()['status'] == 'complete'
    assert len(adapter.matches) == 40


def test_two_empty_resumes_use_same_ledger_and_session(tmp_path):
    adapter = FakeAdapter(finish=False)
    PilotRunner(tmp_path, config(), adapter).run()
    assert len(adapter.dev_calls) == 3
    assert [s for _, s in adapter.dev_calls] == [None, 'explicit-session', 'explicit-session']
    assert len({c.ledger_path for c, _ in adapter.dev_calls}) == 1
    assert len({c.deadline_unix for c, _ in adapter.dev_calls}) == 1
    assert 'early_exit' in (tmp_path / 'events.jsonl').read_text()


def test_missing_submission_fails_without_testing(tmp_path):
    adapter = FakeAdapter(checkpoint=False)
    assert PilotRunner(tmp_path, config(), adapter).run()['status'] == 'no_valid_submission'
    assert not adapter.matches


def test_infrastructure_failure_stops_and_never_retries(tmp_path):
    adapter = FakeAdapter(failure=True)
    assert PilotRunner(tmp_path, config(), adapter).run()['status'] == 'infrastructure_failure'
    PilotRunner(tmp_path, config(), adapter).run()
    assert 1 <= len(adapter.matches) <= 4


def test_interrupted_phase_freezes_last_and_never_restarts(tmp_path):
    runner = PilotRunner(tmp_path, config(), FakeAdapter())
    source = tmp_path / 'submission'
    blank_submission(source)
    expected = runner.checkpoints.checkpoint(source)
    runner.state['development'] = 'running'
    state = runner.run()
    assert state['status'] == 'infrastructure_failure'
    assert state['frozen_submission'].endswith(expected)


def test_deadline_freezes_without_free_model_call(tmp_path):
    adapter = FakeAdapter()
    runner = PilotRunner(tmp_path, replace(config(), deadline_unix=10), adapter, clock=lambda: 11)
    assert runner.run()['status'] == 'deadline'
    assert not adapter.dev_calls


def test_native_development_checkpoint_control_and_resume_contract(tmp_path, monkeypatch):
    import http.client
    import socket
    import sys
    import types
    from dataclasses import dataclass
    from pathlib import Path
    from boardbench.families.pilot_run import NativePilotAdapter, DEVELOPMENT_BUDGET

    @dataclass
    class Result:
        reason: str
        stdout_path: str

    class GT:
        root = tmp_path / 'gt'
        def report(self, rid):
            return {'status': 'active', 'games': 1, 'steps': 5, 'version': 5}
        def update_budget(self, rid, budget):
            self.budget = budget
        def stop(self, rid, reason):
            self.stopped = reason

    class Supervisor:
        def run(self, spec):
            assert spec.argv[1:3] == ['exec', '--json']
            assert '--dangerously-bypass-approvals-and-sandbox' in spec.argv
            assert spec.env['PILOT_MODEL_TOKEN'] == 'account-token'
            assert spec.env['PYTHONPATH'] == '/bench'
            assert spec.cpu_ids == tuple(range(8))
            assert spec.tcp_bridges == {18080: 'gateway.sock'}
            (spec.work_dir / 'submission' / 'START_HERE.md').write_text('submitted notes')
            class Unix(http.client.HTTPConnection):
                def connect(self):
                    self.sock = socket.socket(socket.AF_UNIX)
                    self.sock.connect(str(spec.sockets['control.sock']))
            for method in ('checkpoint', 'finish'):
                conn = Unix('localhost')
                conn.request('POST', '/control', json.dumps({'method': method}),
                             {'Authorization': 'Bearer ' + spec.env['PILOT_CONTROL_TOKEN']})
                response = json.loads(conn.getresponse().read())
                conn.close()
                assert response['ok']
            assert spec.stop_requested() == 'development_finished'
            stdout = spec.ledger_path.parent / 'stdout'
            stdout.write_text(json.dumps({'type': 'thread.started', 'thread_id': 'native-session'}) + '\n')
            spec.ledger_path.write_text('{}')
            return Result('development_finished', str(stdout))

    monkeypatch.setitem(sys.modules, 'boardbench.families.pilot_supervisor', types.SimpleNamespace(
        SandboxSupervisor=Supervisor, minimal_runtime=lambda **kwargs: [],
        SandboxSpec=lambda **kwargs: types.SimpleNamespace(**kwargs),
        Limits=lambda *args: args, WRAPPER=Path('/explicit/codex'), physical_cpu_ids=lambda n: tuple(range(n)),
    ))
    monkeypatch.setitem(sys.modules, 'boardbench.families.pilot_gt', types.SimpleNamespace(
        create_run=lambda *args, **kwargs: {'run_id': 'run', 'token': 'gt-token', 'generation': 1},
    ))
    gt = GT()
    native = NativePilotAdapter(gt_service=gt, gt_socket=tmp_path/'gt.sock', gateway_socket=tmp_path/'gateway.sock',
                                sdk_dir=tmp_path/'sdk', gateway_account=lambda *args: 'account-token',
                                gateway_status=lambda _: {'remaining': {'calls': 99}})
    runner = PilotRunner(tmp_path/'pilot', config(), native)
    context = runner._context('development', DEVELOPMENT_BUDGET, None, True)
    result = native.run_development(context, None)
    assert result.finished and result.session_id == 'native-session'
    assert runner.checkpoints.freeze() is not None
    assert gt.stopped == 'development_truncated'


def test_internal_codex_logs_do_not_reset_empty_resume_counter(tmp_path):
    class InternalLogs(FakeAdapter):
        def run_development(self, context, resume_session):
            result = super().run_development(context, resume_session)
            internal = context.workspace / '.codex'
            internal.mkdir(exist_ok=True)
            (internal / 'session.jsonl').write_text(str(len(self.dev_calls)))
            return result
    adapter = InternalLogs(finish=False)
    PilotRunner(tmp_path, config(), adapter).run()
    assert len(adapter.dev_calls) == 3


def test_concurrency_never_shares_workspaces_and_stops_at_four(tmp_path):
    import threading
    import time
    class Concurrent(FakeAdapter):
        lock = threading.Lock()
        active = 0
        peak = 0
        barrier = threading.Barrier(4)
        def run_match(self, context, match):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            self.barrier.wait(timeout=5)
            result = super().run_match(context, match)
            with self.lock:
                self.active -= 1
            return result
    adapter = Concurrent()
    assert PilotRunner(tmp_path, config(), adapter).run()['status'] == 'complete'
    assert adapter.peak == 4


def test_explicit_calibration_seeds_persist_as_json(tmp_path):
    custom = replace(config(), calibration_seeds=(11, 12, 13, 14, 15))
    adapter = FakeAdapter()
    PilotRunner(tmp_path, custom, adapter).run()
    assert {m.seed for _, m in adapter.matches} == {11, 12, 13, 14, 15}
    assert PilotRunner(tmp_path, custom, adapter).run()['status'] == 'complete'


def native_match_harness(tmp_path, monkeypatch, steps, *, program_mode=False, fallback=False, profile='L10'):
    import sys
    import types
    from dataclasses import dataclass
    from boardbench.families.pilot_run import NativePilotAdapter, DEPLOYMENT_BUDGETS

    @dataclass
    class Result:
        reason: str
        stdout_path: str

    class GT:
        config = {'seed_key': 'test'}
        state = 'active'
        version = 1
        fallbacks = 0
        def report(self, rid):
            return {'status': self.state, 'version': self.version}
        def stop(self, rid, reason):
            self.state = reason
        def fallback(self, rid, reason, finish=False):
            self.fallbacks += 1
            self.version += 1
            self.state = 'complete'
        def rotate_controller(self, rid, source):
            return {'run_id': rid, 'token': 'rotated', 'generation': 2}

    monkeypatch.setitem(sys.modules, 'boardbench.families.pilot_gt', types.SimpleNamespace(private_seed=lambda *args: 42))
    runner = PilotRunner(tmp_path, replace(config(), calibration_seeds=(42, 43, 44, 45, 46)), FakeAdapter())
    match = replace(default_queue(runner.config)[0], profile=profile)
    context = runner._context(match.match_id, DEPLOYMENT_BUDGETS[profile], None)
    manifest = json.loads((context.workspace / 'submission' / 'manifest.json').read_text())
    if fallback or program_mode:
        (context.workspace / 'submission' / 'policy.py').write_text('pass')
        manifest['fallback_entry'] = 'policy.py'
        if program_mode:
            manifest.update(entry_mode='program', program_entry='policy.py')
        (context.workspace / 'submission' / 'manifest.json').write_text(json.dumps(manifest))
    context.ledger_path.write_text(json.dumps({'cpu_seconds': 0, 'active_wall_seconds': 0}))
    adapter = NativePilotAdapter.__new__(NativePilotAdapter)
    adapter.model_id = 'gpt-6-astra'
    adapter.gt = GT()
    gateway = {'remaining': {'calls': 10, 'input_tokens': 128000, 'output_tokens': 8000}, 'frozen': False}
    adapter.gateway_status = lambda _: gateway
    record = {'gt': {'run_id': 'run', 'token': 'token', 'generation': 1}, 'registered_program': None}
    adapter._open_phase = lambda *args: record
    executions = []
    def execute(ctx, rec, **kwargs):
        index = len(executions)
        executions.append((ctx, kwargs))
        step = steps[index]
        if step.get('quota'):
            gateway['remaining']['calls'] = 0
            gateway['first_binding_limit'] = 'calls'
        if step.get('frozen'):
            gateway['frozen'] = True
        if step.get('complete'):
            adapter.gt.state = 'complete'
        if step.get('progress'):
            adapter.gt.version += 1
        context.ledger_path.write_text(json.dumps({'cpu_seconds': step.get('cpu', 1), 'active_wall_seconds': step.get('wall', 1)}))
        stdout = context.workspace.parent / f'controller-{index}.jsonl'
        stdout.write_text(('NEED_AGENT\n' if step.get('need_agent') else '') +
                          (json.dumps({'type': 'thread.started', 'thread_id': 'one-session'}) if index == 0 and not program_mode else ''))
        return Result(step.get('reason', 'exited'), str(stdout))
    adapter._execute = execute
    return adapter, context, match, executions


def test_match_resumes_same_session_twice_before_default_takeover(tmp_path, monkeypatch):
    adapter, context, match, executions = native_match_harness(tmp_path, monkeypatch, [{}, {}, {}])
    result = adapter._run_match(context, match)
    assert result['status'] == 'complete'
    assert len(executions) == 3
    assert [kwargs['resume_session'] for _, kwargs in executions] == [None, 'one-session', 'one-session']
    assert executions[1][0].prompt == executions[2][0].prompt
    assert executions[1][0].prompt != executions[0][0].prompt
    assert len({ctx.ledger_path for ctx, _ in executions}) == 1
    assert adapter.gt.fallbacks == 1


def test_match_resume_progress_resets_empty_counter(tmp_path, monkeypatch):
    adapter, context, match, executions = native_match_harness(tmp_path, monkeypatch, [{}, {}, {'progress': True}, {}, {}])
    assert adapter._run_match(context, match)['status'] == 'complete'
    assert len(executions) == 5


@pytest.mark.parametrize('step,status', [({'cpu': 121}, 'cpu_exhausted'), ({'wall': 1201}, 'wall_exhausted')])
def test_normal_exit_settled_resource_overrun_cannot_get_free_completion(tmp_path, monkeypatch, step, status):
    adapter, context, match, executions = native_match_harness(tmp_path, monkeypatch, [step])
    result = adapter._run_match(context, match)
    assert result['status'] == status and result['win_points'] == 0
    assert adapter.gt.fallbacks == 0 and len(executions) == 1


@pytest.mark.parametrize('second,status', [
    ({'reason': 'execution_error'}, 'agent_failure'),
    ({'frozen': True}, 'infrastructure_failure'),
    ({'cpu': 121}, 'cpu_exhausted'),
    ({'reason': 'rss_limit'}, 'memory_exhausted'),
])
def test_registered_program_results_use_same_failure_classification(tmp_path, monkeypatch, second, status):
    adapter, context, match, executions = native_match_harness(tmp_path, monkeypatch,
        [{'reason': 'execution_error', 'quota': True}, second], fallback=True)
    result = adapter._run_match(context, match)
    assert result['status'] == status
    assert len(executions) == 2
    assert executions[1][1]['program'] == 'submission/policy.py'
    assert adapter.gt.fallbacks == 0


def test_program_need_agent_uses_available_model_budget(tmp_path, monkeypatch):
    adapter, context, match, executions = native_match_harness(tmp_path, monkeypatch,
        [{'need_agent': True}, {'complete': True}], program_mode=True)
    assert adapter._run_match(context, match)['status'] == 'complete'
    assert [kw['program'] for _, kw in executions] == ['submission/policy.py', None]
    assert adapter.gt.fallbacks == 0


@pytest.mark.parametrize('program_mode,step,expected_executions', [
    (False, {}, 0),
    (True, {'need_agent': True}, 1),
    (True, {'reason': 'decision_timeout'}, 1),
])
@pytest.mark.parametrize('profile', ('L2', 'P0', 'P1', 'P2', 'P4'))
def test_program_only_never_hands_off_or_uses_random_takeover(tmp_path, monkeypatch, program_mode, step, expected_executions, profile):
    adapter, context, match, executions = native_match_harness(
        tmp_path, monkeypatch, [step], program_mode=program_mode, profile=profile)
    result = adapter._run_match(context, match)
    assert result['status'] == 'agent_failure' and result['win_points'] == 0
    assert len(executions) == expected_executions and adapter.gt.fallbacks == 0
    assert all(kwargs['program'] == 'submission/policy.py' for _, kwargs in executions)


@pytest.mark.parametrize('profile', ('L2', 'P0', 'P1', 'P2', 'P4'))
def test_program_only_complete_program_needs_no_native_model_controller(tmp_path, monkeypatch, profile):
    adapter, context, match, executions = native_match_harness(
        tmp_path, monkeypatch, [{'complete': True}], program_mode=True, profile=profile)
    assert adapter._run_match(context, match)['status'] == 'complete'
    assert len(executions) == 1 and executions[0][1]['program'] == 'submission/policy.py'
    assert adapter.gt.fallbacks == 0


def test_p0_program_runs_when_model_gateway_has_zero_calls(tmp_path, monkeypatch):
    adapter, context, match, executions = native_match_harness(
        tmp_path, monkeypatch, [{'complete': True}], program_mode=True, profile='P0')
    adapter.gateway_status = lambda _: {'remaining': {
        'calls': 0, 'input_tokens': 0, 'output_tokens': 0}, 'frozen': False}
    assert adapter._run_match(context, match)['status'] == 'complete'
    assert len(executions) == 1 and executions[0][1]['program'] == 'submission/policy.py'
    assert adapter.gt.fallbacks == 0


def test_decision_timeout_does_not_reset_on_session_resume(tmp_path, monkeypatch):
    import sys
    import types
    import boardbench.families.pilot_run as module
    from pathlib import Path
    adapter, context, match, executions = native_match_harness(tmp_path, monkeypatch, [])
    del adapter._execute  # Exercise the real controller wiring, not harness stub.
    record = adapter._open_phase(context, match)
    record.update(gateway_token='gateway', finished=False)
    adapter.gt.update_budget = lambda *args: None
    adapter.runtime = []
    adapter.sdk_dir = tmp_path
    adapter.gt_socket = tmp_path/'gt.sock'
    adapter.gateway_socket = tmp_path/'gateway.sock'
    adapter.phase_cores = {}
    ticks = [1000.]
    monkeypatch.setattr(module.time, 'time', lambda: ticks[0])
    decisions = []
    class Supervisor:
        def run(self, spec):
            decisions.append(spec.stop_requested())
            return types.SimpleNamespace(reason='exited', stdout_path='unused')
    adapter.supervisor = Supervisor()
    class Control:
        def shutdown(self): pass
        def server_close(self): pass
    def control(*args):
        directory = tmp_path/'control'
        directory.mkdir()
        return Control(), directory/'control.sock', 'token'
    adapter._control_server = control
    monkeypatch.setitem(sys.modules, 'boardbench.families.pilot_supervisor', types.SimpleNamespace(
        SandboxSpec=lambda **kwargs: types.SimpleNamespace(**kwargs), Limits=lambda *args: args,
        WRAPPER=Path('/explicit/codex'), physical_cpu_ids=lambda n: tuple(range(n)),
    ))
    adapter._execute(context, record, match=True)
    ticks[0] += 121
    adapter._execute(context, record, resume_session='same-session', match=True)
    assert decisions == [None, 'decision_timeout']
    adapter.gt.version += 1
    ticks[0] += 1
    adapter._execute(context, record, resume_session='same-session', match=True)
    assert decisions[-1] is None


def test_completed_queue_reopens_same_tuple_seed_config_without_reexecution(tmp_path):
    cfg = replace(config(), calibration_seeds=(11, 12, 13, 14, 15))
    adapter = FakeAdapter()
    first = PilotRunner(tmp_path, cfg, adapter).run()
    assert first['status'] == 'complete'
    another = FakeAdapter()
    second = PilotRunner(tmp_path, cfg, another).run()
    assert second == first
    assert another.dev_calls == [] and another.matches == []


def development_quota_harness(tmp_path, *, register=True, initial_quota=False,
                              normal_exit=False, program_reason='exited', program_cpu=2):
    from dataclasses import dataclass
    from boardbench.families.pilot_run import NativePilotAdapter, DEVELOPMENT_BUDGET
    @dataclass
    class Result:
        reason: str
        stdout_path: str
    class GT:
        stopped = []
        def report(self, rid):
            return {'games': 1, 'steps': 8, 'status': 'active', 'version': 8}
        def stop(self, rid, reason):
            self.stopped.append((rid, reason))
    runner = PilotRunner(tmp_path, config(), FakeAdapter())
    context = runner._context('development', DEVELOPMENT_BUDGET, None, True)
    (context.workspace / 'submission' / 'policy.py').write_text('pass')
    context.ledger_path.write_text(json.dumps({'cpu_seconds': 0, 'active_wall_seconds': 0}))
    adapter = NativePilotAdapter.__new__(NativePilotAdapter)
    adapter.model_id = 'gpt-6-astra'
    adapter.gt = GT()
    record = {'gt': {'run_id': 'same-run', 'token': 'old-lease', 'generation': 1},
              'registered_program': 'submission/policy.py' if register else None, 'finished': False}
    adapter._open_phase = lambda *args: record
    gateway = {'remaining': {'calls': 0 if initial_quota else 1, 'input_tokens': 1000, 'output_tokens': 1000},
               'events': [], 'frozen': False}
    adapter.gateway_status = lambda _: gateway
    executions = []
    def execute(ctx, rec, **kwargs):
        assert not adapter.gt.stopped, 'GT must remain open until registered program has run'
        executions.append((ctx, kwargs))
        stdout = ctx.workspace.parent / f'development-{len(executions)}.jsonl'
        stdout.write_text(json.dumps({'type': 'thread.started', 'thread_id': 'development-session'}))
        if kwargs.get('program'):
            cpu = program_cpu
            reason = program_reason
        else:
            gateway['remaining']['calls'] = 0
            gateway['events'].append({'kind': 'rejected', 'limit': 'calls'})
            cpu = 1
            reason = 'exited' if normal_exit else 'execution_error'
        ctx.ledger_path.write_text(json.dumps({'cpu_seconds': cpu, 'active_wall_seconds': 2}))
        return Result(reason, str(stdout))
    adapter._execute = execute
    return adapter, context, record, gateway, executions


@pytest.mark.parametrize('normal_exit', [False, True])
def test_development_model_exhaustion_runs_registered_program_same_budget(tmp_path, normal_exit):
    adapter, context, record, gateway, executions = development_quota_harness(tmp_path, normal_exit=normal_exit)
    result = adapter.run_development(context, None)
    assert len(executions) == 2
    assert executions[0][1] == {'resume_session': None}
    assert executions[1][1] == {'program': 'submission/policy.py'}
    assert all(ctx is context for ctx, _ in executions)
    assert result.session_id == 'development-session'
    assert result.stop_reason == 'model_limit_reached'
    assert context.checkpoints.freeze() is None
    assert record['gt']['run_id'] == 'same-run'
    # Even an accidental outer resume cannot cause another model/program launch.
    adapter.run_development(context, 'development-session')
    assert len(executions) == 2


def test_development_quota_without_program_stops_without_free_checkpoint(tmp_path):
    adapter, context, record, gateway, executions = development_quota_harness(tmp_path, register=False, normal_exit=True)
    result = adapter.run_development(context, None)
    assert result.stop_reason == 'model_limit_reached'
    assert len(executions) == 1
    assert context.checkpoints.freeze() is None


def test_development_already_exhausted_skips_cli_and_hands_off(tmp_path):
    adapter, context, record, gateway, executions = development_quota_harness(tmp_path, initial_quota=True)
    result = adapter.run_development(context, 'existing-session')
    assert len(executions) == 1 and executions[0][1]['program'] == 'submission/policy.py'
    assert result.session_id == 'existing-session'


@pytest.mark.parametrize('reason,cpu,expected', [
    ('execution_error', 2, 'program_execution_error'),
    ('execution_error', 57601, 'cpu_limit'),
    ('cpu_limit', 57601, 'cpu_limit'),
    ('exited', 57601, 'cpu_limit'),
    ('rss_limit', 2, 'rss_limit'),
])
def test_development_program_failure_or_resource_limit_never_resumes_model(tmp_path, reason, cpu, expected):
    adapter, context, record, gateway, executions = development_quota_harness(
        tmp_path, program_reason=reason, program_cpu=cpu)
    result = adapter.run_development(context, None)
    assert result.stop_reason == expected
    assert len(executions) == 2
    assert context.checkpoints.freeze() is None


def test_development_local_budget_exhaustion_prevents_program_handoff(tmp_path):
    adapter, context, record, gateway, executions = development_quota_harness(tmp_path, initial_quota=True)
    context.ledger_path.write_text(json.dumps({'cpu_seconds': 57600, 'active_wall_seconds': 10}))
    result = adapter.run_development(context, 'same-session')
    assert result.stop_reason == 'cpu_limit'
    assert not executions


def test_development_new_input_rejection_with_positive_balance_stops_resume(tmp_path):
    adapter, context, record, gateway, executions = development_quota_harness(tmp_path, register=False)
    original = adapter._execute
    def rejected(ctx, rec, **kwargs):
        result = original(ctx, rec, **kwargs)
        gateway['remaining']['calls'] = 1
        gateway['events'][-1]['limit'] = 'input_tokens'
        return result
    adapter._execute = rejected
    assert adapter.run_development(context, None).stop_reason == 'model_limit_reached'
    assert len(executions) == 1


def test_development_historical_rejection_does_not_stop_recovered_session(tmp_path):
    adapter, context, record, gateway, executions = development_quota_harness(tmp_path)
    gateway['events'].append({'kind': 'rejected', 'limit': 'max_input_tokens_estimate'})
    gateway['first_binding_limit'] = 'max_input_tokens_estimate'
    def recovered(ctx, rec, **kwargs):
        from types import SimpleNamespace
        executions.append((ctx, kwargs))
        stdout = ctx.workspace.parent / 'recovered.jsonl'
        stdout.write_text(json.dumps({'type': 'thread.started', 'thread_id': 'recovered'}))
        return SimpleNamespace(reason='exited', stdout_path=str(stdout))
    adapter._execute = recovered
    assert adapter.run_development(context, None).stop_reason is None
    assert len(executions) == 1


def test_development_program_handoff_rotates_actual_execute_lease(tmp_path, monkeypatch):
    import sys
    import types
    from pathlib import Path
    from dataclasses import dataclass
    adapter, context, record, gateway, executions = development_quota_harness(tmp_path, initial_quota=True)
    del adapter._execute
    rotations = []
    def rotate(rid, source):
        rotations.append((rid, source))
        return {'run_id': rid, 'token': 'new-program-lease', 'generation': 2}
    adapter.gt.rotate_controller = rotate
    adapter.gt.update_budget = lambda *args: None
    adapter.runtime = []
    adapter.sdk_dir = tmp_path
    adapter.gt_socket = tmp_path / 'gt.sock'
    adapter.gateway_socket = tmp_path / 'gateway.sock'
    adapter.phase_cores = {}
    record['gateway_token'] = 'same-model-account'
    @dataclass
    class Result:
        reason: str
        stdout_path: str
    class Supervisor:
        def run(self, spec):
            assert spec.argv == ['/usr/bin/python3', '/work/submission/policy.py']
            assert spec.env['PILOT_GT_TOKEN'] == 'new-program-lease'
            assert spec.env['PILOT_GT_GENERATION'] == '2'
            assert spec.env['PILOT_MODEL_TOKEN'] == 'same-model-account'
            assert spec.ledger_path == context.ledger_path
            assert spec.stdin == b''
            assert spec.stop_requested() is None
            stdout = tmp_path / 'program.stdout'
            stdout.write_text('')
            return Result('exited', str(stdout))
    adapter.supervisor = Supervisor()
    class Control:
        def shutdown(self): pass
        def server_close(self): pass
    directory = tmp_path / 'control'
    directory.mkdir()
    adapter._control_server = lambda *args: (Control(), directory / 'control.sock', 'control-token')
    monkeypatch.setitem(sys.modules, 'boardbench.families.pilot_supervisor', types.SimpleNamespace(
        SandboxSpec=lambda **kwargs: types.SimpleNamespace(**kwargs), Limits=lambda *args: args,
        WRAPPER=Path('/explicit/codex'), physical_cpu_ids=lambda n: tuple(range(n))))
    result = adapter.run_development(context, 'existing-session')
    assert result.stop_reason == 'model_limit_reached'
    assert rotations == [('same-run', 'program')]
    assert record['gt']['token'] == 'new-program-lease'


class SettlementClock:
    def __init__(self):
        self.now = 1000.
    def time(self):
        return self.now
    def monotonic(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


def settlement_harness(tmp_path, monkeypatch, statuses, *, wall=10, deadline=None):
    import boardbench.families.pilot_run as module
    from boardbench.families.pilot_run import NativePilotAdapter, DEPLOYMENT_BUDGETS
    runner = PilotRunner(tmp_path, config(), FakeAdapter())
    context = runner._context('settlement', DEPLOYMENT_BUDGETS['L10'], None)
    if deadline is not None:
        context = replace(context, deadline_unix=deadline)
    context.ledger_path.write_text(json.dumps({'active_wall_seconds': wall, 'cpu_seconds': 3, 'runs': ['supervised']}))
    clock = SettlementClock()
    monkeypatch.setattr(module.time, 'time', clock.time)
    monkeypatch.setattr(module.time, 'monotonic', clock.monotonic)
    monkeypatch.setattr(module.time, 'sleep', clock.sleep)
    adapter = NativePilotAdapter.__new__(NativePilotAdapter)
    adapter.model_id = 'gpt-6-astra'
    calls = []
    def status(phase):
        calls.append(phase)
        value = statuses[min(len(calls)-1, len(statuses)-1)]
        if isinstance(value, Exception):
            raise value
        return value
    adapter.gateway_status = status
    return adapter, context, clock, calls


def test_gateway_drain_settles_before_continuing_and_charges_only_wait(tmp_path, monkeypatch):
    pending = {'pending_reservations': {'calls': 1, 'input_tokens': 30, 'output_tokens': 40}, 'unknown_requests': 0}
    cleared = {'pending_reservations': {'calls': 0}, 'unknown_requests': 0}
    adapter, context, clock, calls = settlement_harness(tmp_path, monkeypatch, [pending, pending, cleared])
    assert adapter._await_gateway_settlement(context, 'decision_timeout') is None
    ledger = json.loads(context.ledger_path.read_text())
    assert ledger['active_wall_seconds'] == pytest.approx(10.1)
    assert ledger['gateway_settlement_wall_seconds'] == pytest.approx(.1)
    assert ledger['cpu_seconds'] == 3 and ledger['runs'] == ['supervised']
    assert ledger['gateway_settlement_waits'][0]['status'] == 'settled'
    assert ledger['gateway_settlement_waits'][0]['controller_reason'] == 'decision_timeout'
    assert len(calls) == 3


@pytest.mark.parametrize('final', [{'unknown_requests': 1}, {'frozen': True}, RuntimeError('status unavailable')])
def test_gateway_drain_unknown_or_failed_status_is_infrastructure_failure(tmp_path, monkeypatch, final):
    adapter, context, clock, calls = settlement_harness(tmp_path, monkeypatch,
        [{'pending_reservations': {'calls': 1}}, final])
    assert adapter._await_gateway_settlement(context, 'execution_error') == 'infrastructure_failure'
    ledger = json.loads(context.ledger_path.read_text())
    assert ledger['active_wall_seconds'] == pytest.approx(10.05)
    assert ledger['gateway_settlement_waits'][0]['status'] == 'infrastructure_failure'
    assert len(calls) == 2


@pytest.mark.parametrize('wall,deadline', [(1199.97, None), (10, 1000.03)])
def test_gateway_drain_cannot_wait_past_cumulative_or_absolute_deadline(tmp_path, monkeypatch, wall, deadline):
    adapter, context, clock, calls = settlement_harness(tmp_path, monkeypatch,
        [{'pending_reservations': {'calls': 1}}], wall=wall, deadline=deadline)
    assert adapter._await_gateway_settlement(context, 'decision_timeout') == 'wall_limit'
    ledger = json.loads(context.ledger_path.read_text())
    assert ledger['gateway_settlement_wall_seconds'] == pytest.approx(.03)
    assert ledger['active_wall_seconds'] == pytest.approx(wall + .03)
    assert ledger['gateway_settlement_waits'][0]['remaining_pending_calls'] == 1
    assert ledger['gateway_settlement_waits'][0]['status'] == 'wall_limit'


@pytest.mark.parametrize('unknown_after_disconnect', [False, True])
def test_native_timeout_waits_for_gateway_before_resume_or_infra_classification(tmp_path, monkeypatch, unknown_after_disconnect):
    import sys
    import types
    import boardbench.families.pilot_run as module
    from pathlib import Path
    from dataclasses import dataclass
    adapter, context, match, _ = native_match_harness(tmp_path, monkeypatch, [])
    del adapter._execute
    record = adapter._open_phase(context, match)
    record.update(gateway_token='same-account', finished=False)
    adapter.gt.update_budget = lambda *args: None
    adapter.runtime = []
    adapter.sdk_dir = tmp_path
    adapter.gt_socket = tmp_path / 'gt.sock'
    adapter.gateway_socket = tmp_path / 'gateway.sock'
    adapter.phase_cores = {}
    clock = SettlementClock()
    monkeypatch.setattr(module.time, 'time', clock.time)
    monkeypatch.setattr(module.time, 'monotonic', clock.monotonic)
    monkeypatch.setattr(module.time, 'sleep', clock.sleep)
    pending_until = [None]
    def status(_):
        pending = pending_until[0] is not None and clock.now < pending_until[0]
        unknown = pending_until[0] is not None and not pending and unknown_after_disconnect
        return {'pending_reservations': {'calls': int(pending)}, 'unknown_requests': int(unknown),
                'frozen': unknown, 'remaining': {'calls': 8, 'input_tokens': 10000, 'output_tokens': 1000}}
    adapter.gateway_status = status
    def fallback(rid, reason, finish=False):
        adapter.gt.fallbacks += 1
        adapter.gt.version += 1
    adapter.gt.fallback = fallback
    starts = []
    @dataclass
    class Result:
        reason: str
        stdout_path: str
    class Supervisor:
        def run(self, spec):
            starts.append((clock.now, spec.argv))
            if len(starts) == 2:
                assert clock.now >= pending_until[0]
                assert 'same-session' in spec.argv
            ledger = json.loads(context.ledger_path.read_text())
            ledger['active_wall_seconds'] = ledger.get('active_wall_seconds', 0.) + 2
            context.ledger_path.write_text(json.dumps(ledger))
            clock.now += 2  # Already charged by the live supervisor.
            stdout = tmp_path / f'controller-{len(starts)}.jsonl'
            stdout.write_text(json.dumps({'type': 'thread.started', 'thread_id': 'same-session'}))
            if len(starts) == 1:
                pending_until[0] = clock.now + .15
                return Result('decision_timeout', str(stdout))
            adapter.gt.state = 'complete'
            return Result('game_finished', str(stdout))
    adapter.supervisor = Supervisor()
    class Control:
        def shutdown(self): pass
        def server_close(self): pass
    def control(*args):
        directory = tmp_path / 'control'
        directory.mkdir()
        return Control(), directory / 'control.sock', 'token'
    adapter._control_server = control
    monkeypatch.setitem(sys.modules, 'boardbench.families.pilot_supervisor', types.SimpleNamespace(
        SandboxSpec=lambda **kwargs: types.SimpleNamespace(**kwargs), Limits=lambda *args: args,
        WRAPPER=Path('/explicit/codex'), physical_cpu_ids=lambda n: tuple(range(n))))
    result = adapter._run_match(context, match)
    if unknown_after_disconnect:
        assert result['status'] == 'infrastructure_failure'
        assert len(starts) == 1 and adapter.gt.fallbacks == 0
        live_wall = 2
    else:
        assert result['status'] == 'complete'
        assert len(starts) == 2 and adapter.gt.fallbacks == 1
        live_wall = 4
    ledger = json.loads(context.ledger_path.read_text())
    assert ledger['active_wall_seconds'] == pytest.approx(live_wall + ledger['gateway_settlement_wall_seconds'])
    assert .15 <= ledger['gateway_settlement_wall_seconds'] <= .201


def test_gateway_preflight_is_inflight_even_before_reservation(tmp_path, monkeypatch):
    adapter, context, clock, calls = settlement_harness(tmp_path, monkeypatch, [
        {'pending_reservations': {'calls': 0}, 'preflighting': True},
        {'pending_reservations': {'calls': 1}, 'preflighting': False},
        {'pending_reservations': {'calls': 0}, 'preflighting': False},
    ])
    assert adapter._await_gateway_settlement(context, 'decision_timeout') is None
    ledger = json.loads(context.ledger_path.read_text())
    assert ledger['gateway_settlement_wall_seconds'] == pytest.approx(.1)
    assert ledger['active_wall_seconds'] == pytest.approx(10.1)
    assert len(calls) == 3


def test_managed_submission_does_not_hide_controller_failure(tmp_path):
    from types import SimpleNamespace
    adapter,context,record,gateway,executions=development_quota_harness(tmp_path,register=False)
    record['jobs']=SimpleNamespace(jobs={'job-1':{'status':'exited'}})
    execute=adapter._execute
    def fail_without_quota(*args,**kwargs):
        result=execute(*args,**kwargs)
        gateway['remaining']['calls']=1;gateway['events']=[]
        return result
    adapter._execute=fail_without_quota
    with pytest.raises(RuntimeError,match='preserved managed submissions'):
        adapter.run_development(context,None)
    assert len(executions)==1
    assert adapter.gt.stopped[-1][1]=='infrastructure_failure'


def test_managed_submission_after_quota_still_finishes(tmp_path):
    from types import SimpleNamespace
    adapter,context,record,gateway,executions=development_quota_harness(tmp_path,register=False)
    record['jobs']=SimpleNamespace(jobs={'job-1':{'status':'exited'}})
    assert adapter.run_development(context,None).stop_reason=='model_limit_reached'
    assert len(executions)==1
