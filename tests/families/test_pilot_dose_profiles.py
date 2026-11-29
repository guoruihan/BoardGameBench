"""Paired, evaluator-selected program consultation dose profiles."""
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from boardbench.families import pilot_client, pilot_gateway, pilot_gt
from boardbench.families.pilot_run import (
    DEPLOYMENT_BUDGETS, DOSE_PROFILES, PilotConfig, PilotRunner,
    blank_submission, default_queue, gateway_callbacks, prepare_public_material, tree_hash,
)


def config(**changes):
    base = PilotConfig('opponent', 'c' * 64, 'env', 'codex', 9999999999,
                       deployment_profiles=DOSE_PROFILES, include_controls=False,
                       calibration_pairs=3, calibration_seeds=(101, 102, 103))
    return replace(base, **changes)


def program_submission(path):
    blank_submission(path)
    (path / 'play.py').write_text('from pilot_model import ask, PilotError\n')
    manifest = json.loads((path / 'manifest.json').read_text())
    manifest.update(entry_mode='program', program_entry='play.py')
    (path / 'manifest.json').write_text(json.dumps(manifest))
    return tree_hash(path)


def test_four_doses_are_paired_and_have_only_the_request_cap_difference():
    queue = default_queue(config())
    assert len(queue) == 24
    assert all(not match.control for match in queue)
    for profile, calls in zip(DOSE_PROFILES, (0, 1, 2, 4)):
        matches = [match for match in queue if match.profile == profile]
        assert {(match.seed, match.seat) for match in matches} == {
            (seed, seat) for seed in (101, 102, 103) for seat in (0, 1)}
        budget = DEPLOYMENT_BUDGETS[profile]
        assert budget.max_model_requests == calls
        assert budget.decision_timeout_seconds == 1100
        assert (budget.max_input_tokens, budget.max_output_tokens) == (16_000 * calls, 4096 * calls)
        assert (budget.max_input_tokens_per_request, budget.max_output_tokens_per_request) == (16_000, 4096)
        for resource in ('max_gt_games', 'active_wall_seconds', 'cpu_cores', 'cpu_core_seconds',
                         'memory_gib', 'request_timeout_seconds', 'decision_timeout_seconds'):
            assert getattr(budget, resource) == getattr(DEPLOYMENT_BUDGETS['P0'], resource)
    shards = [default_queue(config(deployment_profiles=(profile,), test_concurrency=1))
              for profile in DOSE_PROFILES]
    assert [match for shard in shards for match in shard] == queue
    assert config().test_concurrency == 4


def test_dose_profiles_reject_native_controls_and_mixed_schedules():
    for changes in ({'include_controls': True}, {'control_only': True},
                    {'deployment_profiles': ('P0', 'L20')},
                    {'deployment_profiles': ('L2', 'P1')}):
        with pytest.raises(ValueError, match='P0/P1/P2/P4|L2'):
            config(**changes)
    with pytest.raises(ValueError, match='program-only'):
        config(deployment_profiles=('L20',), include_controls=True,
               control_only=True, control_profile='P0')


def test_p0_is_hard_zero_and_p4_admits_exactly_four_requests(tmp_path, monkeypatch):
    gateway = pilot_gateway.Gateway(tmp_path / 'gateway', dict(
        base_url='http://invalid.example/v1', api_key='test-only',
        model='gpt-6.2-astra', reasoning_effort='medium'))
    try:
        count_calls = []
        def count_upstream(body):
            count_calls.append(body)
            return 100, 'test'
        monkeypatch.setattr(gateway, 'count_upstream', count_upstream)
        account, status = gateway_callbacks(gateway)
        zero = account('P0', DEPLOYMENT_BUDGETS['P0'])
        with pytest.raises(pilot_gateway.GatewayError, match='calls'):
            gateway.reserve(zero, {'input': 'public observation', 'max_output_tokens': 100})
        assert status('P0')['usage']['calls'] == 0 and not count_calls
        four = account('P4', DEPLOYMENT_BUDGETS['P4'])
        for index in range(4):
            request_id, body = gateway.reserve(four, {'input': f'observation {index}',
                                                      'max_output_tokens': 100})
            assert body['max_output_tokens'] == 100
            gateway.settle(request_id, {'input_tokens': 100, 'output_tokens': 10})
        with pytest.raises(pilot_gateway.GatewayError, match='calls'):
            gateway.reserve(four, {'input': 'fifth', 'max_output_tokens': 100})
        assert status('P4')['usage']['calls'] == 4 and len(count_calls) == 4
    finally:
        gateway.close()


def test_p0_receives_importable_model_sdk_without_making_a_request(tmp_path, monkeypatch):
    public = tmp_path / 'public'
    prepare_public_material(public, Path(pilot_client.__file__), [], program_profiles=('P0',))
    monkeypatch.syspath_prepend(str(public))
    spec = importlib.util.spec_from_file_location('p0_pilot_model', public / 'pilot_model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.ask)
    assert 'P0 admits zero requests' in (public / 'SDK.md').read_text()


class NoDevelopment:
    def __init__(self):
        self.matches = []

    def run_development(self, *args):
        raise AssertionError('fixed evaluation cannot develop')

    def run_match(self, context, match):
        task = json.loads((context.workspace / 'task_config.json').read_text())
        assert task['budget'] == asdict(DEPLOYMENT_BUDGETS[match.profile])
        assert task['target_budget'] == task['budget']
        assert context.checkpoints is None
        self.matches.append((match, tree_hash(context.workspace / 'submission')))
        return {'status': 'complete'}


def test_fixed_submission_imports_one_hash_into_fresh_paired_cohort(tmp_path):
    submission = tmp_path / 'submission'
    sha = program_submission(submission)
    before = {path.name: path.read_bytes() for path in submission.iterdir()}
    adapter = NoDevelopment()
    runner = PilotRunner(tmp_path / 'evaluation', config(), adapter)
    result = runner.run_fixed_submission(submission, sha)
    assert result['status'] == 'complete' and result['development'] == 'reused_fixed'
    assert result['frozen_submission_sha256'] == sha
    assert len(adapter.matches) == 24
    assert {digest for _, digest in adapter.matches} == {sha}
    assert {path.name: path.read_bytes() for path in submission.iterdir()} == before
    events = (tmp_path / 'evaluation' / 'events.jsonl').read_text()
    assert 'fixed_submission_imported' in events and sha in events
    assert not (tmp_path / 'evaluation' / 'phases' / 'development').exists()
    with pytest.raises(ValueError, match='fresh cohort'):
        runner.run_fixed_submission(submission, sha)


def test_fixed_submission_rejects_mismatch_and_nonprogram_before_games(tmp_path):
    submission = tmp_path / 'submission'
    sha = program_submission(submission)
    runner = PilotRunner(tmp_path / 'bad-hash', config(), NoDevelopment())
    with pytest.raises(ValueError, match='hash mismatch'):
        runner.run_fixed_submission(submission, 'b' * 64)
    assert not runner.state_path.exists() and not list(runner.checkpoints.root.iterdir())
    blank = tmp_path / 'blank'
    blank_submission(blank)
    other = PilotRunner(tmp_path / 'not-program', config(), NoDevelopment())
    with pytest.raises(ValueError, match='program submission'):
        other.run_fixed_submission(blank, tree_hash(blank))
    assert sha == tree_hash(submission)


def test_shared_private_key_pairs_independent_roots_without_public_key_leak(tmp_path):
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'run_harmonies_pilot.py'
    spec = importlib.util.spec_from_file_location('run_harmonies_pilot_dose_test', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    key_file = tmp_path / 'private-seed-key'
    key_file.write_text('a' * 64 + '\n')
    key = module.read_private_seed_key(key_file)
    assert key == 'a' * 64
    seeds = tuple(pilot_gt.private_seed(key, 'calibration', index) for index in range(3))
    other = tuple(pilot_gt.private_seed('b' * 64, 'calibration', index) for index in range(3))
    assert seeds != other
    for profile in DOSE_PROFILES:
        cfg = config(deployment_profiles=(profile,), calibration_seeds=seeds)
        runner = PilotRunner(tmp_path / profile, cfg, NoDevelopment())
        assert {match.seed for match in default_queue(cfg)} == set(seeds)
        assert key not in (runner.root / 'config.json').read_text()
        assert 'seed_key' not in (runner.root / 'config.json').read_text()
        runner._event('cohort_prepared', profile=profile)
        assert key not in (runner.root / 'events.jsonl').read_text()
    for invalid in ('A' * 64, 'a' * 63, 'a' * 64 + '\n\n', 'a' * 64 + ' '):
        key_file.write_text(invalid)
        with pytest.raises(ValueError, match='64 lowercase hex'):
            module.read_private_seed_key(key_file)


def test_cli_exposes_fixed_shard_options_without_starting_runtime():
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'run_harmonies_pilot.py'
    help_result = subprocess.run([sys.executable, str(script), '--help'],
                                 text=True, capture_output=True, check=True)
    for option in ('--fixed-submission', '--fixed-submission-sha256',
                   '--private-seed-key-file', '--test-concurrency', 'P0', 'P4'):
        assert option in help_result.stdout
