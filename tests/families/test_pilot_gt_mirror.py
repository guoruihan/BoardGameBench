"""Trusted GT integration checks for the isolated, fixed P0 mirror opponent."""
import json
import os
import sys
from types import SimpleNamespace

import pytest

from boardbench.families import pilot_gt as gt, pilot_run


class SmallEnv:
    def __init__(self):
        self.n = 0
        self.current_player = 0

    def reset(self, seed, first_player=0):
        self.secret_seed = seed

    def legal_actions(self):
        return [{'move': 0}, {'move': 1}]

    def observe(self, seat):
        return {'player': seat, 'turn': self.n}

    def step(self, action):
        self.n += 1
        self.current_player = 1 - self.current_player

    def outcome(self):
        return {'terminated': self.n >= 12, 'winners': [0], 'scores': [10, 5]}


class FakeMirror:
    instances = []
    illegal = False

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.cpu_seconds = 0.
        self.wall_seconds = 0.
        self.failure = None
        self.closed = False
        self.inputs = []
        self.instances.append(self)

    def decide(self, public_outer, legal):
        assert public_outer['seat'] == self.kwargs['seat'] == 1
        assert public_outer['observation']['player'] == 1
        assert 'seed' not in json.dumps(public_outer).lower()
        assert public_outer['budget']['limits']['cpu_core_seconds'] == 120
        assert [item['action_index'] for item in legal] == [0, 1]
        self.inputs.append((public_outer, legal))
        self.cpu_seconds += .5
        return 99 if self.illegal else 0

    def close(self):
        self.closed = True
        return SimpleNamespace(cpu_seconds=self.cpu_seconds + .05,
                               active_wall_seconds=1., exit_code=0,
                               reason='exited', cleanup_verified=True)


def prepare(tmp_path, monkeypatch):
    from boardbench.families import pilot_mirror
    manifest = {'manifest_sha256': 'pool', 'games': {'harmonies': {
        'config': gt.CONFIG, 'rules_version': '1', 'members': {}}}}
    monkeypatch.setattr(gt, 'verify_pool', lambda _: manifest)
    monkeypatch.setattr(gt, 'game_class', lambda _: SmallEnv)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda _: None))
    monkeypatch.setattr(pilot_mirror, 'MirrorProgram', FakeMirror)
    monkeypatch.setattr(pilot_run, 'validate_submission', lambda _: {'entry_mode': 'program'})
    monkeypatch.setattr(pilot_run, 'tree_hash', lambda _: 'a' * 64)
    source = tmp_path / 'source'
    source.mkdir()
    sdk = tmp_path / 'public'
    sdk.mkdir()
    root = tmp_path / 'gt'
    identity = gt.initialize(root, tmp_path / 'pool', opponent='mirror_p0',
                             mirror_source=source, mirror_sha256='a' * 64)
    assert identity['opponent_kind'] == 'fixed_program'
    assert identity['weights_sha256'] == 'a' * 64
    assert identity['mirror_decision_timeout_seconds'] == 180
    assert 'mirror_source' not in identity
    assert json.loads((root / 'private.json').read_text())['mirror_source'] == str(source)
    service = gt.PilotService(root, mirror_sdk_dir=sdk,
                              mirror_cpu_ids=(min(os.sched_getaffinity(0)),))
    return service, identity


def call(service, controller, method, **kwargs):
    import uuid
    return service.request(controller['token'], uuid.uuid4().hex,
                           dict(method=method, generation=controller['generation'], **kwargs))


def test_mirror_gets_only_public_seat_view_and_separate_cpu(tmp_path, monkeypatch):
    FakeMirror.instances = []
    FakeMirror.illegal = False
    service, identity = prepare(tmp_path, monkeypatch)
    try:
        controller = gt.create_run(service.root, phase='calibration', seat=0)
        controller = service.rotate_controller(controller['run_id'], source='program')
        assert call(service, controller, 'new_game')['ok']
        for _ in range(6):
            version = service.report(controller['run_id'])['version']
            assert call(service, controller, 'act', version=version, action_index=0)['ok']
        report = service.report(controller['run_id'])
        outcome = report['outcomes'][0]
        assert report['status'] == 'complete' and outcome['natural']
        assert report['sources'] == {'program': 6, 'opponent': 6}
        assert report['opponent_cpu_seconds'] >= 3.
        assert outcome['opponent_program']['source_sha256'] == 'a' * 64
        assert outcome['opponent_program']['exit_code'] == 0
        assert len(FakeMirror.instances) == 1
        assert FakeMirror.instances[0].closed
        assert len(FakeMirror.instances[0].inputs) == 6
        assert identity['opponent_sha256'] == service.config['opponent_sha256']
    finally:
        service.close()


def test_illegal_mirror_action_fails_closed_without_random_takeover(tmp_path, monkeypatch):
    FakeMirror.instances = []
    FakeMirror.illegal = True
    service, _ = prepare(tmp_path, monkeypatch)
    try:
        controller = gt.create_run(service.root, phase='calibration', seat=0)
        controller = service.rotate_controller(controller['run_id'], source='program')
        assert call(service, controller, 'new_game')['ok']
        version = service.report(controller['run_id'])['version']
        assert not call(service, controller, 'act', version=version, action_index=0)['ok']
        report = service.report(controller['run_id'])
        assert report['status'] == 'infrastructure_error'
        assert report['outcomes'][0]['natural'] is False
        assert report['sources'] == {'program': 1}
        assert FakeMirror.instances[0].closed
    finally:
        service.close()


def test_mirror_initialization_rejects_unpinned_source(tmp_path, monkeypatch):
    manifest = {'manifest_sha256': 'pool', 'games': {'harmonies': {
        'config': gt.CONFIG, 'rules_version': '1', 'members': {}}}}
    monkeypatch.setattr(gt, 'verify_pool', lambda _: manifest)
    monkeypatch.setattr(pilot_run, 'validate_submission', lambda _: {'entry_mode': 'program'})
    monkeypatch.setattr(pilot_run, 'tree_hash', lambda _: 'b' * 64)
    source = tmp_path / 'source'
    source.mkdir()
    with pytest.raises(ValueError, match='hash or entry mode'):
        gt.initialize(tmp_path / 'gt', tmp_path / 'pool', opponent='mirror_p0',
                      mirror_source=source, mirror_sha256='a' * 64)
    assert not (tmp_path / 'gt').exists()
