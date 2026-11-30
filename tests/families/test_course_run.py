from collections import Counter
from contextlib import ExitStack, nullcontext
import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from boardbench.families import course_run, pilot_gt
from boardbench.families.course_gateway import MessagesGateway
from boardbench.families.course_run import (GAMES, MODELS, example_trace, freeze_submission,
                                           matchup_plan, previous_cases, public_rules, selected_cases)
from boardbench.families.evaluate import file_hash
from boardbench.families.pilot_gateway import Gateway, GatewayError


ROSTER = 'configs/v2/white_box_difficulty_v3.json'


def test_full_plan_has_balanced_independent_jobs():
    plan = matchup_plan()
    assert len(plan) == 1536
    assert sum(row['k'] for row in plan) == 2688
    cells = Counter((r['game'], r['model'], r['tier'], r['k'], r['seat']) for r in plan)
    assert set(cells.values()) == {4}
    assert all('seed' not in row and 'pair' not in row for row in plan)
    assert set(GAMES) == set(json.loads(Path(ROSTER).read_text())['games'])
    expanded = matchup_plan(GAMES, MODELS)
    assert len(expanded) == 13_824
    assert sum(row['k'] for row in expanded) == 24_192


def test_selected_cases_keeps_exact_pairs(tmp_path):
    cases = tmp_path/'cases.json'
    rows = [dict(game='jaipur',model='gpt-6-sol'), dict(game='targi',model='claude-opus-5')]
    cases.write_text(json.dumps(rows))
    assert selected_cases(GAMES, MODELS, cases) == (('jaipur','gpt-6-sol'), ('targi','claude-opus-5'))
    cases.write_text(json.dumps([*rows, rows[0]]))
    with pytest.raises(ValueError, match='Duplicate'):
        selected_cases(GAMES, MODELS, cases)


def test_longer_development_deadline_leaves_blind_consultation_unchanged(tmp_path, monkeypatch):
    servers = []

    def make_server(gateway, **options):
        servers.append(options)

    monkeypatch.setattr(course_run.pilot_gateway, 'make_server', make_server)
    monkeypatch.setattr(course_run, 'serving', nullcontext)
    with ExitStack() as stack:
        course_run.ModelService(stack, 'claude-opus-5', dict(
            base_url='https://invalid.example', api_key='test-only', model='claude-opus-5',
            reasoning_effort='medium', development_request_timeout_seconds=240), tmp_path, tmp_path)
    assert [server['request_timeout_seconds'] for server in servers] == [240, 120]
    assert servers[1]['consultation_only'] is True


@pytest.mark.parametrize('game', GAMES)
def test_examples_have_only_one_legal_seat(game):
    trace = example_trace(game)
    assert len(trace) == 6
    assert all(row['observation']['player'] == 0 for row in trace)
    assert all(row['observation']['current_player'] == 0 for row in trace)
    assert all(row['legal_actions'][row['action_index']] for row in trace)
    rules = public_rules(game, Path.cwd())
    assert rules.strip()
    assert 'Observed development regression:' not in rules


def test_course_freeze_omits_only_python_cache(tmp_path):
    submission = tmp_path/'submission'
    submission.mkdir()
    (submission/'main.py').write_text('print(1)\n')
    cache = submission/'__pycache__'
    cache.mkdir()
    (cache/'main.pyc').write_bytes(b'cached')
    frozen = freeze_submission(tmp_path/'case', submission)
    assert (cache/'main.pyc').read_bytes() == b'cached'
    assert not (frozen/'__pycache__').exists()
    assert (frozen/'main.py').read_bytes() == (submission/'main.py').read_bytes()
    (submission/'.codex').mkdir()
    with pytest.raises(ValueError, match='private state/cache'):
        freeze_submission(tmp_path/'other', submission)


def test_previous_cases_requires_the_full_matching_schedule(tmp_path):
    model = 'gpt-6.2-sol'
    schedule = matchup_plan(('clever', 'toy_battle'), (model,), repetitions=2)
    (tmp_path/'plan.json').write_text(json.dumps(dict(
        acceptance=False, opponent_roster_sha256=file_hash(Path(ROSTER)))))
    (tmp_path/'summary.json').write_text(json.dumps(dict(cases=[
        dict(game='clever', model=model, status='evaluated'),
        dict(game='toy_battle', model=model, status='invalid_submission')],
    )))
    for row in schedule:
        if row['game'] == 'clever':
            result = tmp_path/f'clever__{model}'/'test'/row['match']/'result.json'
            result.parent.mkdir(parents=True)
            result.write_text(json.dumps(dict(row, status='complete')))
    development = tmp_path/f'toy_battle__{model}'/'development'
    development.mkdir(parents=True)
    (development/'result.json').write_text(json.dumps(dict(
        compute={'cleanup_verified': True},
        submission_error='private state/cache directories cannot be submitted',
    )))
    carried, recovered = previous_cases(tmp_path, schedule, Path(ROSTER))
    assert len(carried['clever', model]) == 24
    assert recovered['toy_battle', model] == development/'work'/'submission'
    result.unlink()
    with pytest.raises(ValueError, match='complete schedule'):
        previous_cases(tmp_path, schedule, Path(ROSTER))


def request(service, credentials, method, request_id, **body):
    return service.request(credentials['token'], request_id, dict(
        method=method, generation=credentials['generation'], **body))


def test_course_caps_private_openings_and_hidden_result(tmp_path):
    root = tmp_path/'referee'
    pilot_gt.initialize_course(root,'toy_battle',ROSTER)
    service = pilot_gt.PilotService(root)
    try:
        with pytest.raises(ValueError,match='development schedule'):
            pilot_gt.create_run(root, budget={'max_gt_games': 4}, course_tier='weak')
        practice = pilot_gt.create_run(root,budget={'max_gt_games': 4},course_tier='strong')
        for index in range(4):
            opened = request(service,practice,'new_game',str(index)+'open')
            assert opened['ok'] and opened['games'] == index+1
            assert 'private_openings' not in opened and 'course_tier' not in opened
            assert request(service,practice,'abort',str(index)+'abort')['ok']
        assert request(service,practice,'new_game','excess')['error'] == 'game_limit'
        openings = service.report(practice['run_id'])['private_openings']
        assert [row['seat'] for row in openings] == [0,1,0,1]
        assert len({row['seed'] for row in openings}) == 4

        test = pilot_gt.create_run(root,phase='formal',course_tier='middle')
        status = request(service,test,'new_game','test-start')
        while status['status']=='active':
            version = status['version']
            status = request(service,test,'act',f'action-{version}',version=version,action_index=0)
            assert status['ok']
        assert status['outcomes'] == [{'status': 'complete'}]
        private = service.report(test['run_id'])
        assert private['outcomes'][0]['win_points'] in (0,.5,1)
        assert private['private_openings'][0]['seed'] >> 62 == 3
        history = request(service,test,'history','history',limit=256)['items']
        assert all(row['action'] is None for row in history if row['player'] != 0)
        assert history[-1]['observation'] is None
    finally:
        service.close()


@pytest.mark.parametrize('gateway_type',[Gateway,MessagesGateway])
@pytest.mark.parametrize('cap',[0,1,2,4])
def test_independent_consultations_settle_once(tmp_path, monkeypatch, gateway_type, cap):
    gate=gateway_type(tmp_path,dict(base_url='https://invalid.example',api_key='test-only',
                                  model='test',reasoning_effort='medium'))
    try:
        account=gate.create_account('match',dict(calls=cap,input_tokens=2000*cap,output_tokens=120*cap,
                                                max_input_tokens=2000,max_output_tokens=120))
        monkeypatch.setattr(gate,'count_upstream',lambda body:(200,'stub'))
        sent=[]
        def answer(body):
            sent.append(body)
            if gateway_type is Gateway:
                reply=dict(output_text='ok',usage=dict(input_tokens=200,output_tokens=5))
            else:
                reply=dict(content=[dict(type='text',text='ok')],
                           usage=dict(input_tokens=100,cache_read_input_tokens=100,output_tokens=5))
            return io.BytesIO(json.dumps(reply).encode())
        monkeypatch.setattr(gate,'open_upstream',answer)
        for index in range(cap):
            first=gate.consultation_result(account['token'],str(index),'prompt',20)
            assert first==(200,{'text':'ok'})
            assert gate.consultation_result(account['token'],str(index),'prompt',20)==first
            with pytest.raises(GatewayError,match='consultation_id_conflict'):
                gate.consultation_result(account['token'],str(index),'different',20)
        reject=gate.consultation_result(account['token'],'last','prompt',20)
        assert reject==(429,{'error':'calls'})
        assert len(sent)==cap
        status=gate.status('match')
        assert status['settled_requests']==cap
        assert status['usage']==dict(calls=cap,input_tokens=cap*200,output_tokens=cap*5)
    finally:
        gate.close()


def test_messages_stream_usage_adds_cached_input_once(tmp_path):
    gate=MessagesGateway(tmp_path,dict(base_url='https://invalid.example',api_key='test-only',
                                      model='test',reasoning_effort='medium'))
    try:
        current,ended=gate.event_usage({'type':'message_start','message':{'usage':{
            'input_tokens':100,'cache_read_input_tokens':50,'cache_creation_input_tokens':20,
            'output_tokens':1}}},None)
        assert not ended
        current,ended=gate.event_usage({'type':'message_delta','usage':{'output_tokens':17}},current)
        assert not ended
        result,ended=gate.event_usage({'type':'message_stop'},current)
        assert ended and result['input_tokens']==170 and result['output_tokens']==17
    finally:
        gate.close()


def test_messages_can_back_off_only_after_explicit_rate_rejection(tmp_path, monkeypatch):
    gate = MessagesGateway(tmp_path, dict(base_url='https://invalid.example', api_key='test-only',
                                          model='test', reasoning_effort='medium',
                                          generation_429_backoff_seconds=[1, 3]))
    sent, waited = [], []

    def send(body, operation):
        sent.append(operation)
        if len(sent) == 1:
            raise HTTPError('', 429, 'rate limit', {'Retry-After': '2'}, None)
        raise HTTPError('', 503, 'upstream error', {}, None)

    monkeypatch.setattr(gate, '_open_endpoint', send)
    monkeypatch.setattr('boardbench.families.pilot_gateway.time.sleep', waited.append)
    try:
        with pytest.raises(HTTPError) as error:
            gate.open_upstream({})
        assert error.value.code == 503
        assert sent == ['generate', 'generate']
        assert waited == [2]
    finally:
        gate.close()
