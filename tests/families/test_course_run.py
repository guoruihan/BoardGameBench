from collections import Counter
import io
import json

import pytest

from boardbench.families import pilot_gt
from boardbench.families.course_gateway import MessagesGateway
from boardbench.families.course_run import GAMES, matchup_plan, example_trace
from boardbench.families.pilot_gateway import Gateway, GatewayError


ROSTER = 'configs/v2/white_box_difficulty_v3.json'


def test_full_plan_has_balanced_independent_jobs():
    plan = matchup_plan()
    assert len(plan) == 1536
    assert sum(row['k'] for row in plan) == 2688
    cells = Counter((r['game'], r['model'], r['tier'], r['k'], r['seat']) for r in plan)
    assert set(cells.values()) == {4}
    assert all('seed' not in row and 'pair' not in row for row in plan)


@pytest.mark.parametrize('game', GAMES)
def test_examples_have_only_one_legal_seat(game):
    trace = example_trace(game)
    assert len(trace) == 6
    assert all(row['observation']['player'] == 0 for row in trace)
    assert all(row['observation']['current_player'] == 0 for row in trace)
    assert all(row['legal_actions'][row['action_index']] for row in trace)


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
