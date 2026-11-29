import pytest

from boardbench.families.play import make_policy
from boardbench.families.planning_targi_rounds import TargiPlans
from boardbench.families.registry import game_class


@pytest.mark.parametrize('game,profile', [
    ('clever', 'clever_combinations_v1'),
    ('century_spice_road', 'spice_routes_v1'),
    ('century_a_new_world', 'new_world_routes_v1'),
])
def test_specialized_public_policy_handles_legal_progress(game, profile):
    cls = game_class(game)
    env = cls()
    env.reset(640313)
    players = [make_policy(cls, dict(kind='specialized_planner', profile=profile), seat)
               for seat in (0, 1)]
    for _ in range(20):
        if env.outcome()['terminated']:
            break
        seat = env.current_player
        before = env.snapshot()
        legal = env.legal_actions(seat)
        action = players[seat].decide(env.observe(seat), legal)
        assert action in legal
        assert env.snapshot() == before
        env.step(action)


def test_specialized_profile_cannot_be_used_for_another_game():
    cls = game_class('jaipur')
    with pytest.raises(ValueError, match='Unsupported specialized planner'):
        make_policy(cls, dict(kind='specialized_planner', profile='spice_routes_v1'))


def test_targi_round_plan_keeps_the_live_state_unchanged():
    cls = game_class('targi')
    env = cls()
    env.reset(640314)
    players = [TargiPlans(cls, seat, 100+seat) for seat in (0, 1)]
    for _ in range(18):
        seat = env.current_player
        before = env.snapshot()
        action = players[seat].decide(env)
        assert action in env.legal_actions(seat)
        assert env.snapshot() == before
        env.step(action)
