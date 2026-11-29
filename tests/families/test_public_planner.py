import pytest

from boardbench.families.public_planner import PROFILES, PublicPlanner
from boardbench.families.public_world import sampled_world
from boardbench.families.registry import game_class


@pytest.mark.parametrize('game', sorted(PROFILES))
def test_planner_legal_and_does_not_step_live_world(game):
    cls = game_class(game)
    real = cls()
    real.reset(seed=7761)
    actor = real.current_player
    before = real.snapshot()
    policy = PublicPlanner(cls, actor, seed=94, width=2, rounds=1, decision_seconds=1.)
    assert policy.decide(real) in real.legal_actions(actor)
    assert real.snapshot() == before
    assert not policy.rejected_worlds


@pytest.mark.parametrize('game', ['calico', 'splendor', 'jaipur', 'toy_battle'])
def test_decision_uses_public_belief_instead_of_live_hidden_order(game):
    cls = game_class(game)
    real = cls()
    real.reset(seed=7762)
    actor = real.current_player
    replacement = sampled_world(real, actor, 389, verify=True)
    results = []
    for env in (real, replacement):
        policy = PublicPlanner(cls, actor, seed=123, width=2, rounds=1, decision_seconds=3.)
        results.append(policy.decide(env))
        assert policy.total_rounds == 1
    assert results[0] == results[1]
