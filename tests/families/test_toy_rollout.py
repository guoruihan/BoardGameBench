from boardbench.families.planning_toy_rollout import make_toy_battle_policy
from boardbench.families.registry import game_class


def test_toy_rollout_reaches_terminal_without_mutating_live_engine():
    cls = game_class('toy_battle')
    env = cls()
    env.reset(176759900)
    bots = [make_toy_battle_policy(cls, seat, 441+seat) for seat in (0,1)]
    for _ in range(400):
        if env.outcome()['terminated']:
            break
        seat = env.current_player
        before = env.snapshot()
        action = bots[seat].decide(env)
        assert env.snapshot() == before
        assert action in env.legal_actions(seat)
        env.step(action)
    assert env.outcome()['terminated']
