from boardbench.families.planning_stone_rounds import StoneRoundDelivery
from boardbench.families.registry import game_class


def test_round_delivery_reaches_legal_terminal_without_live_state_mutation():
    cls = game_class('stone_age')
    env = cls()
    env.reset(176769996)
    policies = [StoneRoundDelivery(cls, seat, 563+seat) for seat in (0,1)]
    phases = set()
    for _ in range(1000):
        if env.outcome()['terminated']:
            break
        seat = env.current_player
        phases.add(env.observe(seat)['phase'])
        before = env.snapshot()
        choice = policies[seat].decide(env)
        assert env.snapshot() == before
        assert choice in env.legal_actions(seat)
        env.step(choice)
    assert env.outcome()['terminated']
    assert {'place','resolve','roll','feed'} <= phases
