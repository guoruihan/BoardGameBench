"""Robust placement and settlement planner for the official Stone Age duel."""

from .planning_stone_delivery import Delivery
from .planning_stone_place import StoneRoundPlans


class StoneRoundDelivery:
    def __init__(self, cls, seat, seed, *, growth=False):
        if cls.game_id != 'stone_age':
            raise ValueError('StoneRoundDelivery requires a Stone Age engine')
        self.rounds = StoneRoundPlans(cls, seat, seed, growth=growth)
        self.delivery = Delivery()
        self.last = None

    def decide(self, env):
        if (obs := env.observe())['phase'] != 'place':
            actions=env.legal_actions()
            if len(actions)==1:
                self.last=None
                return actions[0]
            self.delivery.last=None
            move=self.delivery.decide(obs, actions)
            if move is not None:
                self.last=self.delivery.last
                return move
        action=self.rounds.decide(env)
        self.last=self.rounds.last
        return action
