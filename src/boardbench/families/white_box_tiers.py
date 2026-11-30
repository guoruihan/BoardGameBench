"""Evaluator-side white-box references for V2 duel difficulty panels."""

import json
from pathlib import Path

from .base import FEATURE_DIM
from .joint_pool import load_opponent, verify_pool
from .play import action_features, make_policy, policy_seed
from .planning_stone_rounds import StoneRoundDelivery
from .planning_targi_rounds import TargiPlans
from .planning_toy_rollout import make_toy_battle_policy
from .public_planner import PublicPlanner, action_key
from .registry import game_class

_SPECIALIZED = {
    'century_a_new_world': 'new_world_routes_v1',
    'century_spice_road': 'spice_routes_v1',
    'clever': 'clever_combinations_v1',
}
_TRUSTED = {
    'stone_age': StoneRoundDelivery,
    'targi': TargiPlans,
    'toy_battle': make_toy_battle_policy,
}
_RANK_WEIGHTS = {
    'rank': (1,),
    'dominion_rank92': (92, 6, 2),
    'mild': (86, 10, 3, 1),
    'near': (76, 18, 5, 1),
    'soft': (65, 22, 9, 4),
    'downshift': (33, 24, 17, 12, 8, 6),
    'wide': (24, 19, 15, 12, 10, 8, 7, 5),
}
_FEATURE_WEIGHTS = {
    'muted': _RANK_WEIGHTS['soft'],
    'cheap': _RANK_WEIGHTS['downshift'],
}


class _ImmediatePolicy(PublicPlanner):
    """Use the public ranking and progress guards without simulating worlds."""

    def __init__(self, cls, seat, seed, candidate):
        super().__init__(cls, seat, seed)
        self.candidate = candidate

    def decide(self, env):
        if env.current_player != self.seat or env.game_id != self.game:
            raise ValueError('Planner called with the wrong game or actor')
        obs = env.observe(self.seat)
        allowed, counts = self.allowed(obs, env.legal_actions(self.seat), self.visits)
        if len(allowed) == 1:
            choice = allowed[0]
        elif self.candidate in _FEATURE_WEIGHTS:
            features = action_features(self.cls, obs, allowed)
            weights = self.cls.default_weights
            scores = [sum(value * weight for value, weight in zip(row, weights))
                      for row in features]
            ranked = sorted(zip(allowed, scores), key=lambda row: -row[1])
            choice = self._select(ranked, _FEATURE_WEIGHTS[self.candidate])
        else:
            choice = self._select(self.rank(obs, allowed), _RANK_WEIGHTS[self.candidate])
        if counts is not None:
            key = action_key(choice)
            counts[key] = counts.get(key, 0) + 1
        return choice

    def _select(self, ranked, weights):
        candidates = [action for action, _ in ranked[:len(weights)]]
        if len(candidates) == 1:
            return candidates[0]
        return self.rng.choices(candidates, weights=weights[:len(candidates)], k=1)[0]


def make_calibration_policy(game, candidate, seat, seed, pool=None, manifest=None):
    """Return a trusted callable for one game and seat, using the environment seed."""
    cls = game_class(game)
    if seat not in (0, 1):
        raise ValueError('Difficulty calibration requires seat 0 or 1')
    if game == 'harmonies':
        raise ValueError('Harmonies requires the separate frozen P0 runner')
    if candidate == 'legacy' or candidate.startswith('pool:'):
        if pool is None or manifest is None:
            raise ValueError('Frozen legacy policies require the pool and verified manifest')
        name = 'legacy' if candidate == 'legacy' else candidate.removeprefix('pool:')
        policy = load_opponent(pool, game, name, seat, seed, manifest)
        if manifest['games'][game]['members'][name]['spec']['kind'] == 'terminal_search':
            return policy.decide
    elif candidate == 'strong' and game in _SPECIALIZED:
        spec = {'kind': 'specialized_planner', 'profile': _SPECIALIZED[game]}
        policy = make_policy(cls, spec, policy_seed(seed, seat))
    elif candidate == 'strong' and game in _TRUSTED:
        return _TRUSTED[game](cls, seat, policy_seed(seed, seat)).decide
    elif candidate in ('machi_race_v1', 'calico_sequence_v1', 'el_dorado_turn_v1',
                       'jaipur_trade_v1', 'cascadia_reserve_v1', 'dominion_threshold_v1'):
        policy = make_policy(cls, {'kind': 'specialized_planner', 'profile': candidate},
                             policy_seed(seed, seat))
    elif (game, candidate) == ('el_dorado', 'el_dorado_distance_v1'):
        from .planning_el_dorado_trek import ElDoradoTrek
        policy = ElDoradoTrek(distance_profile=True)
    elif (game, candidate) == ('el_dorado', 'el_dorado_greedy_v1'):
        weights = [1.0] + [0.0] * (FEATURE_DIM - 1)
        policy = make_policy(cls, {'kind': 'heuristic', 'weights': weights}, policy_seed(seed, seat))
    elif (game, candidate) == ('stone_age', 'stone_growth_v1'):
        return StoneRoundDelivery(cls, seat, policy_seed(seed, seat), growth=True).decide
    elif (game, candidate) == ('patchwork', 'patchwork_market_v1'):
        from .planning_patchwork_market import PatchworkMarketPlanner
        return PatchworkMarketPlanner(cls, seat, policy_seed(seed, seat)).decide
    elif (game, candidate) == ('splendor', 'splendor_turns_v1'):
        from .planning_splendor_turns import SplendorTurnPlanner
        return SplendorTurnPlanner(cls, seat, policy_seed(seed, seat)).decide
    elif (game, candidate) == ('gizmos', 'gizmos_turns_v1'):
        from .planning_gizmos_turns import GizmosTurnPolicy
        return GizmosTurnPolicy(seat, policy_seed(seed, seat)).decide
    elif (game, candidate) == ('toy_battle', 'toy_battle_families_v1'):
        return make_toy_battle_policy(cls, seat, policy_seed(seed, seat),
                                      decision_seconds=.20, families=True).decide
    elif candidate in ('strong', 'base'):
        return PublicPlanner(cls, seat, policy_seed(seed, seat)).decide
    elif candidate == 'light':
        planner = PublicPlanner(cls, seat, policy_seed(seed, seat),
                                decision_seconds=.06, width=3, rounds=1)
        planner.depth = min(3, planner.depth)
        return planner.decide
    elif candidate in _RANK_WEIGHTS or candidate in _FEATURE_WEIGHTS:
        return _ImmediatePolicy(cls, seat, policy_seed(seed, seat), candidate).decide
    else:
        raise ValueError(f'Unknown difficulty calibration candidate: {candidate}')
    return lambda env: policy.decide(env.observe(seat), env.legal_actions(seat))


class WhiteBoxDifficulty:
    """Load a frozen roster and create one opponent per evaluator seat and game."""

    def __init__(self, roster, *, pool=None, harmonies=None):
        spec = json.loads(Path(roster).read_text())
        if spec['format'] != 'boardbench_white_box_difficulty_v1':
            raise ValueError('Unsupported white-box difficulty roster')
        self.games = spec['games']
        self.pool = pool
        self.manifest = verify_pool(pool) if pool is not None else None
        if self.manifest is not None and self.manifest['manifest_sha256'] != spec['pool_sha256']:
            raise ValueError('Frozen comparison pool does not match the roster')
        self.harmonies = harmonies

    def make_policy(self, game, tier, seat, seed):
        entry = self.games[game]
        cls = game_class(game)
        if (entry['config'], entry['rules_version']) != (cls.config_id, cls.rules_version):
            raise ValueError(f'Game configuration changed since calibration: {game}')
        candidate = entry['tiers'][tier]
        if game == 'harmonies':
            if self.harmonies is None:
                raise ValueError('Harmonies tiers require frozen local planner artifacts')
            return self.harmonies.make_policy(candidate, seat)
        return make_calibration_policy(game, candidate, seat, seed, self.pool, self.manifest)
