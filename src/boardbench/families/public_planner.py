"""Game-specific planning in bounded observation-consistent sampled worlds."""
from collections import defaultdict
from importlib import import_module
import json
import math
import random
import time

from .century_new_world_policy import public_turn_fingerprint
from .play import action_features
from .public_world import sampled_world
from .simulation import clone, step_legal, terminated
from .targi_policy import trader_acyclic_actions

GROUPS = {
    'spatial': dict(calico=4, cascadia=8, patchwork=4),
    'economy': dict(century_spice_road=4, century_a_new_world=5, stone_age=9, targi=9),
    'engines': dict(splendor=5, gizmos=7, machi_koro=8, dominion=9),
    'tactical': dict(el_dorado=9, toy_battle=4, jaipur=5, clever=9),
}
PROFILES = {game: (group, depth) for group, games in GROUPS.items() for game, depth in games.items()}
SCALES = dict(calico=12, cascadia=12, patchwork=12, jaipur=18,
              stone_age=16, clever=20, el_dorado=8, toy_battle=5)


def action_key(action):
    return json.dumps(action, sort_keys=True, separators=(',', ':'))


def action_group(action):
    for name in ('card', 'tile', 'patch', 'piece', 'pawn', 'belt', 'slot', 'good', 'target'):
        if name in action:
            return action['type'], str(action[name])
    return action['type'], ''


class PublicPlanner:
    """Trusted planner with shared samples, public continuation, and no learned weights."""

    def __init__(self, cls, seat, seed, *, seconds=24., decision_seconds=.14, width=6, rounds=3):
        if cls.game_id not in PROFILES or seat not in (0, 1):
            raise ValueError('Unsupported planner game or seat')
        if not all(math.isfinite(x) and x > 0 for x in (seconds, decision_seconds)):
            raise ValueError('Invalid planner allowance')
        if type(width) is not int or width < 2 or type(rounds) is not int or rounds < 1:
            raise ValueError('Invalid planner width or rounds')
        self.cls, self.game, self.seat = cls, cls.game_id, seat
        group, self.depth = PROFILES[self.game]
        self.profile = import_module('.planning_' + group, __package__)
        self.rng = random.Random(seed)
        self.seconds, self.decision_seconds = seconds, decision_seconds
        self.width, self.rounds = width, rounds
        self.spent = 0.
        self.total_rounds = self.total_steps = self.searched = self.rejected_worlds = 0
        self.visits = defaultdict(dict)

    def allowed(self, obs, actions, visits):
        if self.game == 'targi':
            return trader_acyclic_actions(obs, actions), None
        if self.game == 'century_a_new_world' and obs['phase'] == 'turn':
            counts = visits[public_turn_fingerprint(obs)]
            least = min(counts.get(action_key(a), 0) for a in actions)
            return [a for a in actions if counts.get(action_key(a), 0) == least], counts
        return actions, None

    def rank(self, obs, actions):
        if len(actions) == 1:
            return [(actions[0], 0.)]
        rows = action_features(self.cls, obs, actions)
        scores = [sum(v*w for v, w in zip(row, self.cls.default_weights))
                  + self.profile.action_bias(self.game, obs, action)
                  for action, row in zip(actions, rows)]
        if not all(math.isfinite(x) for x in scores):
            raise ValueError('Nonfinite public planner prior')
        return sorted(zip(actions, scores), key=lambda x: -x[1])

    def roots(self, ranked):
        roots = list(ranked[:min(3, self.width)])
        families = {action_group(a) for a, _ in roots}
        for row in ranked[len(roots):]:
            if len(roots) == self.width:
                break
            group = action_group(row[0])
            if group not in families:
                roots.append(row)
                families.add(group)
        for row in ranked:
            if len(roots) == self.width:
                break
            if row not in roots:
                roots.append(row)
        return roots

    def leaf(self, branch):
        if terminated(branch):
            winners = branch.outcome()['winners']
            return 0. if len(winners) != 1 else (1.25 if self.seat in winners else -1.25)
        view = branch.observe(self.seat)
        me = self.profile.value(self.game, view, self.seat)
        them = self.profile.value(self.game, view, 1 - self.seat)
        if not all(math.isfinite(x) for x in (me, them)):
            raise ValueError('Nonfinite public planner value')
        return math.tanh((me - .85 * them) / SCALES.get(self.game, 10.))

    def branch(self, world, first, root_actions, deadline):
        branch = clone(world)
        step_legal(branch, root_actions, root_actions.index(first))
        visits = defaultdict(dict)
        steps = 1
        while steps < self.depth and not terminated(branch):
            if time.process_time() >= deadline:
                return None, steps
            actor = branch.current_player
            actions = branch.legal_actions(actor)
            if not actions:
                return None, steps
            obs = branch.observe(actor)
            allowed, counts = self.allowed(obs, actions, visits)
            choice = self.rank(obs, allowed)[0][0]
            if counts is not None:
                key = action_key(choice)
                counts[key] = counts.get(key, 0) + 1
            step_legal(branch, actions, actions.index(choice))
            steps += 1
        return self.leaf(branch), steps

    def decide(self, env):
        if env.current_player != self.seat or env.game_id != self.game:
            raise ValueError('Planner called with the wrong game or actor')
        began = time.process_time()
        deadline = began + min(self.decision_seconds, max(0., self.seconds - self.spent))
        obs = env.observe(self.seat)
        actions = env.legal_actions(self.seat)
        if not actions:
            raise ValueError('Planner was called without a legal move')
        allowed, counts = self.allowed(obs, actions, self.visits)
        choice, completed, steps = allowed[0], 0, 0
        if time.process_time() < deadline:
            roots = self.roots(self.rank(obs, allowed))
            choice = roots[0][0]
            sums = [0.] * len(roots)
            for _ in range(self.rounds):
                if len(roots) < 2 or time.process_time() >= deadline:
                    break
                try:
                    world = sampled_world(env, self.seat, self.rng.getrandbits(63), verify=True)
                except ValueError:
                    self.rejected_worlds += 1
                    break
                root_actions = world.legal_actions(self.seat)
                values = []
                for action, _ in roots:
                    if time.process_time() >= deadline:
                        break
                    value, work = self.branch(world, action, root_actions, deadline)
                    steps += work
                    if value is None:
                        break
                    values.append(value)
                if len(values) != len(roots):
                    break
                completed += 1
                sums = [a + b for a, b in zip(sums, values)]
            if completed:
                high, low = roots[0][1], min(score for _, score in roots)
                span = max(1., high - low)
                best = max(range(len(roots)), key=lambda i:
                           sums[i] / completed + .12 * (roots[i][1] - high) / span)
                choice = roots[best][0]
        if counts is not None:
            key = action_key(choice)
            counts[key] = counts.get(key, 0) + 1
        elapsed = time.process_time() - began
        self.spent += elapsed
        self.total_rounds += completed
        self.total_steps += steps
        self.searched += bool(completed)
        return choice
