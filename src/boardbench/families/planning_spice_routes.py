"""Known-market contract/conversion planning for Century: Spice Road."""
from dataclasses import dataclass, replace
from functools import lru_cache
from time import process_time

from boardbench.families.games.century_spice_road import (
    MERCHANTS, ORDERS, after_play, bounded_vectors, play_actions,
)
from boardbench.families.planning_economy import _merchant_options

WEIGHTS = (0.72, 1.31, 1.91, 2.45)
TIERS = (1., 1.45, 2.05, 2.65)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


@dataclass(frozen=True)
class Route:
    cubes: tuple
    ready: tuple
    used: tuple
    acquired: tuple = ()
    claimed: tuple = ()
    gold: int = 0
    silver: int = 0
    points: float = 0.


class SpicePlans:
    """Replan each turn. No knowledge of deck order or rival's future action."""

    def __init__(self, cls=None, seat=None, seed=None, width=12, horizon=5, seconds=.13, race=True, short=False):
        self.width = width
        self.horizon = 2 if short else horizon
        self.seconds = seconds
        self.race = race
        self.last = {}

    def decide(self, obs, actions):
        if len(actions) == 1:
            return actions[0]
        if not actions:
            raise ValueError('No legal Spice Road actions')
        seat = obs['player']
        root = Route(tuple(obs['resources'][seat]), tuple(sorted(obs['hand'])),
                     tuple(sorted(obs['played'][seat])), gold=obs['gold'], silver=obs['silver'])
        merchant = []
        for row in obs['merchant_market']:
            merchant.append((row['card'], tuple(row['resources'])))
        market = tuple(obs['order_market'])
        rival = obs['resources'][1 - seat]
        threat = {card: sum(max(0, n - x) * w for n, x, w in zip(ORDERS[card]['cost'], rival, TIERS))
                  for card in market}
        end = obs['final_round']
        need = 6 - obs['claimed_counts'][seat]
        deadline = process_time() + self.seconds

        @lru_cache(maxsize=12000)
        def evaluate(node):
            n = len(node.claimed)
            terminal = end or n >= need
            if terminal:
                return node.points + sum(node.cubes[1:])
            inventory = _dot(node.cubes, WEIGHTS)
            best = 0.
            for i, card in enumerate(c for c in market if c not in node.claimed):
                spec = ORDERS[card]
                dist = sum(max(0, k - x) * w for k, x, w in zip(spec['cost'], node.cubes, TIERS))
                coin = 3 if i == 0 and node.gold else 1 if node.silver and i == bool(node.gold) else 0
                rating = .58 * (spec['points'] + coin) / (1.65 + dist)
                if self.race and threat[card] <= .1:
                    rating *= .72
                best = max(best, rating)
            engine = _merchant_options(tuple(sorted(node.ready + node.used)))
            tempo = min(6, need - n, 7 - obs['claimed_counts'][1 - seat])
            asset = max(0., min(1., tempo / 4.0))
            return node.points + asset * (.90 * inventory + best + 1.05 * engine
                                          + .19 * min(4, len(node.ready))) + (1-asset)*sum(node.cubes[1:])

        def fit(cubes):
            excess = sum(cubes) - 10
            if excess <= 0:
                return [cubes]
            options = [tuple(n-x for n,x in zip(cubes, d)) for d in bounded_vectors(cubes, excess)]
            # Prefer high-tier cubes plus good visible order matches.
            def quality(r):
                miss = min((sum(max(0, a-b)*w for a,b,w in zip(ORDERS[c]['cost'],r,TIERS))
                            for c in market), default=0.)
                return _dot(r, WEIGHTS) - .42*miss
            return sorted(options, key=quality, reverse=True)[:2]

        def advance(node, action, step):
            typ = action['type']
            card = action.get('card')
            out = node
            if typ == 'rest':
                if not node.used:
                    return ()
                out = replace(node, ready=tuple(sorted(node.ready + node.used)), used=())
            elif typ == 'play':
                out = replace(node, ready=tuple(c for c in node.ready if c != card),
                              used=tuple(sorted(node.used + (card,))),
                              cubes=tuple(after_play(node.cubes, action)))
            elif typ == 'discard':
                out = replace(node, cubes=tuple(n-x for n,x in zip(node.cubes, action['resources'])))
            elif typ == 'acquire':
                # Paid cubes are specified in lane order; only the player's
                # final inventory matters inside this fixed-market forecast.
                cubes = list(node.cubes)
                for color in action['payment']:
                    cubes[color] -= 1
                bonus = next(gain for cid, gain in merchant if cid == card)
                out = replace(node, cubes=tuple(n+x for n,x in zip(cubes, bonus)),
                              ready=tuple(sorted(node.ready + (card,))),
                              acquired=node.acquired + (card,))
            elif typ == 'claim':
                slot = tuple(c for c in market if c not in node.claimed).index(card)
                spec = ORDERS[card]
                gold = int(slot == 0 and node.gold > 0)
                silver = int(slot == int(bool(node.gold)) and node.silver > 0)
                delay = step - 1
                discount = 0.
                if self.race and delay:
                    # Open lucrative contracts get riskier when the opponent
                    # can claim or reach them before the projected purchase.
                    discount = min(6., .65 * delay + 3.0/(1. + threat[card]))
                out = replace(node, claimed=node.claimed + (card,), gold=node.gold-gold,
                              silver=node.silver-silver, points=node.points+spec['points']+3*gold+silver-discount,
                              cubes=tuple(x-n for x,n in zip(node.cubes,spec['cost'])))
            return tuple(replace(out, cubes=r) for r in fit(out.cubes))

        def expand(node):
            for card in node.ready:
                yield from play_actions(card, node.cubes)
            if node.used:
                yield {'type': 'rest'}
            for card in market:
                if card not in node.claimed and all(a >= b for a,b in zip(node.cubes, ORDERS[card]['cost'])):
                    yield {'type':'claim', 'card':card}
            # A plan can propose acquiring a merchant, but cannot know the
            # newly drawn replacement or collect hypothetical rival payments.
            if len(node.acquired) >= 2 or len(node.claimed) >= need - 1:
                return
            active = [(c,r) for c,r in merchant if c not in node.acquired]
            for i, (card, _) in enumerate(active[:4]):
                if i > sum(node.cubes):
                    continue
                options = sorted(bounded_vectors(node.cubes, i), key=lambda p: _dot(p, WEIGHTS))[:3]
                for vec in options:
                    yield {'type':'acquire', 'card':card,
                           'payment':[color for color,n in enumerate(vec) for _ in range(n)]}

        seen_payments = set()
        initial = {}
        # Equivalent acquire payments are collapsed without losing a legal
        # representative. Their external subsidies are not simulated.
        for a in actions:
            if a['type'] == 'acquire':
                key = (a['card'], tuple(sorted(a['payment'])))
                if key in seen_payments:
                    continue
                seen_payments.add(key)
            for state in advance(root, a, 1):
                initial.setdefault(state, a)
        if not initial:
            return actions[0]
        beam = sorted(initial.items(), key=lambda x: evaluate(x[0]), reverse=True)[:self.width]
        best = beam[0][1]
        steps = 1
        expanded = len(initial)
        # Track the best root supported by a complete same-depth frontier.
        for step in range(2, 2 if end else self.horizon+1):
            next_states = {}
            hit_deadline = False
            for node, first in beam:
                if process_time() >= deadline:
                    hit_deadline = True
                    break
                if len(node.claimed) >= need:
                    next_states.setdefault(node, first)
                    continue
                for a in expand(node):
                    for moved in advance(node, a, step):
                        next_states.setdefault(moved, first)
            if hit_deadline or not next_states:
                break
            beam = sorted(next_states.items(), key=lambda x: evaluate(x[0]), reverse=True)[:self.width]
            best = beam[0][1]
            steps = step
            expanded += len(next_states)
        self.last = {'horizon':steps, 'expanded':expanded}
        return best
