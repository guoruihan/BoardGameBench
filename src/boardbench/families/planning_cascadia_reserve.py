"""Plan Cascadia drafts, preserve wildlife habitat, and bank nature tokens."""

from collections import Counter
from dataclasses import dataclass

from boardbench.families.games import cascadia as game


@dataclass(frozen=True)
class _Weights:
    habitat: float
    fauna: float
    frontier: float
    wildlife: float
    nature: float
    denial: float
    stock_value: float
    projects: float
    bear_prior: float


_WEIGHTS = _Weights(habitat=1.28, fauna=1., frontier=.32, wildlife=.8, nature=1.08,
                    denial=.24, stock_value=.50, projects=.7, bear_prior=.8)


class _Terrain:
    """Local exact corridor deltas, with a separate estimate of open extensions."""

    def __init__(self, board, opponent, left):
        self.edges = {(c['q'], c['r']): game.edges(c['tile'], c['rotation']) for c in board}
        self.fringe = {c: tuple(self.edges.get(n, (None,)*6)[(i+3)%6]
                                for i, n in enumerate(game.neighbors(c)))
                       for c in game.fringe(board)}
        self.opponent, self.left = opponent, left
        self.by_habitat, self.mains = {}, {}
        for habitat in game.HABITATS:
            remaining = {c for c, borders in self.edges.items() if habitat in borders}
            labels = {}
            groups = []
            while remaining:
                root = min(remaining)
                remaining.remove(root)
                group, queue, exits = [root], [root], set()
                while queue:
                    location = queue.pop()
                    for i, dst in enumerate(game.neighbors(location)):
                        if self.edges[location][i] != habitat:
                            continue
                        if dst not in self.edges:
                            exits.add(dst)
                        elif dst in remaining and self.edges[dst][(i+3)%6] == habitat:
                            remaining.remove(dst)
                            group.append(dst)
                            queue.append(dst)
                key = (len(group), frozenset(exits), root)
                groups.append(key)
                labels.update((c,key) for c in group)
            self.by_habitat[habitat] = labels
            self.mains[habitat] = sorted(groups,key=lambda v:(-v[0],-len(v[1]),v[2]))[:3]

    @staticmethod
    def exits(sites):
        return min(2.2, len(sites)**.64)

    def options(self, tile, w):
        rule = game.TILES[tile]
        rotations = list(dict.fromkeys(game.edges(tile, r) for r in range(1 if rule['keystone'] else 6)))
        orientation = {side: min(r for r in range(6) if game.edges(tile,r)==side) for side in rotations}
        for coord, incoming in self.fringe.items():
            ns = game.neighbors(coord)
            values = []
            for borders in rotations:
                total = 0.
                for habitat in set(borders):
                    labels = self.by_habitat[habitat]
                    groups = {labels[dst] for i,dst in enumerate(ns) if borders[i] == incoming[i] == habitat}
                    largest = self.mains[habitat]
                    prior, prior_exits, _ = largest[0] if largest else (0, frozenset(), None)
                    new_size = 1 + sum(g[0] for g in groups)
                    after = max(prior, new_size)
                    advantage = self.opponent[habitat]
                    bias = (int(after >= advantage) + int(after > advantage)
                            - int(prior >= advantage) - int(prior > advantage))
                    value = w.habitat * (after - prior)
                    value += bias * max(.18, 1. - .12 * (self.left-1))
                    if self.left>1:
                        can_grow = (({dst for i,dst in enumerate(ns) if borders[i]==habitat and incoming[i] is None}
                                     | {dst for g in groups for dst in g[1]}) - {coord})
                        reachable = max([self.exits(can_grow) if new_size == after else 0.]
                                        + [self.exits(old_exits-{coord}) for size,old_exits,src
                                           in largest if (size,old_exits,src) not in groups and size==after])
                        if prior:
                            value += w.frontier * (reachable-self.exits(prior_exits))
                        # A two-way connector can create two future main corridors.
                        value += .07 * len(groups)
                    total += value
                values.append((total, orientation[borders]))
            gain, rotation = max(values)
            yield coord, rotation, gain


class _Landscape:
    """One visible player board and the legal arena for both parts of a draft."""

    def __init__(self, obs, seat, w):
        self.obs, self.seat, self.w = obs, seat, w
        self.board = obs['boards'][seat]
        self.left = 20 - obs['turns'][seat]
        self.stock = obs['nature'][seat]
        self.terrain = _Terrain(self.board,obs['score_breakdown'][1-seat]['habitats'],self.left)
        self.board_lookup = {(c['q'],c['r']):c for c in self.board}
        self.wildlife = game.wildlife(self.board)
        self.scored = sum(game.animal_scores(self.wildlife))
        self.animals = {(q,r): a for q,r,a in self.wildlife}
        self.species = {a:{c for c,other in self.animals.items() if other==a} for a in game.ANIMALS}
        self.empty = {c:game.TILES[t['tile']] for c,t in self.board_lookup.items() if t['animal'] is None}
        self._tile_options,self._animal_scores,self._existing,self._plans = {},{},{},{}
        self.represented=Counter(c['animal'] for side in obs['boards'] for c in side if c['animal'])
        self.represented.update(a for a in obs['market_animals'] if a is not None)
        if obs['pending_animal'] is not None:
            self.represented[obs['pending_animal']] += 1
        self.open_keys = Counter(site['supported_animals'][0] for site in self.empty.values() if site['keystone'])

    def nature_option(self, stock=None):
        stock = self.stock if stock is None else stock
        limit = min(1.,max(0.,(self.left-1)/3))
        return 1 + limit * self.w.stock_value + self.w.nature*min(1., max(0.,(self.left-1)/7)) / (1+.42*stock)

    def wildlife_potential(self, coord, species):
        factor = min(1., (self.left-1)/5) * self.w.wildlife
        if not factor:
            return 0.
        adjacent = game.neighbors(coord)
        same = self.species[species]
        if species == 'bear':
            # An isolated bear prepares exactly one pair. Empty existing
            # support is easier to realize than a potential fringe tile.
            if same.intersection(adjacent):
                return 0.
            eligible = [n for n in adjacent if not same.intersection(game.neighbors(n))]
            sites = (1.0 if n in self.empty and species in self.empty[n]['supported_animals']
                     else .53 if n not in self.board_lookup else 0. for n in eligible)
            pairs = min(3, sum(len(g)==2 for g in game.components(same)))
            return max(sites, default=0.) * ((2.0, 3.05, 3.40, 3.40)[pairs] + self.w.bear_prior) * factor
        if species in ('elk','salmon'):
            openings = sum((n not in self.board_lookup
                            or (n in self.empty and species in self.empty[n]['supported_animals']))
                           for n in adjacent)
            connections = len(same.intersection(adjacent))
            return .12 * min(3, openings) * factor * (1 + (connections==1))
        if species == 'fox':
            varied = {self.animals[n] for n in adjacent if n in self.animals}
            return .16 * min(5-len(varied), sum(n not in self.animals for n in adjacent)) * factor
        return 0.

    def gain(self, coord, species):
        key = (coord, species)
        if key not in self._animal_scores:
            next_board = tuple(sorted(self.wildlife+((coord[0],coord[1],species),)))
            value = self.w.fauna * (sum(game.animal_scores(next_board))-self.scored)
            self._animal_scores[key] = value + self.wildlife_potential(coord,species)
        return self._animal_scores[key]

    def existing(self, species):
        if species not in self._existing:
            options = [(0.,None)]
            for coord, rule in self.empty.items():
                if species in rule['supported_animals']:
                    score = self.gain(coord, species) + rule['keystone']*self.nature_option()
                    options.append((score,coord))
            self._existing[species] = max(options,key=lambda x:(x[0], x[1] is not None))
        return self._existing[species]

    def option(self, tile, animal):
        key = tile, animal
        if key in self._plans:
            return self._plans[key]
        wildlife, loc = self.existing(animal) if animal is not None else (0., None)
        if tile is None:
            return wildlife, (() if animal is None else (self.animal_action(loc),))
        w, rule = self.w, game.TILES[tile]
        if tile not in self._tile_options:
            self._tile_options[tile] = tuple(self.terrain.options(tile, w))
        support = rule['supported_animals']
        direct = animal in support
        reserve = 0.
        if self.left > 1:
            scarcity = [sum(a in site['supported_animals'] for site in self.empty.values()) for a in support]
            reserve = min(1.,(self.left-1)/4) * (
                .19*sum(1/(n+1) for n in scarcity) + .42*rule['keystone']/(min(scarcity)+1))
            if rule['keystone'] and self.w.projects:
                species = support[0]
                share = max(0., (20-self.represented[species])/max(1,self.obs['bag_size']))
                reachable = 1 - (1-share)**min(7, self.left-1)
                reserve += self.w.projects*reachable/(1+self.open_keys[species])
        best = float('-inf'), ()
        for coord, rotation, terrain in self._tile_options[tile]:
            points, destination = wildlife+reserve, loc
            if direct:
                new_score = self.gain(coord, animal) + rule['keystone']*self.nature_option()
                if new_score >= points:
                    points,destination = new_score,coord
            total = terrain + points
            if total > best[0]:
                a = dict(type='place_tile',q=coord[0], r=coord[1], rotation=rotation)
                best = total, (a,) + (() if animal is None else (self.animal_action(destination),))
        self._plans[key] = best
        return best

    @staticmethod
    def animal_action(coord):
        if coord is None:
            return dict(type='discard_animal')
        return dict(type='place_animal',q=coord[0], r=coord[1])


class CascadiaReservePolicy:
    """Jointly commit a draft, habitat placement, and animal assignment."""

    def __init__(self):
        self.queue = ()

    def decide(self, obs, actions):
        seat = obs['current_player']
        if self.queue and obs['phase'] == 'place' and self.queue[0] in actions:
            action, *tail = self.queue
            self.queue = tuple(tail)
            return action
        self.queue = ()
        field = _Landscape(obs, seat, _WEIGHTS)
        if obs['phase'] == 'place':
            _, plans = field.option(obs['pending_tile'],obs['pending_animal'])
            self.queue = plans[1:]
            return plans[0]
        tiles, animals = obs['market_tiles'],obs['market_animals']
        if obs['phase'] == 'overpopulation':
            common = Counter(animals).most_common(1)[0][0]
            base = max(field.option(tile, a)[0] for tile, a in zip(tiles, animals))
            alternatives = [field.option(t, a)[0] for t,where in zip(tiles, animals) if where==common
                            for a in game.ANIMALS if a!=common]
            index = sorted(alternatives)[len(alternatives)//2]
            return dict(type='free_wipe' if index>base+.10 else 'keep')
        if _WEIGHTS.denial and obs['turns'][1-seat] < 20:
            opponent = _Landscape(obs, 1 - seat, _WEIGHTS)
            rival = [opponent.option(t, a)[0] for t, a in zip(tiles, animals)]
        else:
            rival = [0.] * 4
        best = -float('inf'), None, ()
        for action in actions:
            if action['type'] != 'select':
                continue
            i, j = action['tile_slot'], action['animal_slot']
            value, plan = field.option(tiles[i], animals[j])
            value -= action['nature'] * field.nature_option(max(0,field.stock-1))
            denial = max(rival) - max(x for k, x in enumerate(rival) if k not in (i, j))
            value += _WEIGHTS.denial*min(3.2,denial)
            if value > best[0]:
                best = value, action, plan
        _, selected, self.queue = best
        return selected
