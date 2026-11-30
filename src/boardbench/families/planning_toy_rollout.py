"""Standalone version of the Toy Battle eight-step rollout candidate."""

from collections import Counter
from functools import lru_cache
import math
import random
import time

from boardbench.families.games import toy_battle
from boardbench.families.public_world import sampled_world
from boardbench.families.simulation import clone,step_legal,terminated


class Metered:
    def __init__(self, cls, seat, seed, variant, seconds=24.0, decision_seconds=.14):
        self.cls, self.game, self.seat, self.variant = cls, cls.game_id, seat, variant
        self.rng = random.Random(seed)
        self.seconds, self.decision_seconds = seconds, decision_seconds
        self.spent = 0.0
        self.stats = Counter()

    def decide(self, env):
        assert env.current_player == self.seat and env.game_id == self.game
        started = time.process_time()
        deadline = started + min(self.decision_seconds, max(0.0, self.seconds - self.spent))
        obs, actions = env.observe(self.seat), env.legal_actions(self.seat)
        self.stats['decisions'] += 1
        if len(actions) == 1 or started >= deadline:
            action = actions[0]
        else:
            action = self.choose(env, obs, actions, deadline)
        self.spent += time.process_time() - started
        return action


def _toy_snapshot(obs, seat):
    board = obs['board']
    missing = []
    for i, region in enumerate(toy_battle.REGIONS):
        if obs['claimed'][i] is not None:
            continue
        nodes = {n for n in region['boundary'] if not board[n] or board[n][-1]['owner'] != seat}
        missing.append((nodes, region['medals']))
    return board, missing


def _claim_gain(action, board, missing, seat):
    kind = action['type']
    if kind not in ('place','remove'):
        return 0
    node = action['node']
    if kind == 'remove' and (len(board[node]) < 2 or board[node][-2]['owner'] != seat):
        return 0
    return sum(points for remaining, points in missing if remaining == {node})


def _win_actions(obs, actions, seat):
    board, missing = _toy_snapshot(obs, seat)
    medals = obs['medals'][seat]
    target = toy_battle.DATA['medal_targets'][seat]
    return [action for action in actions if (
        action['type']=='place' and action['node']==toy_battle.HQ[1-seat]
        or medals + _claim_gain(action, board, missing, seat) >= target
    )]


_NODE_INDEX = {node:index for index,node in enumerate(toy_battle.NODES)}


_NODE_BIT = {node:1 << index for node,index in _NODE_INDEX.items()}


_NEIGHBOUR_BITS = tuple(sum(_NODE_BIT[n] for n in toy_battle.ADJ[node]) for node in toy_battle.NODES)


_HQ_BITS = tuple(_NODE_BIT[n] for n in toy_battle.HQ)


_REGION_BITS = tuple(sum(_NODE_BIT[n] for n in r['boundary']) for r in toy_battle.REGIONS)


_REGION_POINTS = tuple(r['medals'] for r in toy_battle.REGIONS)


@lru_cache(maxsize=32768)
def _adjacent(mask):
    adjacent = 0
    while mask:
        bit = mask & -mask
        adjacent |= _NEIGHBOUR_BITS[bit.bit_length()-1]
        mask ^= bit
    return adjacent


@lru_cache(maxsize=32768)
def _connected(mask, seat):
    connected = _HQ_BITS[seat]
    while True:
        updated = connected | (_adjacent(connected) & mask)
        if updated == connected:
            return connected
        connected = updated


@lru_cache(maxsize=32768)
def _hq_steps(mask, seat):
    region = _connected(mask,seat)
    target = _HQ_BITS[1-seat]
    steps = 0
    while not region & target:
        expanded = region | _adjacent(region)
        steps += 1
        while True:
            advanced = expanded | (_adjacent(expanded)&mask)
            if advanced == expanded:
                break
            expanded = advanced
        region = expanded
    return steps


def _control(board):
    masks = [0,0]
    for node,stack in board.items():
        if stack:
            masks[stack[-1]['owner']] |= _NODE_BIT[node]
    return masks


@lru_cache(maxsize=32768)
def _region_value(mask, other, alive):
    total = 0.
    for index,region in enumerate(_REGION_BITS):
        if not alive & (1<<index):
            continue
        remaining = (region & ~mask).bit_count()
        contests = (region & other).bit_count()
        if remaining < region.bit_count():
            total += _REGION_POINTS[index] * (1.6/(1+remaining+0.55*contests))
    return total


def _race_toy_value(obs, seat):
    masks = _control(obs['board'])
    own, enemy = masks[seat], masks[1-seat]
    active = sum(1 << i for i,p in enumerate(obs['claimed']) if p is None)
    own_medals, enemy_medals = obs['medals'][seat], obs['medals'][1-seat]
    remaining = obs['hand_sizes'][seat]-obs['hand_sizes'][1-seat]
    return (1.5*(own_medals-enemy_medals)
            + _region_value(own,enemy,active)-_region_value(enemy,own,active)
            + .58*(_hq_steps(enemy,1-seat)-_hq_steps(own,seat))
            + .30*remaining)


def _toy_rank(obs, actions, seat, style='mixed'):
    board = obs['board']
    masks = _control(board)
    own, enemy = masks[seat], masks[1-seat]
    alive = sum(1 << i for i,p in enumerate(obs['claimed']) if p is None)
    shell = _connected(own,seat)
    enemy_shell = _connected(enemy,1-seat)
    enemy_front = _adjacent(enemy_shell)
    hand = obs['hand_sizes'][seat]
    reserve = obs['reserve_sizes'][seat]
    medals = obs['medals'][seat]
    medal_limit = toy_battle.DATA['medal_targets'][seat]
    points = _region_value(own,enemy,alive)
    denies = _region_value(enemy,own,alive)
    distance = _hq_steps(own,seat)
    enemy_distance = _hq_steps(enemy,1-seat)
    scored = []
    for action in actions:
        kind = action['type']
        if kind == 'draw':
            score = min(2,reserve,8-hand)*(1.42 if hand<=2 else .75 if hand<=4 else .12)-.55
        elif kind == 'use_effect':
            score = 2.45
        elif kind == 'skip':
            score = -1.4
        else:
            node = action['node']
            bit = _NODE_BIT[node]
            stack = board[node]
            projected, opposing = own,enemy
            if kind == 'place':
                if bit == _HQ_BITS[1-seat]:
                    scored.append((action,120.))
                    continue
                troop = action['troop']
                projected |= bit
                opposing &= ~bit
            else:
                troop = None
                opposing &= ~bit
                if len(stack) >= 2:
                    if stack[-2]['owner'] == seat:
                        projected |= bit
                    else:
                        opposing |= bit
            gained = sum(value for i,(region,value) in enumerate(zip(_REGION_BITS,_REGION_POINTS))
                         if (alive & (1<<i)) and (projected & region)==region)
            if medals+gained>=medal_limit:
                scored.append((action,110.+gained))
                continue
            own_side = _connected(projected,seat)
            rival_side = _connected(opposing,1-seat)
            score = 8.8*gained
            score += (3.5 if style=='medal' else 2.3)*(_region_value(projected,opposing,alive)-points)
            score += 1.8*(denies-_region_value(opposing,projected,alive))
            score += (3.2 if style=='rush' else 1.35)*(distance-_hq_steps(projected,seat))
            score += 1.5*(_hq_steps(opposing,1-seat)-enemy_distance)
            score += .29*(own_side.bit_count()-shell.bit_count())
            score += .35*(enemy_shell.bit_count()-rival_side.bit_count())
            if kind=='place':
                score += 1.1*bool(enemy & bit)-.75*bool(own & bit)
                if troop in (1,6) and reserve and hand<7:
                    score += min(reserve,2 if troop==1 else 1)*(.98 if hand<=3 else .55)
                if troop==2 and hand>1:
                    score += 1.55
                if troop==3 and _NEIGHBOUR_BITS[_NODE_INDEX[node]] & enemy:
                    score += 1.2
                if troop==5 and obs['hand_sizes'][1-seat]:
                    score += .8
                if troop in (0,4,7) and not (enemy_front & bit or enemy & bit):
                    score -= .36
                if enemy_front & bit:
                    score += .12*troop
            else:
                score += .35
        scored.append((action,score))
    return sorted(scored,key=lambda item:-item[1])


def _family_roots(obs, legal, seat, ranked):
    roots, seen = [], set()
    for move, score in ranked:
        key = move['type'], move.get('node')
        if move['type'] == 'place':
            key += (move['troop'] in (2, 3),)
        if key not in seen:
            roots.append((move, score))
            seen.add(key)
        if len(roots) == 5:
            break
    for style in ('medal', 'rush'):
        candidate = _toy_rank(obs, legal, seat, style)[0]
        if len(roots) < 7 and not any(move == candidate[0] for move, _ in roots):
            roots.append(candidate)
    draw = next((row for row in ranked if row[0]['type'] == 'draw'), None)
    if draw and draw not in roots:
        roots.append(draw)
    return roots


def _linked_win(env, legal, seat, deadline):
    """Check deterministic effects that can end the game before a reply."""
    forcing = [move for move in legal if move['type'] == 'place' and move['troop'] in (2, 3)]
    if not forcing:
        return None
    world = sampled_world(env, seat, 0, verify=True)
    actions = world.legal_actions(seat)
    for move in forcing:
        branch = clone(world)
        step_legal(branch, actions, actions.index(move))
        if not terminated(branch) and branch.current_player == seat:
            remaining = branch.legal_actions(seat)
            for final in _win_actions(branch._observe(seat), remaining, seat):
                finished = clone(branch)
                step_legal(finished, remaining, remaining.index(final))
                if terminated(finished) and seat in finished.outcome()['winners']:
                    return move
        if time.process_time() >= deadline:
            break
    return None


class ToyWholeGame(Metered):
    """Common sampled worlds with complete-game or eight-decision comparisons."""

    def choose(self,env,obs,legal,deadline):
        best = _win_actions(obs,legal,self.seat)
        if best:
            return best[0]
        families = self.variant == 'family8'
        if families:
            forcing = _linked_win(env, legal, self.seat, deadline)
            if forcing is not None:
                return forcing
        greedy = _toy_rank(obs,legal,self.seat)
        if self.variant == 'mask':
            return greedy[0][0]
        if families:
            roots = _family_roots(obs, legal, self.seat, greedy)
        else:
            roots = greedy[:4]
            for mode in ('medal','rush'):
                proposed = _toy_rank(obs,legal,self.seat,mode)[0]
                if not any(a == proposed[0] for a,_ in roots):
                    roots.append(proposed)
            draw = next((pair for pair in greedy if pair[0]['type']=='draw'),None)
            if draw and draw not in roots:
                roots.append(draw)
        sums = [0.]*len(roots)
        trials = 0
        for _ in range(18):
            if time.process_time() >= deadline:
                break
            world = sampled_world(env,self.seat,self.rng.getrandbits(63),verify=True)
            actions = world.legal_actions(self.seat)
            values = []
            for action,prior in roots:
                branch = clone(world)
                step_legal(branch,actions,actions.index(action))
                steps = 1
                while not terminated(branch):
                    if time.process_time() >= deadline or steps >= 120:
                        break
                    if self.variant in ('mask8', 'family8') and steps>=8:
                        break
                    actor = branch.current_player
                    moves = branch.legal_actions(actor)
                    view = branch._observe(actor)
                    style = ('mixed','rush','medal')[trials%3] if actor != self.seat else 'mixed'
                    choice = _toy_rank(view,moves,actor,style)[0][0]
                    step_legal(branch,moves,moves.index(choice))
                    steps += 1
                if time.process_time()>=deadline:
                    break
                self.stats['simulated'] += steps
                if terminated(branch):
                    value = (1.12 if self.seat in branch.outcome()['winners'] else -1.12)
                elif self.variant in ('mask8', 'family8'):
                    value = math.tanh(_race_toy_value(branch._observe(self.seat),self.seat)/5.5)
                else:
                    break
                best_prior = greedy[0][1] if families else max(rank for _,rank in roots)
                values.append(value-.011*min(10.,max(0.,best_prior-prior)))
            if len(values)!=len(roots):
                break
            sums = [a+b for a,b in zip(sums,values)]
            trials += 1
        self.stats['paired_batches'] += trials
        return roots[max(range(len(roots)),key=lambda i:sums[i])][0] if trials else greedy[0][0]


def make_toy_battle_policy(cls, seat, seed, *, seconds=24.0, decision_seconds=0.14, families=False):
    """Construct the screened bitmask rollout, not a learned model."""
    if cls.game_id != 'toy_battle':
        raise ValueError('Toy Battle policy requires the corresponding fixed environment')
    return ToyWholeGame(cls, seat, seed, 'family8' if families else 'mask8', seconds=seconds,
                        decision_seconds=decision_seconds)
