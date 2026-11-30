"""Deterministic Patchwork turn search with a shared-market continuation value."""

from collections import defaultdict
from functools import lru_cache
import random
import time

from .games import patchwork as game
from .public_world import sampled_world
from .simulation import clone, step_legal, terminated

BORDER = game.LEFT | game.RIGHT | 511 | (511 << 72)


@lru_cache(maxsize=16384)
def packing(mask):
    empty = game.FULL ^ mask
    holes, small, flexible = 0,0,0
    pockets = empty
    while pockets:
        comp = pockets & -pockets
        while True:
            now = comp | (game.neighbors(comp)&pockets)
            if now == comp:
                break
            comp = now
        pockets ^= comp
        n = comp.bit_count()
        holes += n == 1
        small += n == 2
        flexible += n == 3
    best = max((mask&w).bit_count() for w in game.WINDOWS)
    corners = 0
    for vertical in (1,-1):
        shift = empty << 9 if vertical>0 else empty >> 9
        left_pairs = empty & ((empty & ~game.LEFT)>>1)
        left_shift = shift & ((shift & ~game.LEFT)>>1)
        corners += (left_pairs & left_shift).bit_count()
    return holes,small,flexible,best,corners//2


def board_value(mask, left, leather, bonus):
    holes,pairs,triples,best,squares = packing(mask)
    if not left:
        return 0.
    penalty = 1.6*max(0.,holes-.75*leather) + .65*pairs + .20*triples
    open_room = .45*min(1.,left/22)*min(1.,squares/6)
    bonus_value = 7.0*(best/49) ** 4 if bonus is None and best<49 else 0.
    return (open_room + bonus_value - penalty)* min(1.,left/6)


def ability(obs, seat):
    pos = obs['positions'][seat]
    left = game.END-pos
    future = sum(e>pos for e in game.INCOME)
    remaining_leather = sum(e>pos for e in obs['leather'])
    if obs['current_player'] == seat and obs['phase'] == 'leather':
        future += sum(e in game.INCOME for e in obs['pending_events'])
        remaining_leather += len(set(obs['pending_events']) & set(game.LEATHER))
    mask = int(obs['board_masks'][seat],16)
    buttons = obs['buttons'][seat]
    liquidity = .40*min(1.,left/15)*(min(8,buttons)+.25*min(6,max(0,buttons-8)))
    return (obs['score_breakdown'][seat]['total'] + obs['income'][seat]*future
            + 1.45*left + 1.3*remaining_leather + liquidity
            + board_value(mask,left,remaining_leather,obs['bonus_owner']))


@lru_cache(maxsize=65536)
def can_fit(mask, patch):
    return any(mask & placement == 0 for _,_,_,placement in game.PLACEMENTS[patch])


def seen_market(obs, patch=None):
    ring = list(obs['ring'])
    start = obs['neutral']
    if patch is not None:
        start = ring.index(patch)
        ring.pop(start)
    return tuple(ring[(start+i)%len(ring)] for i in range(min(3,len(ring))))


def reserve(market, mask, cash, left, payouts):
    """Value otherwise attainable next purchases that this layout preserves."""
    if not left:
        return 0.
    available = []
    for offset,patch in enumerate(market):
        rule = game.PATCHES[patch]
        if rule['cost'] > cash or not can_fit(mask,patch):
            continue
        gain = 2*len(rule['cells'])-rule['cost']+rule['income']*payouts
        gain /= max(1,min(rule['time'],left))
        available.append(max(0.,gain)*(1-.12*offset))
    available.sort(reverse=True)
    return sum(g * w for g,w in zip(available,(1.0,.37,.12)))


def groups(obs, actions, width):
    """At most a few different shape placements per live patch in the ring."""
    seat = obs['current_player']
    pos = obs['positions'][seat]
    cash = obs['buttons'][seat]
    income = obs['income'][seat]
    old_mask = int(obs['board_masks'][seat],16)
    legal_leather = obs['leather']
    by_patch = defaultdict(list)
    for action in actions:
        kind = action['type']
        patch = action.get('patch')
        new_mask = old_mask
        dt = change = gain_income = 0
        if kind=='advance':
            dt = min(obs['positions'][1-seat]+1,game.END)-pos
            change = dt
        elif kind=='buy':
            rule = game.PATCHES[patch]
            new_mask |= game.MASKS[patch,action['orientation'],action['x'],action['y']]
            dt = min(rule['time'],game.END-pos)
            change, gain_income = -rule['cost'],rule['income']
        elif kind=='leather':
            new_mask |= 1 << (9*action['y']+action['x'])
        end = pos+dt
        left = game.END-end
        crossings = sum(pos < e <= end for e in legal_leather)
        receives = sum(pos < e <= end for e in game.INCOME)
        later = sum(e>end for e in game.INCOME)
        now = cash+change + receives*(income+gain_income)
        future_leather = sum(e>end for e in legal_leather)
        windows = packing(new_mask)[3]
        bonus = 7*(obs['bonus_owner'] is None and windows==49)
        filled = new_mask^old_mask
        area = filled.bit_count()
        raw_points = area*2 + change + (receives+later)*gain_income + crossings*1.9
        # Track time translates to future opportunities and the chance to move
        # again before the opponent; cash has option value only before the end.
        ratio = raw_points / max(1,dt)
        cash_value = .26*min(now,10)*min(1.,left/9)
        contacts = .11*(filled & (BORDER | game.neighbors(old_mask))).bit_count() * min(1.,left/10)
        hold = .42*min(5,max(0,obs['positions'][1-seat]-end)) if kind=='buy' else 0.
        value = (.72*raw_points + 1.15*ratio - 1.02*dt + bonus + cash_value
                 + board_value(new_mask,left,future_leather,obs['bonus_owner']) + contacts + hold)
        # Prevent the advance alternative from scoring points twice through rate.
        if kind=='advance':
            value -= .93
        by_patch[(kind,patch)].append((value,action,new_mask,now,left,later))
    result = []
    for (_,patch), rows in by_patch.items():
        rows.sort(key=lambda row:-row[0])
        retained = []
        next_market = seen_market(obs,patch)
        for base,action,mask,now,left,later in rows[:max(7, width*3)]:
            kept = reserve(next_market, mask, now, left, later)
            retained.append((base+.75*kept,action,mask))
        retained.sort(key=lambda row:-row[0])
        distinct = []
        for row in retained:
            if any((row[2]^item[2]).bit_count()<=2 for item in distinct):
                continue
            distinct.append(row)
            if len(distinct)==width:
                break
        result.extend(distinct)
    return sorted(result,key=lambda row:-row[0])


def action_set(env, width=2):
    action = env.legal_actions()
    if len(action)==1:
        return [(0.,action[0],0)]
    return groups(env.observe(env.current_player),action,width)


def advance(env, action):
    found = env.legal_actions()
    step_legal(env,found,found.index(action))
    tiny = 1
    while not terminated(env) and env.observe(env.current_player)['phase']=='leather':
        options = action_set(env,1)
        legal = env.legal_actions()
        step_legal(env,legal,legal.index(options[0][1]))
        tiny += 1
    return tiny


@lru_cache(maxsize=4096)
def accessible(mask, ring, cash, left, payouts):
    if left<=1:
        return 0.
    candidates=[]
    for offset, patch_id in enumerate(ring[:9]):
        patch=game.PATCHES[patch_id]
        if not can_fit(mask,patch_id):
            continue
        gain=2*len(patch['cells'])-patch['cost']+payouts*patch['income']
        dt=min(left,patch['time'])
        scarcity=max(0,patch['cost']-cash)
        score=max(0.,gain-1.35*dt)/(1+.15*offset+.34*scarcity)
        candidates.append(score)
    candidates.sort(reverse=True)
    return sum(x*y for x,y in zip(candidates,(1.,.36,.17)))


class _TimedPlanner:
    def __init__(self, cls, seat, seed, variant, seconds=30., decision_seconds=.24):
        self.cls, self.seat, self.variant = cls, seat, variant
        self.rng = random.Random(seed)
        self.seconds, self.decision_seconds = seconds, decision_seconds
        self.spent = 0.
        self.searched = self.total_rounds = self.total_steps = self.rejected_worlds = 0

    def decide(self, env):
        if env.game_id != self.cls.game_id or env.current_player != self.seat:
            raise ValueError('Wrong player or game')
        start = time.process_time()
        deadline = start + min(self.decision_seconds, max(0., self.seconds - self.spent))
        actions = env.legal_actions(self.seat)
        if not actions:
            raise ValueError('No legal actions')
        move = actions[0] if len(actions) == 1 or start >= deadline else self.choose(env, actions, deadline)
        if move not in actions:
            raise ValueError('Planner generated illegal root action')
        self.spent += time.process_time() - start
        return move


class PatchworkMarketPlanner(_TimedPlanner):
    def __init__(self, cls, seat, seed):
        super().__init__(cls, seat, seed, 'cycle', seconds=36, decision_seconds=.30)

    def estimate(self, obs, seat):
        pos = obs['positions'][seat]
        left = game.END - pos
        board = int(obs['board_masks'][seat], 16)
        cash = obs['buttons'][seat]
        payouts = sum(event > pos for event in game.INCOME)
        ring = tuple(obs['ring'])
        start = obs['neutral']
        visible = ring[start:] + ring[:start]
        reserve = accessible(board, visible, cash, left, payouts)
        near = accessible(board, visible[:3], cash, left, payouts)
        leading = seat == obs['current_player']
        return ability(obs, seat) + .48 * reserve + (.49 if leading else .12) * near

    def score(self, env):
        if terminated(env):
            points = env.scores()
            return points[self.seat] - points[1-self.seat] + (
                130 if self.seat in env.outcome()['winners'] else -130)
        obs = env.observe(self.seat)
        return self.estimate(obs, self.seat) - self.estimate(obs, 1-self.seat)

    def follow(self, env, horizon, deadline, cautious=False):
        left = horizon
        while left and not terminated(env):
            if time.process_time() >= deadline:
                return None
            opts = action_set(env,1)
            actor = env.current_player
            if cautious and actor!=self.seat and left==horizon and len(opts)>1:
                # Branch a small deterministic response set on the first reply;
                # grouping allows a different patch rather than a reflection.
                options = []
                for _,move,_ in opts[:3]:
                    branch = clone(env)
                    self.total_steps += advance(branch,move)
                    value = self.follow(branch,left-1,deadline)
                    if value is None:
                        return None
                    options.append(value)
                return min(options)
            self.total_steps += advance(env,opts[0][1])
            left -= 1
        return self.score(env)

    def choose(self, env, actions, deadline):
        public = env.observe(self.seat)
        root = groups(public,actions,2)
        if len(root)<2 or time.process_time()>=deadline:
            return root[0][1]
        try:
            world = sampled_world(env,self.seat,0,verify=True)
        except ValueError:
            self.rejected_worlds += 1
            return root[0][1]
        best = root[0][1]
        options = root
        for horizon in (1,3):
            batches = []
            for prior,action,mask in options:
                if time.process_time() >= deadline:
                    break
                branch = clone(world)
                self.total_steps += advance(branch,action)
                out = self.follow(branch,horizon,deadline,cautious=horizon==3)
                if out is None:
                    break
                batches.append((out+.26*prior,prior,action,mask))
            if len(batches)!=len(options):
                break
            self.total_rounds += 1
            batches.sort(key=lambda row:-row[0])
            best = batches[0][2]
            options = [(prior,action,mask) for _,prior,action,mask in batches[:3]]
        self.searched += best != root[0][1]
        return best
