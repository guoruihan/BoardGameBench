"""Clever: plan the printed bonus chain before comparing sampled dice."""
from collections import Counter
from functools import lru_cache
import random
import time

from .games import clever


# Clever. Compute direct printed bonuses by applying official sheet marks.
# Prefer progressing the cross tracks and turning actual extra dice into marks.
@lru_cache(maxsize=16384)
def _sheet_potential(yellow, blue, green, orange, purple, foxes, rerolls, extras, rounds, style):
    y = set(yellow)
    b = set(blue)
    scores = clever.color_scores(dict(yellow=yellow, blue=blue, green=green, orange=orange, purple=purple))
    partial = 0.0
    for col, score in enumerate(clever.DATA['yellow']['column_scores']):
        cells = tuple(range(col, 16, 4))
        missing = sum(cell not in y for cell in cells)
        if 0 < missing < 3:
            partial += score * (0.46 if missing == 1 else 0.19)
    near_rewards = 0.0
    for row in (tuple(v for v in row if v) for row in clever.BLUE):
        missing = sum(n not in b for n in row)
        if missing == 1:
            near_rewards += 1.7
        elif missing == 2 and len(row) > 2:
            near_rewards += .45
    blue_track = clever.DATA['blue']['score_by_cross_count']
    green_track = clever.DATA['green']['score_by_cross_count']
    green_future = min(11, green + min(rounds, 4))
    blue_future = min(11, len(blue) + min(rounds, 3))
    lift_green = max(0, green_track[green_future] - scores[2] - green_track[green_future-green])
    lift_blue = max(0, blue_track[blue_future] - scores[1] - blue_track[blue_future-len(blue)])
    floor = min(scores)
    optimistic_floor = min(scores[0] + partial, scores[1] + .56 * lift_blue,
                           scores[2] + .62 * lift_green, scores[3], scores[4])
    bank = 1.5 * min(rerolls, max(0, rounds)) + 4.8 * min(extras, max(1, rounds * 2))
    # A higher projected weakest color makes future foxes worth taking,
    # without pricing every fox as if a future score was already banked.
    fox = foxes * (.72 * floor + .28 * optimistic_floor) + .3 * floor
    if style == 'compound':
        track = .72 * lift_green + .64 * lift_blue
    else:
        track = .34 * lift_green + .30 * lift_blue
    invest = min(1., rounds / 2.0)
    return sum(scores) + fox + bank + track + invest * (partial + near_rewards)


def _sheet_value(sheet, round_no, style):
    return _sheet_potential(tuple(sheet['yellow']), tuple(sheet['blue']), sheet['green'],
                            tuple(sheet['orange']), tuple(sheet['purple']), sheet['foxes'],
                            sheet['rerolls'], sheet['extras'], 7-round_no, style)


def _mark(sheet, action):
    after = dict(sheet)
    for field in ('yellow', 'blue', 'orange', 'purple', 'claimed'):
        after[field] = list(sheet[field])
    unresolved = []
    for bonus in clever.apply_mark(after, action):
        if bonus == 'fox':
            after['foxes'] += 1
        elif bonus == 'reroll':
            after['rerolls'] += 1
        elif bonus == 'extra_die':
            after['extras'] += 1
        else:
            unresolved.append(bonus)
    return after, unresolved


def _compound_mark(sheet, action, round_no, style, pending=(), chain=2):
    after, rewards = _mark(sheet, action)
    open_rewards = list(pending) + rewards
    for _ in range(chain):
        choices = []
        for index, reward in enumerate(open_rewards):
            for mark in clever.bonus_options(after, reward):
                probe, extra = _mark(after, mark)
                score = _sheet_value(probe, round_no, style) + 3.2 * len(extra)
                choices.append((score, index, probe, extra))
        if not choices:
            break
        _, index, after, extra = max(choices, key=lambda row: row[0])
        open_rewards.pop(index)
        open_rewards.extend(extra)
    usable = sum(bool(clever.bonus_options(after, bonus)) for bonus in open_rewards)
    return after, _sheet_value(after, round_no, style) + 3.2 * usable


def _dice_marks(sheet, dice, dice_types):
    for die in dice_types:
        for color in (clever.COLORS[:5] if die == 'white' else (die,)):
            value = dice['blue'] + dice['white'] if color == 'blue' else dice[die]
            for mark in clever.mark_options(sheet, color, value):
                yield dict(die=die, **mark)


def _best_mark(sheet, round_no, style, dice, available):
    before = _sheet_value(sheet, round_no, style)
    best = 0.0
    for action in _dice_marks(sheet, dice, available):
        after, extra = _mark(sheet, action)
        value = _sheet_value(after, round_no, style) + 3.6 * len(extra)
        best = max(best, value - before)
    return best


class CleverCombinations:
    def __init__(self, seed, *, seconds=24., decision_seconds=.14):
        self.rng = random.Random(seed)
        self.seconds, self.decision_seconds = seconds, decision_seconds
        self.variant = "reply"
        self.stats = Counter()
        self.spent = 0.

    def decide(self, obs, actions):
        if not actions:
            raise ValueError("No legal Clever actions")
        started = time.process_time()
        deadline = started + min(self.decision_seconds, max(0., self.seconds-self.spent))
        if len(actions) == 1 or started >= deadline:
            choice = actions[0]
        else:
            choice = self.choose(obs, actions, deadline)
        self.spent += time.process_time() - started
        return choice

    def choose(self, obs, actions, deadline):
        style = 'compound'
        us, them = obs['sheets'][obs['player']], obs['sheets'][1-obs['player']]
        round_no, dice, phase = obs['round'], obs['dice'], obs['phase']
        total = _sheet_value(us, round_no, style)
        options = []
        for action in actions:
            kind = action['type']
            pending = list(obs['bonuses'])
            if 'color' not in action:
                if kind == 'reroll':
                    after = dict(us, rerolls=us['rerolls']-1)
                    options.append((action, after, _sheet_value(after, round_no, style)-total,
                                    list(obs['available'])))
                else:
                    options.append((action, us, 0.0, []))
                continue
            if kind == 'bonus':
                pending.pop(action['index'])
            after, score = _compound_mark(us, action, round_no, style, pending)
            score -= total
            if kind == 'extra':
                score -= 4.8
                if round_no == 6 and (phase == 'passive_extra' and obs['turn_in_round'] == 1):
                    # Banked extra dice expire at the very end of the game.
                    score += 4.8
            left = []
            if kind == 'select' and phase == 'active':
                face = dice[action['die']]
                left = [d for d in obs['available'] if d != action['die'] and dice[d] >= face]
                remaining = 2 - obs['selections']
                score -= 2.8 * max(0, remaining - len(left))
                if self.variant == 'reply':
                    gifted = list(obs['platter']) + [d for d in obs['available'] if dice[d] < face]
                    if gifted:
                        score -= .22 * _best_mark(them, round_no, style, dice, gifted)
                if not remaining:
                    left = []
            options.append((action, after, score, left))
        options.sort(key=lambda item: -item[2])
        best = options[0][0]
        if phase != 'active' or self.variant == 'greedy':
            return best
        # Complete paired batches. Each candidate receives the same sampled
        # faces by color, and a timed-out batch cannot favor an early candidate.
        first = options[:6]
        reroll = next((item for item in options if item[0]['type']=='reroll'), None)
        if reroll and reroll not in first:
            first.append(reroll)
        scores = [0.] * len(first)
        batches = 0
        for _ in range(18):
            if time.process_time() >= deadline:
                break
            scenario = {color:self.rng.randint(1, 6) for color in clever.COLORS}
            values = []
            for action, after, score, left in first:
                if time.process_time() >= deadline:
                    break
                if not left:
                    values.append(score)
                    continue
                sampled = dict(dice)
                sampled.update({color:scenario[color] for color in left})
                # Reroll is a substitute for this selection. Choosing a mark
                # receives this continuation only for a surviving next window.
                weight = 1.0 if action['type'] == 'reroll' else .66
                values.append(score + weight * _best_mark(after, round_no, style, sampled, left))
            if len(values) != len(first):
                break
            batches += 1
            scores = [total + value for total, value in zip(scores, values)]
        self.stats['complete_roll_batches'] += batches
        if batches:
            best = first[max(range(len(first)), key=lambda i:scores[i])][0]
        return best
