"""Public-information landmark race policy for classic Machi Koro."""

from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import log1p

from boardbench.families.games.machi_koro import CARDS, LANDMARKS
from boardbench.families.planning_engines import _DICE, _machi_income_profile, _machi_payoff, _machi_roll


_CARD_NAMES = tuple(CARDS)
_LANDMARK_NAMES = tuple(LANDMARKS)
_LANDMARK_COSTS = tuple(LANDMARKS[name]["cost"] for name in _LANDMARK_NAMES)
_ALL_LANDMARKS = (1 << len(_LANDMARK_NAMES)) - 1


def _counts(player):
    return tuple(player["cards"][name] for name in _CARD_NAMES)


def _mask(player):
    return sum(1 << i for i, name in enumerate(_LANDMARK_NAMES) if player["landmarks"][name])


def _missing(player):
    return [(name, cost) for name, cost in zip(_LANDMARK_NAMES, _LANDMARK_COSTS)
            if not player["landmarks"][name]]


def _player(cards, coins, mask):
    return dict(cards=dict(zip(_CARD_NAMES, cards)), coins=coins,
                landmarks={name: bool(mask & (1 << i)) for i, name in enumerate(_LANDMARK_NAMES)})


def _tables(players):
    return [_machi_income_profile(_counts(player), player["landmarks"]["shopping_mall"])
            for player in players]


def _relative_income(pay):
    return pay[0] - .86 * pay[1]


def _payout_distribution(players, tables, seat, dice, allow_reroll=True):
    raw = defaultdict(float)
    for total, mass in _DICE[dice]:
        raw[_machi_payoff(players, tables, seat, total)] += mass
    if not allow_reroll or not players[seat]["landmarks"]["radio_tower"]:
        return tuple(raw.items())
    threshold = sum(_relative_income(gain) * mass for gain, mass in raw.items())
    accepted = {gain: mass for gain, mass in raw.items() if _relative_income(gain) >= threshold}
    retry = max(0., 1. - sum(accepted.values()))
    compact = defaultdict(float, accepted)
    for gain, mass in raw.items():
        compact[gain] += retry * mass
    return tuple(compact.items())


def _income_policy(players, tables, seat):
    player = players[seat]
    dice = max(range(1, 2 + player["landmarks"]["train_station"]),
               key=lambda n: _relative_income(_machi_roll(players, tables, seat, n)))
    return _payout_distribution(players, tables, seat, dice)


@lru_cache(maxsize=50000)
def _cycle_moments(cards, rival, mask, rival_mask, bank, rival_bank):
    players = (_player(cards, bank, mask), _player(rival, rival_bank, rival_mask))
    tables = _tables(players)
    estimates = []
    for seat, player in enumerate(players):
        options = []
        for dice in range(1, 2 + player["landmarks"]["train_station"]):
            payouts = _payout_distribution(players, tables, seat, dice)
            average = tuple(sum(gain[i] * prob for gain, prob in payouts) for i in (0, 1))
            if dice == 2 and player["landmarks"]["amusement_park"]:
                average = (average[0] * 1.20, average[1] * 1.20)
            second_moment = sum(prob * max(0., gain[0])**2 for gain, prob in payouts)
            options.append((average, second_moment))
        estimates.append(max(options, key=lambda option: option[0][0] - .77 * option[0][1]))
    active, passive = estimates
    return max(.35, active[0][0] + passive[0][1]), active[1]


@lru_cache(maxsize=80000)
def _eta(cards, rival, mask, rival_mask, bank, rival_bank):
    """Approximate own turns to finish on a fixed pair of establishment layouts."""
    if mask == _ALL_LANDMARKS:
        return 0.
    funds = min(25, max(2, bank))
    rate, second_moment = _cycle_moments(cards, rival, mask, rival_mask, funds, rival_bank)
    threshold_adjustment = max(0., .5 * (second_moment / max(rate, .5) - rate))
    options = []
    for i, bill in enumerate(_LANDMARK_COSTS):
        bit = 1 << i
        if mask & bit:
            continue
        gap = max(0., bill - bank)
        wait = max(1., (gap + .55 * threshold_adjustment * (gap > 0)) / rate)
        # Even a landmark already funded today costs one future construction
        # opportunity, during which the dice can add money for later landmarks.
        surplus = max(0, int(round(bank + wait * rate - bill)))
        options.append(wait + _eta(cards, rival, mask | bit, rival_mask,
                                   min(52, surplus), rival_bank))
    return min(options)


def _estimate(players, seat):
    own, rival = players[seat], players[1-seat]
    return _eta(_counts(own), _counts(rival), _mask(own), _mask(rival),
                min(52, own["coins"]), min(16, rival["coins"]))


def _post_build(player, action):
    kind = action["type"]
    if kind == "buy":
        name = action["card"]
        return dict(player, cards=dict(player["cards"], **{name: player["cards"][name] + 1}),
                    coins=player["coins"] - CARDS[name]["cost"])
    if kind == "landmark":
        name = action["landmark"]
        return dict(player, landmarks=dict(player["landmarks"], **{name: True}),
                    coins=player["coins"] - LANDMARKS[name]["cost"])
    return player


def _construction_scores(players, seat, actions):
    own = players[seat]
    missing = _missing(own)
    due = sum(cost for _, cost in missing)
    current = _estimate(players, seat)
    scores = []
    for action in actions:
        kind = action["type"]
        if kind == "landmark" and len(missing) == 1:
            scores.append(1000.)
            continue
        if kind == "buy" and own["coins"] >= due:
            scores.append(-99.)
            continue
        after = list(players)
        after[seat] = _post_build(own, action)
        expected = _estimate(after, seat)
        enemy = _estimate(after, 1-seat)
        score = -12. * log1p(expected / 3.) + .35 * 12. * log1p(enemy / 3.)
        if kind == "buy":
            score -= .1 + 1.15 * (current < 6.)
        elif kind == "landmark":
            score += .40
        scores.append(score)
    return scores


def _after_pay(players, seat, payout):
    return tuple(dict(player, coins=max(0, int(player["coins"] + payout[int(i != seat)])))
                 for i, player in enumerate(players))


def _active_win_chance(players, seat):
    missing = _missing(players[seat])
    if not missing:
        return 1.
    if len(missing) != 1:
        return 0.
    price = missing[0][1]
    cash = players[seat]["coins"]
    return sum(mass for pay, mass in _income_policy(players, _tables(players), seat)
               if cash + pay[0] >= price)


def _next_cycle_win_chance(players, seat):
    missing = _missing(players[seat])
    if not missing:
        return 1.
    if len(missing) != 1:
        return 0.
    price = missing[0][1]
    tables = _tables(players)
    other = 1 - seat
    chance = 0.
    for pay, mass in _income_policy(players, tables, other):
        amended = _after_pay(players, other, pay)
        bank = amended[seat]["coins"]
        for own_pay, own_mass in _income_policy(amended, tables, seat):
            chance += mass * own_mass * (bank + own_pay[0] >= price)
    return chance


def _build_options(players, missing):
    own, opponent = players
    for name, cost in missing:
        if own["coins"] >= cost:
            changed = dict(own, coins=own["coins"] - cost,
                           landmarks=dict(own["landmarks"], **{name: True}))
            yield changed, opponent


@lru_cache(maxsize=8192)
def _deadline(layout, extra):
    (left, left_mask, left_bank), (right, right_mask, right_bank) = layout
    own, opponent = _player(left, left_bank, left_mask), _player(right, right_bank, right_mask)
    players = own, opponent
    needs = _missing(own)
    if not needs or len(needs) == 1 and left_bank >= needs[0][1]:
        return 1.
    if extra:
        best = _active_win_chance(players, 0)
        if len(needs) == 2:
            for amended in _build_options(players, needs):
                best = max(best, _active_win_chance(amended, 0))
        return .94 * best
    fail = _active_win_chance(players, 1)
    future = _next_cycle_win_chance(players, 0)
    if len(needs) == 2:
        for amended in _build_options(players, needs):
            future = max(future, _next_cycle_win_chance(amended, 0))
    return -.90 * fail + .35 * future * (1. - fail)


def _outcome_score(players, seat, pay, extra):
    amended = _after_pay(players, seat, pay)
    layout = tuple((_counts(player), _mask(player), player["coins"]) for player in amended)
    if seat:
        layout = layout[::-1]
    return _deadline(layout, extra) + .09 * (pay[0] - .8 * pay[1])


@lru_cache(maxsize=6)
def _dice_events(n, amusement):
    results = defaultdict(float)
    for roll in product(range(1, 7), repeat=n):
        extra = bool(amusement and n == 2 and roll[0] == roll[1])
        results[sum(roll), extra] += 1. / (6 ** n)
    return tuple(results.items())


def _dice_scores(observation, players, seat, actions):
    tables = _tables(players)
    late = max(_mask(player).bit_count() for player in players) >= 3
    tower_live = observation["phase"] == "roll"
    own = players[seat]
    missing = _missing(own)
    scores = []
    for action in actions:
        if action["type"] == "keep":
            dice = observation["dice"]
            pay = _machi_payoff(players, tables, seat, sum(dice))
            if len(missing) == 1 and own["coins"] + pay[0] >= missing[0][1]:
                # The construction immediately ends the game. More income
                # after a reroll cannot improve on a certain win.
                return [float(candidate["type"] == "keep") for candidate in actions]
            extra = bool(own["landmarks"]["amusement_park"] and len(dice) == 2 and dice[0] == dice[1])
            score = _outcome_score(players, seat, pay, extra) if late else pay[0] - .88 * pay[1]
        else:
            n = action.get("dice", len(observation["dice"]))
            if late:
                atoms = []
                for (total, extra), mass in _dice_events(n, own["landmarks"]["amusement_park"]):
                    pay = _machi_payoff(players, tables, seat, total)
                    atoms.append((_outcome_score(players, seat, pay, extra), mass))
                mean = sum(value * mass for value, mass in atoms)
                score = (sum(max(value, mean) * mass for value, mass in atoms)
                         if tower_live and own["landmarks"]["radio_tower"] else mean)
            else:
                earnings = _machi_roll(players, tables, seat, n, can_reroll=tower_live)
                score = earnings[0] - .88 * earnings[1]
        scores.append(score)
    return scores


@lru_cache(maxsize=32768)
def _trade_income(cards, rival, mask, rival_mask, bank, rival_bank):
    players = (_player(cards, bank, mask), _player(rival, rival_bank, rival_mask))
    tables = _tables(players)
    active, other = [max((_machi_roll(players, tables, seat, n)
                         for n in range(1, 2 + p["landmarks"]["train_station"])),
                         key=lambda pay: pay[0] - .7 * pay[1]) for seat, p in enumerate(players)]
    return active[0] + other[1]


@lru_cache(maxsize=16384)
def _trade_turns(cards, rival, mask, rival_mask, cash, rival_cash):
    if mask == _ALL_LANDMARKS:
        return 0.
    income = max(.42, _trade_income(cards, rival, mask, rival_mask, min(16, max(2, cash)), rival_cash))
    choices = []
    for i, cost in enumerate(_LANDMARK_COSTS):
        bit = 1 << i
        if mask & bit:
            continue
        wait = max(1., max(0, cost - cash) / income)
        surplus = cash - cost if cash >= cost else min(5, int(.35 * income))
        choices.append(wait + _trade_turns(cards, rival, mask | bit, rival_mask, surplus, rival_cash))
    return min(choices)


def _trade_quality(players, seat):
    p, q = players[seat], players[1-seat]
    turns = _trade_turns(_counts(p), _counts(q), _mask(p), _mask(q), p["coins"], min(16, q["coins"]))
    return -12. * log1p(turns / 3.)


def _purple_scores(players, seat, actions):
    scores = []
    for action in actions:
        if action["type"] == "purple":
            scores.append(.3 if action["card"] == "tv_station" else .18)
        elif action["give"] is None:
            scores.append(0.)
        else:
            changed = [dict(p, cards=dict(p["cards"])) for p in players]
            give, take = action["give"], action["take"]
            changed[seat]["cards"][give] -= 1
            changed[seat]["cards"][take] += 1
            changed[1-seat]["cards"][give] += 1
            changed[1-seat]["cards"][take] -= 1
            before = _trade_quality(players, seat) - .85 * _trade_quality(players, 1-seat)
            after = _trade_quality(changed, seat) - .85 * _trade_quality(changed, 1-seat)
            scores.append(after - before)
    return scores


class MachiKoroRacePolicy:
    """Choose legal actions from public layout, dice and coin information."""

    def decide(self, observation, legal_actions):
        if not legal_actions:
            raise ValueError("Machi Koro race policy requires a legal action")
        if len(legal_actions) == 1:
            return legal_actions[0]
        seat, phase = observation["player"], observation["phase"]
        players = observation["players"]
        if phase == "construction":
            scores = _construction_scores(players, seat, legal_actions)
        elif phase in ("roll", "reroll"):
            scores = _dice_scores(observation, players, seat, legal_actions)
        elif phase == "purple":
            scores = _purple_scores(players, seat, legal_actions)
        else:
            raise ValueError(f"Unknown Machi Koro phase: {phase}")
        return legal_actions[max(range(len(legal_actions)), key=scores.__getitem__)]
