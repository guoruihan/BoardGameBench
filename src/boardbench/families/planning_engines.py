"""Public state estimates and move preferences for four engine-building games."""
from collections import Counter
from functools import lru_cache
from math import comb

from .games.dominion import CARDS as DOMINION
from .games.gizmos import CARDS as GIZMOS
from .games.machi_koro import CARDS as MACHI
from .games.machi_koro import LANDMARKS, income
from .games.splendor import CARDS as SPLENDOR
from .games.splendor import NOBLES


def _market_cards(obs):
    return [card for row in obs["market"] for card in row]


def _splendor_gap(card, discounts, tokens):
    return max(0, sum(max(0, cost - credit - held)
                      for cost, credit, held in zip(SPLENDOR[card]["cost"], discounts, tokens)) - tokens[5])


def _splendor_value(obs, seat):
    score = obs["scores"][seat]
    if obs["terminated"]:
        return float(score)
    discounts, tokens = obs["bonuses"][seat], obs["tokens"][seat]
    horizon = max(.1, min(1., (15 - max(obs["scores"])) / 9))
    # Credits pay over several future turns, but marginal coverage declines.
    engine = sum(sum(1 / (1 + .26 * n) for n in range(b)) for b in discounts)
    nobles = []
    for noble in obs["nobles"]:
        required = NOBLES[noble]["required"]
        missing = sum(max(0, n - b) for n, b in zip(required, discounts))
        rival = sum(max(0, n - b) for n, b in zip(required, obs["bonuses"][1-seat]))
        nobles.append(2.25 / (1 + missing) ** 1.35 * (1. if missing <= rival else .57))
    reserve = obs["reserved"] if obs["player"] == seat else obs["revealed_reserved"][seat]
    options = []
    for card in _market_cards(obs) + reserve:
        data = SPLENDOR[card]
        payoff = data["points"] + horizon * (1.25 + .3 / (1 + discounts[data["bonus"]]))
        access = (1.06 if card in reserve else 1.) * payoff / (1.4 + _splendor_gap(card, discounts, tokens))
        options.append(access)
    options.sort(reverse=True)
    tempo = sum(weight * price for weight, price in zip((1., .32, .14), options))
    return score + .88 * horizon * engine + max(nobles, default=0.) + tempo + .11 * sum(tokens[:5]) + .27 * tokens[5]


def _splendor_bias(obs, action):
    seat = obs["player"]
    kind = action["type"]
    if kind not in ("buy", "reserve") or "card" not in action:
        return 0.
    card = action["card"]
    points = SPLENDOR[card]["points"]
    discounts, tokens = obs["bonuses"][seat], obs["tokens"][seat]
    if kind == "reserve":
        own_gap = _splendor_gap(card, discounts, tokens)
        other_gap = _splendor_gap(card, obs["bonuses"][1-seat], obs["tokens"][1-seat])
        # A visible scoring bottleneck can justify spending a whole turn on it.
        pressure = .35 * points if own_gap <= 2 and other_gap == 0 else 0.
        return pressure - (.25 if own_gap > 3 else 0.)
    if obs["scores"][seat] + points >= 15:
        return 2.5
    color = SPLENDOR[card]["bonus"]
    targets = [c for row in obs["market"][1:] for c in row] + obs["reserved"]
    reach = sum(.14 / (1 + SPLENDOR[target]["cost"][color] - discounts[color])
                for target in targets if SPLENDOR[target]["cost"][color] > discounts[color])
    return min(.9, reach) + (.2 * points if max(obs["scores"]) >= 9 else 0.)


_EFFECT_YIELD = {
    "pick": .52, "random": .39, "vp": 1., "file": .13,
    "research": .55, "free_build": 1.1,
}


def _gizmos_engine(obs, seat):
    cards = [GIZMOS[c] for c in obs["built"][seat]]
    limits = obs["limits"][seat]
    triggers = [c for c in cards if c["kind"] == "trigger"]
    # Pick effects increase the chances of firing compatible triggers.
    sources = sum(c["amount"] for c in triggers if c["effect"] == "pick")
    frequencies = {
        "pick": min(.95, .62 + .047 * sources), "build": .37 + .034 * len(cards),
        "file": 0. if limits["no_file"] else min(.36, .12 + .05 * limits["file"]),
    }
    total = 0.
    for card in triggers:
        frequency = frequencies[card["trigger"]]
        if "colors" in card:
            frequency *= .3 + .14 * len(card["colors"])
        if "source" in card:
            frequency *= .34 if not limits["no_file"] or obs["archives"][seat] else 0.
        if "level_filter" in card:
            frequency *= .43
        total += frequency * card["amount"] * _EFFECT_YIELD[card["effect"]]
    converters = [u for c in cards if c["kind"] == "converter" for u in c["converters"]]
    strength = sum(1. if u["source"] is None else .68 for u in converters)
    total += .72 * strength / (1 + .13 * len(converters)) + .075 * (limits["storage"] - 5)
    total += .19 * sum(limits[k] for k in ("discount_archive", "discount_research", "discount_level2"))
    return total, converters


def _gizmos_gap(card, energy, converters, discount):
    color = card["color"]
    physical = sum(energy) if color is None else energy[color]
    # Approximate color reach. The referee checks exact converter chains.
    for unit in converters:
        src = unit["source"]
        if unit["type"] == "double" and (color is None or src == color):
            physical += .7 * (energy[src] > 0)
        elif unit["type"] == "wild" and color is not None:
            available = sum(energy) - energy[color] if src is None else energy[src] if src != color else 0
            physical += .65 * (available > 0)
    return max(0., card["cost"] - discount - min(sum(energy) + len(converters), physical))


def _gizmos_value(obs, seat):
    score = obs["scores"][seat]
    if obs["terminated"]:
        return float(score)
    pressure = min(min(16 - len(row), 2.8 * (4 - sum(GIZMOS[x]["level"] == 3 for x in row)))
                   for row in obs["built"])
    horizon = min(4., max(.35, pressure * .51)) if not obs["final_round"] else .25
    engine, converters = _gizmos_engine(obs, seat)
    energy, limits = obs["energy"][seat], obs["limits"][seat]
    options = []
    for cid in _market_cards(obs) + obs["archives"][seat]:
        card = GIZMOS[cid]
        discount = limits["discount_level2"] * (card["level"] == 2)
        if cid in obs["archives"][seat]:
            discount += limits["discount_archive"]
        points = (sum(energy) if card.get("award") == "energy" else
                  obs["vp"][seat] if card.get("award") == "vp" else card["points"])
        options.append((.6 + points) / (1.7 + _gizmos_gap(card, energy, converters, discount)))
    options.sort(reverse=True)
    inventory = .36 * sum(energy) + .13 * sum(n > 0 for n in energy)
    return score + engine * horizon + inventory + sum(w * v for w, v in zip((.52, .18), options))


def _gizmos_bias(obs, action):
    kind = action["type"]
    if kind == "build":
        card = GIZMOS[action["card"]]
        if card["kind"] == "trigger" and card["trigger"] in ("build", "pick"):
            return .3 * card["amount"] if not obs["final_round"] else 0.
        if card["kind"] == "converter":
            return .34 * any(unit["source"] is None for unit in card["converters"])
    if kind == "research":
        energy = obs["energy"][obs["player"]]
        level = action["level"]
        if sum(energy) >= (2, 3, 5)[level - 1]:
            return 1.7 if max(energy) >= level + 1 else .9
    if kind == "activate" and GIZMOS[action["card"]]["effect"] == "pick":
        return .4
    return 0.


_DICE = {
    1: tuple((x, 1 / 6) for x in range(1, 7)),
    2: tuple((x, (6 - abs(7 - x)) / 36) for x in range(2, 13)),
}
_LANDMARK_TOTAL = sum(data["cost"] for data in LANDMARKS.values())


@lru_cache(maxsize=8192)
def _machi_income_profile(counts, mall):
    player = dict(cards=dict(zip(MACHI, counts)), landmarks={"shopping_mall": mall})
    table = [[0.] * 4 for _ in range(13)]
    columns = {"blue": 0, "green": 1, "red": 2, "purple": 3}
    for card, n in player["cards"].items():
        if not n or card == "business_center":
            continue
        data = MACHI[card]
        for total in data["activation_totals"]:
            table[total][columns[data["color"]]] += n * income(player, card)
    return table


def _machi_profiles(players):
    return [_machi_income_profile(tuple(p["cards"][card] for card in MACHI), p["landmarks"]["shopping_mall"])
            for p in players]


def _machi_payoff(players, income_tables, seat, total):
    me, them = income_tables[seat][total], income_tables[1-seat][total]
    fees = min(players[seat]["coins"], them[2])
    steal = min(players[1-seat]["coins"] + fees + them[0], me[3])
    return me[0] + me[1] + steal - fees, them[0] + fees - steal


def _machi_roll(players, income_tables, seat, dice, can_reroll=True):
    options = [(_machi_payoff(players, income_tables, seat, total), prob)
               for total, prob in _DICE[dice]]
    raw = tuple(sum(pair[i] * prob for pair, prob in options) for i in (0, 1))
    own, opponent = raw
    threshold = own - .66 * opponent
    player = players[seat]
    # The tower sees the first roll before deciding, so its value depends
    # on variance as well as mean income.
    if can_reroll and player["landmarks"]["radio_tower"]:
        best = [(pair if pair[0] - .66 * pair[1] >= threshold else raw, prob)
                for pair, prob in options]
        own, opponent = (sum(pair[i] * prob for pair, prob in best) for i in (0, 1))
    if dice == 2 and player["landmarks"]["amusement_park"]:
        own *= 1.16
    return own, opponent


def _machi_cycle(players):
    profiles = _machi_profiles(players)
    active = [max((_machi_roll(players, profiles, seat, n)
                   for n in range(1, 2 + int(player["landmarks"]["train_station"]))),
                  key=lambda pair: pair[0] - .66 * pair[1])
              for seat, player in enumerate(players)]
    return [active[seat][0] + active[1-seat][1] for seat in (0, 1)]


def _landmark_due(player):
    return sum(LANDMARKS[k]["cost"] for k, owned in player["landmarks"].items() if not owned)


def _machi_value(obs, seat):
    players = obs["players"]
    player = players[seat]
    due, rival_due = _landmark_due(player), _landmark_due(players[1-seat])
    # The race combines completed landmarks, funds, and expected receipts on
    # both players' turns. Future income matters less near the finish.
    cycle = _machi_cycle(players)[seat]
    horizon = min(6., max(.5, min(due, rival_due) / 7))
    return _LANDMARK_TOTAL - due + min(due, player["coins"]) + .62 * horizon * cycle


def _machi_bias(obs, action):
    kind = action["type"]
    seat = obs["player"]
    players = obs["players"]
    own = players[seat]
    if kind in ("roll", "keep", "reroll"):
        profiles = _machi_profiles(players)
        if kind == "keep":
            my, their = _machi_payoff(players, profiles, seat, sum(obs["dice"]))
        else:
            my, their = _machi_roll(players, profiles, seat, action.get("dice", len(obs["dice"])),
                                    can_reroll=kind == "roll")
        return .65 * (my - .9 * their)
    if kind == "buy":
        due = _landmark_due(own)
        if own["coins"] >= due:
            return -6.
        card = action["card"]
        count = own["cards"][card]
        # Switch from financing future turns to purchasing the last landmarks.
        return .75 * (card in ("convenience_store", "ranch") and count < 2) - .065 * (_LANDMARK_TOTAL - due)
    if kind == "landmark" and action["landmark"] == "shopping_mall":
        pairs = sum(n for c, n in own["cards"].items() if MACHI[c]["icon"] in ("cup", "shop"))
        return min(4.5, .85 * pairs)
    return 0.


def _dominion_counts(obs, seat):
    if "final_cards" in obs["players"][seat]:
        return Counter(obs["players"][seat]["final_cards"])
    counts = Counter(copper=7, estate=3)
    for event in obs["history"]:
        if event["player"] == seat and event["event"] in ("gain", "trash"):
            counts[event["card"]] += 1 if event["event"] == "gain" else -1
    return counts


@lru_cache(maxsize=8192)
def _money_hand(money):
    """Coin expectation and $8 probability from five uniformly drawn cards."""
    size = sum(money)
    hand_size = min(size, 5)
    pairs = [(0, 0, 1)]
    for coin, count in enumerate(money):
        pairs = [(used + n, total + coin * n, ways * comb(count, n))
                 for used, total, ways in pairs
                 for n in range(min(hand_size - used, count) + 1)]
    denom = comb(size, hand_size)
    return (sum(total * ways for used, total, ways in pairs if used == hand_size) / denom,
            sum(ways for used, total, ways in pairs if used == hand_size and total >= 8) / denom)


def _dominion_value(obs, seat):
    deck = _dominion_counts(obs, seat)
    score = sum(DOMINION[c].get("points", 0) * count for c, count in deck.items())
    if obs["terminated"]:
        return float(score)
    size = max(1, sum(deck.values()))
    money = (size - deck["copper"] - deck["silver"] - deck["gold"],
             deck["copper"], deck["silver"], deck["gold"])
    hand_coin, province_rate = _money_hand(money)
    terminal = sum(deck[c] for c in ("smithy", "militia", "moat", "mine", "workshop", "remodel"))
    draw_support = min(1., 5 * deck["village"] / size)
    # Approximate action collisions, extra cards and extra coins on top of
    # the treasure-only distribution.
    action_power = (2.5 * min(terminal, 1 + draw_support) / (1 + .12 * max(0, terminal - 1)) +
                    .85 * deck["market"] + .5 * deck["merchant"] * min(2, deck["silver"]))
    hand_coin += 4 * action_power / size
    piles = sorted(obs["supply"].values())
    horizon = min(1., obs["supply"]["province"] / 5, sum(piles[:3]) / 10)
    return score + horizon * (2.1 * hand_coin + 3.0 * province_rate)


def _dominion_bias(obs, action):
    kind = action["type"]
    card = action.get("card")
    remaining = obs["supply"]["province"]
    if kind in ("buy", "gain"):
        if card == "province":
            return 3.
        if card in ("duchy", "estate"):
            piles = sorted(obs["supply"].values())[:3]
            going_end = remaining <= (3 if card == "duchy" else 2) or sum(piles) <= 4
            return 2. if going_end else -2.5
        if remaining > 3:
            deck = _dominion_counts(obs, obs["player"])
            if card == "gold":
                return 2.
            if card == "silver" and deck["silver"] < 3:
                return 1.1
            if card in ("smithy", "militia") and not (deck["smithy"] or deck["militia"]):
                return 1.8
            if card in ("mine", "remodel", "workshop") and not deck["village"]:
                return -1.3
    if kind == "play_action" and card == "smithy":
        hand = obs["players"][obs["player"]]["hand"]
        available_coin = sum(DOMINION[c].get("coins", 0) for c in hand)
        if available_coin >= 8 and "militia" in hand:
            return -3.
    return 0.


_PROFILES = {
    "splendor": (_splendor_value, _splendor_bias),
    "gizmos": (_gizmos_value, _gizmos_bias),
    "machi_koro": (_machi_value, _machi_bias),
    "dominion": (_dominion_value, _dominion_bias),
}


def value(game, obs, seat):
    """Estimate one seat's position from a public observation."""
    return _PROFILES[game][0](obs, seat)


def action_bias(game, obs, action):
    """Domain prior added to the existing untrained feature score."""
    return _PROFILES[game][1](obs, action)
