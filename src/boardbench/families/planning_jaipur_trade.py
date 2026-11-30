"""Jaipur evaluator strategy based on realizable sales and public market pressure."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import comb, tanh

from boardbench.families.games.jaipur import DATA, GOODS

_LIMITS = tuple(DATA["minimum_sale"][g] for g in GOODS)
_CARDS = tuple(DATA["cards"][g] for g in GOODS)
_GOOD_INDEX = {good: i for i, good in enumerate(GOODS)}
_BONUS_KEYS = ("3", "4", "5_or_more")
_BONUS_FULL = tuple(tuple(DATA["bonus_token_multisets"][key]) for key in _BONUS_KEYS)
_BONUS_AVG = tuple(sum(values) / len(values) for values in _BONUS_FULL)


def _bonus_bucket(count):
    return min(count - 3, 2) if count >= 3 else -1


def _sale(count, pile, bonus):
    return sum(pile[:count]) + (bonus[_bonus_bucket(count)] if count >= 3 else 0.0)


def _opponent_info(obs, market, hand):
    opp = 1 - obs["player"]
    known = [0] * 6
    actions = []
    for event in reversed(obs["history"]):
        if event.get("type") == "round_start":
            break
        if event.get("player") == opp:
            actions.append(event["action"])
    for a in reversed(actions):
        if a["type"] == "take":
            known[_GOOD_INDEX[a["good"]]] += 1
        elif a["type"] == "sell":
            i = _GOOD_INDEX[a["good"]]
            known[i] = max(0, known[i] - a["count"])
        elif a["type"] == "exchange":
            known = [max(0, n - g) + t for n, g, t in zip(known, a["give"], a["take"])]
    discarded = Counter(obs["discard"])
    remainder = tuple(
        max(0, c - m - h - k - discarded[g])
        for c, m, h, k, g in zip(_CARDS, market, hand, known, GOODS)
    )
    hidden = max(0, obs["opponent"]["hand_size"] - sum(known))
    total = sum(remainder)
    dist = tuple(_stock_prob(k, n, total, hidden) for k, n in zip(known, remainder))
    herd = (
        sum(DATA["cards"].values())
        - obs["deck_count"]
        - len(obs["market"])
        - len(obs["discard"])
        - sum(hand)
        - obs["herd"]
        - obs["opponent"]["hand_size"]
    )
    return dist, max(0, herd)


@lru_cache(maxsize=32768)
def _stock_prob(known, available, total, hidden):
    hidden = min(total, hidden)
    denom = comb(total, hidden)
    return tuple(
        (known + i, comb(available, i) * comb(total - available, hidden - i) / denom)
        for i in range(max(0, hidden - total + available), min(available, hidden) + 1)
    )


@lru_cache(maxsize=4096)
def _token_delta(remaining, opp_counts, new_draw):
    """Distribution of newly received bonus minus rival's total hidden bonuses."""
    totals = {0: 1}
    for i, (stock, n) in enumerate(zip(remaining, opp_counts)):
        draws = Counter()
        for selection in combinations(range(len(stock)), n):
            other = sum(stock[j] for j in selection)
            if new_draw == i:
                selected = set(selection)
                for j, x in enumerate(stock):
                    if j not in selected:
                        draws[x - other] += 1
            else:
                draws[-other] += 1
        if not draws:
            continue
        merged = defaultdict(int)
        for base, w in totals.items():
            for delta, k in draws.items():
                merged[base + delta] += w * k
        totals = merged
    n = sum(totals.values())
    return tuple((points, weight / n) for points, weight in sorted(totals.items()))


def _ending_value(obs, margin, herd, other_herd, token_gain, bonus_index):
    opp_b = Counter(obs["opponent"]["bonus_kinds"])
    remaining = [list(values) for values in _BONUS_FULL]
    for token in obs["bonus_won"]:
        remaining[_BONUS_KEYS.index(token["kind"])].remove(token["value"])
    distribution = _token_delta(
        tuple(map(tuple, remaining)), tuple(opp_b[k] for k in _BONUS_KEYS), bonus_index
    )
    points = margin + 5 * ((herd > other_herd) - (herd < other_herd))
    tie_break = (
        len(obs["bonus_won"]) + (bonus_index >= 0),
        len(obs["goods_won"]) + token_gain,
    )
    opp_break = (sum(opp_b.values()), len(obs["opponent"]["goods_won"]))
    return sum(
        mass
        * (
            (points + value > 0) - (points + value < 0)
            if points + value
            else (tie_break > opp_break) - (tie_break < opp_break)
        )
        for value, mass in distribution
    )


def _market_offer(stock, pile, occ, minimum):
    if not occ or not pile:
        return 0.0
    take = min(occ, 2)
    score = 0.0
    for n, p in stock:
        if n + take >= minimum:
            score += p * max(
                0.0,
                _sale(n + take, pile, _BONUS_AVG)
                - (
                    _sale(n, pile, _BONUS_AVG)
                    if n >= minimum
                    else 0.25 * sum(pile[:minimum])
                ),
            )
    return score


# Retained sales, premium inventory, exchange coordination, camel value,
# cheap single-sale penalty, market exposure, and late settlement urgency.
_SETTINGS = (0.76, 1.7, 0.85, 2.30, 3.2, 0.22, 1.12)


@lru_cache(maxsize=65536)
def _invoice(hand, piles, available, bonuses, stage, params):
    scale, premium, _, _, _, _, _ = params
    values = []
    for i, (number, pile, market, need) in enumerate(
        zip(hand, piles, available, _LIMITS)
    ):
        if not number:
            continue
        if number < need:
            values.append(
                (
                    0.36 + 0.06 * bool(market)
                    if stage > 2
                    else 0.21 + 0.04 * bool(market)
                )
                * _sale(need, pile, bonuses)
                + premium * bool(pile)
            )
            continue
        own = _sale(number, pile, bonuses)
        if stage > 2.4 and number < 5:
            own += (0.15 + 0.08 * bool(market)) * max(
                0.0, _sale(number + 1, pile, bonuses) - own
            )
        if i < 3:
            own += premium * min(number, len(pile)) * 0.67
        values.append(own)
    values.sort(reverse=True)
    scale *= min(1.0, 0.68 + 0.105 * stage)
    return sum(
        x * scale * max(0.1, 1 - i / (stage + 1)) * 0.89**i
        for i, x in enumerate(values)
    )


class JaipurTrade:
    """Balance premium sets, camel-intensive exchanges and scarce goods tokens."""

    def decide(self, obs, actions):
        if len(actions) == 1:
            return actions[0]
        params = _SETTINGS
        _, _, coord, camel, stall, exposure, tail = params
        hand = tuple(obs["hand"])
        piles = tuple(tuple(obs["goods_tokens"][g]) for g in GOODS)
        market = tuple(obs["market"].count(g) for g in GOODS)
        bonuses = tuple(
            avg if obs["bonus_counts"][key] else 0.0
            for key, avg in zip(_BONUS_KEYS, _BONUS_AVG)
        )
        deck = obs["deck_count"]
        herd = obs["herd"]
        rivals, other_herd = _opponent_info(obs, market, hand)
        extinct = sum(not p for p in piles)
        window = max(0.9, min(6.5, 1.45 + 0.32 * deck, 6.6 - 2.02 * extinct))
        margin = sum(t["value"] for t in obs["goods_won"] + obs["bonus_won"]) - sum(
            t["value"] for t in obs["opponent"]["goods_won"]
        )
        carry = _invoice(hand, piles, market, bonuses, window, params)
        offers = tuple(
            _market_offer(d, p, m, need)
            for d, p, m, need in zip(rivals, piles, market, _LIMITS)
        )
        camels_in_market = obs["market"].count("camel")
        best_action, best_value = None, float("-inf")
        for action in actions:
            t = action["type"]
            cargo = list(hand)
            visible = list(market)
            left = list(piles)
            paid = denial = extra = 0.0
            next_herd = herd
            token_gain = 0
            bonus_index = -1
            ending = False
            if t == "sell":
                i = _GOOD_INDEX[action["good"]]
                n = action["count"]
                cargo[i] -= n
                left[i] = piles[i][n:]
                token_gain = min(n, len(piles[i]))
                paid = _sale(n, piles[i], bonuses)
                bonus_index = _bonus_bucket(n)
                if bonus_index >= 0 and not bonuses[bonus_index]:
                    bonus_index = -1
                ending = bool(extinct == 2 and piles[i] and not left[i])
                urgency = sum(
                    p * (sum(piles[i][:h]) - sum(left[i][:h]))
                    for h, p in rivals[i]
                    if h >= _LIMITS[i]
                )
                denial = 0.65 * urgency * exposure
                if sum(hand) >= 6:
                    extra += 0.32 * min(3, n)
                if i >= 3 and n <= 2 and sum(hand) < 6 and window > 2.5:
                    extra -= stall * (3 - n) * 0.7
                if window <= 2.6:
                    extra += paid * 0.18 * tail
            elif t == "take":
                i = _GOOD_INDEX[action["good"]]
                cargo[i] += 1
                visible[i] -= 1
                denial = (
                    exposure
                    * 0.65
                    * (
                        offers[i]
                        - _market_offer(rivals[i], piles[i], visible[i], _LIMITS[i])
                    )
                )
                ending = not deck
            elif t == "exchange":
                take, give = action["take"], action["give"]
                for i in range(6):
                    cargo[i] += take[i] - give[i]
                    visible[i] += give[i] - take[i]
                    if visible[i] != market[i]:
                        after_offer = _market_offer(
                            rivals[i], piles[i], visible[i], _LIMITS[i]
                        )
                        denial += exposure * 0.73 * (offers[i] - after_offer)
                next_herd -= give[-1]
                extra += coord * (
                    0.42 * sum(take) + 0.21 * (sum(take) >= 3)
                ) - 0.10 * max(0, sum(give[:-1]) - 1)
            else:
                next_herd += camels_in_market
                extra -= (
                    exposure * 0.28 * max(0, camels_in_market - 1) * (sum(hand) >= 5)
                )
                ending = camels_in_market > deck
            if ending:
                outcome = _ending_value(
                    obs,
                    margin + (sum(piles[i][:n]) if t == "sell" else 0),
                    next_herd,
                    other_herd,
                    token_gain,
                    bonus_index,
                )
                value = 36 * outcome + paid * 0.04
            else:
                future = _invoice(
                    tuple(cargo), tuple(left), tuple(visible), bonuses, window, params
                )
                slots = max(0, sum(cargo) - 5) ** 2 - max(0, sum(hand) - 5) ** 2
                if next_herd >= herd:
                    camel_bonus = camel * (min(next_herd, 5) - min(herd, 5)) + 0.41 * (
                        next_herd - herd
                    )
                else:
                    camel_bonus = 0.55 * camel * (
                        min(next_herd, 4) - min(herd, 4)
                    ) + 0.1 * (next_herd - herd)
                adjust = 2.35 if window < 2.6 else 1.15
                bonus_race = adjust * (
                    tanh((next_herd - other_herd) / 2) - tanh((herd - other_herd) / 2)
                )
                value = (
                    paid
                    + future
                    - carry
                    + denial
                    + extra
                    + camel_bonus
                    + bonus_race
                    - 0.12 * slots
                )
            if value > best_value:
                best_action, best_value = action, value
        return best_action
