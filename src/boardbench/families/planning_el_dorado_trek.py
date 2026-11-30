"""Two-pawn El Dorado policy with public full-hand movement sequencing."""

from collections import Counter
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations
from math import comb, inf

from boardbench.families.games.el_dorado import (
    BOARD,
    CARDS,
    FINISHES,
    NEIGHBORS,
    SEAMS,
    STARTER,
    card_type,
)


_COLORS = ("g", "b", "y")
_COLOR = {c: i for i, c in enumerate(_COLORS)}
_CARD_PRIORITY = {
    "scout": 2.8,
    "trailblazer": 7.4,
    "pioneer": 11.5,
    "giant_machete": 4.1,
    "photographer": 4.0,
    "journalist": 4.1,
    "millionaire": 4.2,
    "treasure_chest": 1.7,
    "captain": 4.7,
    "jack_of_all_trades": 2.4,
    "adventurer": 9.5,
    "prop_plane": 6.0,
    "cartographer": 9.5,
    "compass": 3.0,
    "scientist": 10.9,
    "travel_log": 5.4,
    "native": 13.5,
    "transmitter": 9.0,
}
# Beam width, resource-distance mix, purchase weight, lagging explorer
# weight, and the value of occupying an opponent's best route.
_SETTINGS = (9, 0.86, 0.68, 1.01, 0.20)
_DISTANCE_SETTINGS = (1, 0.13, 0.82, 1.15, 0.12)


def _collection(obs, seat):
    counts = Counter(STARTER)
    for event in obs["history"]:
        if event.get("player") != seat:
            continue
        verb = event["event"]
        if verb == "acquire":
            counts[card_type(event["card"])] += 1
        elif verb == "trash" or verb == "play" and event.get("removed"):
            counts[card_type(event["card"])] -= 1
    return tuple(sorted((n, k) for n, k in counts.items() if k))


def _blockade_keys(board):
    return tuple(
        (b["color"], b["cost"], b["rank"]) if b is not None else None for b in board
    )


@lru_cache(maxsize=32768)
def _travel(collection, blockade_keys, route_mix):
    total = sum(n for _, n in collection)
    draw = min(4, total)
    denom = comb(total, draw)
    costs = {}
    for color in _COLORS:
        for power in range(1, 7):
            good = sum(
                n
                for name, n in collection
                if (
                    (
                        CARDS[name]["color"] in (color, "w")
                        and CARDS[name]["power"] >= power
                    )
                    or CARDS[name]["effect"] == "native"
                )
            )
            coverage = 1 - comb(total - good, draw) / denom
            base = max(0.70, power) + 0.6 * (color == "r")
            exposure = (0.74 + 0.37 * max(0, power - 1)) / (0.25 + 0.75 * coverage)
            costs[color, power] = (1 - route_mix) * base + route_mix * exposure

    def entry(color, n):
        return costs[color, max(1, n)] if color in _COLOR else (0.9 + n * 0.9)

    d = [inf] * len(BOARD)
    heap = []
    for finish in FINISHES:
        d[finish] = 0.0
        heappush(heap, (0.0, finish))
    while heap:
        amount, node = heappop(heap)
        if amount != d[node]:
            continue
        tile = BOARD[node]
        paid = entry(tile["color"], tile["cost"])
        for origin in NEIGHBORS[node]:
            if BOARD[origin]["color"] == "x":
                continue
            gate = SEAMS.get((origin, node))
            b = None if gate is None else blockade_keys[gate]
            price = paid + (entry(b[0], b[1]) + 0.12 if b else 0.0)
            after = amount + price
            if after < d[origin]:
                d[origin] = after
                heappush(heap, (after, origin))
    return tuple(d)


def _checkout(card):
    name = card_type(card)
    spec = CARDS[name]
    return max(1, spec["power"] * 2) if spec["color"] in ("y", "w") else 1


def _option_list(obs, budget):
    vacant = None in obs["market_slots"]
    return [
        name
        for name, remain in obs["market"].items()
        if remain
        and CARDS[name]["price"] * 2 <= budget
        and (name in obs["market_slots"] or vacant)
    ]


def _occupied(positions, other):
    return {p for p in positions + other if p is not None}


def _quality(positions, distances, lag):
    travel = sorted((distances[p] if p is not None else 0.0) for p in positions)
    return -((2 - lag) * travel[0] + lag * travel[1])


def _gate(src, dst, flags):
    seam = SEAMS.get((src, dst))
    return seam if seam is not None and flags & (1 << seam) else None


@lru_cache(maxsize=131072)
def _colored(start, color, power, flags, occupied, blockade_keys):
    """Every reachable final cell and paid seam under the active card."""
    frontier = [(start, power, flags, ())]
    used = {(start, flags): power}
    answers = {}
    occupied = set(occupied)
    while frontier:
        pos, pwr, live, path = frontier.pop()
        if path:
            prev = answers.get((pos, live))
            if prev is None or len(path) < len(prev):
                answers[pos, live] = path
        if pos is None:
            continue
        for dst in NEIGHBORS[pos]:
            gate = _gate(pos, dst, live)
            if gate is not None:
                b = blockade_keys[gate]
                bit = live ^ (1 << gate)
                if (
                    b[0] == color
                    and b[1] <= pwr
                    and pwr - b[1] > used.get((pos, bit), -1)
                ):
                    used[pos, bit] = pwr - b[1]
                    frontier.append((pos, pwr - b[1], bit, path + ((0, gate),)))
                continue
            cell = BOARD[dst]
            if dst in occupied or cell["color"] != color or cell["cost"] > pwr:
                continue
            new = None if cell["finish"] else dst
            paid = pwr - cell["cost"]
            if paid <= used.get((new, live), -1):
                continue
            used[new, live] = paid
            frontier.append((new, paid, live, path + ((1, dst),)))
    return tuple((pos, live, path) for (pos, live), path in answers.items())


def _active_actions(path, pos):
    steps = tuple(
        {"type": "move", "to": value}
        if kind
        else {"type": "remove_blockade", "blockade": value}
        for kind, value in path
    )
    return steps if pos is None else steps + ({"type": "stop_move"},)


def _move_options(pos, other, hand, left, flags, blockade_keys):
    occupied = _occupied(pos, other)
    active = [k for k in range(len(hand)) if left & (1 << k)]
    for pawn, origin in enumerate(pos):
        if origin is None:
            continue
        free = tuple(sorted(occupied - {origin}))
        seen = set()
        for k in active:
            name = card_type(hand[k])
            if name in seen:
                continue
            seen.add(name)
            card = CARDS[name]
            colors = _COLORS if card["color"] == "w" else (card["color"],)
            for color in colors:
                if color not in _COLOR:
                    continue
                for target, after, steps in _colored(
                    origin, color, card["power"], flags, free, blockade_keys
                ):
                    pawns = list(pos)
                    pawns[pawn] = target
                    opener = {
                        "type": "play_move",
                        "card": hand[k],
                        "pawn": pawn,
                        "color": color,
                    }
                    yield (
                        tuple(pawns),
                        left ^ (1 << k),
                        after,
                        0,
                        (opener,) + _active_actions(steps, target),
                    )
            if card["effect"] != "native":
                continue
            for dst in NEIGHBORS[origin]:
                gate = _gate(origin, dst, flags)
                pawns = list(pos)
                if gate is not None:
                    action = {
                        "type": "native_blockade",
                        "card": hand[k],
                        "pawn": pawn,
                        "blockade": gate,
                    }
                    yield pos, left ^ (1 << k), flags ^ (1 << gate), 0, (action,)
                elif dst not in occupied and BOARD[dst]["color"] != "x":
                    pawns[pawn] = None if BOARD[dst]["finish"] else dst
                    action = {
                        "type": "native_move",
                        "card": hand[k],
                        "pawn": pawn,
                        "to": dst,
                    }
                    yield tuple(pawns), left ^ (1 << k), flags, 0, (action,)
        for dst in NEIGHBORS[origin]:
            gate = _gate(origin, dst, flags)
            rule = (
                BOARD[dst]
                if gate is None
                else {"color": blockade_keys[gate][0], "cost": blockade_keys[gate][1]}
            )
            if (
                (gate is None and (rule["color"] not in ("r", "c") or dst in occupied))
                or gate is not None
                and rule["color"] != "r"
            ):
                continue
            seen = set()
            for choice in combinations(active, rule["cost"]):
                cards = sorted(hand[k] for k in choice)
                signature = tuple(card_type(c) for c in cards)
                if signature in seen:
                    continue
                seen.add(signature)
                spent = sum(1 << k for k in choice)
                dests = list(pos)
                if gate is None:
                    dests[pawn] = dst
                    action = {
                        "type": "pay_move",
                        "pawn": pawn,
                        "to": dst,
                        "cards": cards,
                    }
                    trim = spent if rule["color"] == "c" else 0
                    yield tuple(dests), left ^ spent, flags, trim, (action,)
                else:
                    action = {
                        "type": "pay_blockade",
                        "pawn": pawn,
                        "blockade": gate,
                        "cards": cards,
                    }
                    yield pos, left ^ spent, flags ^ (1 << gate), 0, (action,)


class ElDoradoTrek:
    """Plan deterministic moves using only the current public observation."""

    def __init__(self, *, distance_profile=False):
        self.settings = _DISTANCE_SETTINGS if distance_profile else _SETTINGS
        self.plan = []

    def _purchase_values(self, obs, positions, collection, blockades, distances):
        _, route_mix, _, lag, _ = self.settings
        before = _quality(positions, distances, lag)
        own = dict(collection)
        need = max((distances[p] for p in positions if p is not None), default=0.0)
        investment = min(1.03, need / 16.0)
        if obs["final_round"]:
            return {}
        candidates = {}
        for name, remain in obs["market"].items():
            if not remain:
                continue
            extra = dict(own)
            extra[name] = 1 + extra.get(name, 0)
            upgrade = _travel(tuple(sorted(extra.items())), blockades, route_mix)
            improvement = _quality(positions, upgrade, lag) - before
            standard = _CARD_PRIORITY.get(name, 0.0) / (1 + 0.58 * own.get(name, 0))
            candidates[name] = investment * (
                0.31 * standard + 0.26 * max(-2.0, min(6.0, improvement)) - 0.28
            )
        return candidates

    def _shop(self, obs, legal, candidates):
        if obs["bought"]:
            return next(a for a in legal if a["type"] == "end_turn")
        hand = obs["players"][obs["player"]]["hand"]
        max_money = obs["money2"] + sum(_checkout(c) for c in hand)
        target = max(
            _option_list(obs, max_money),
            key=lambda n: candidates.get(n, 0.0),
            default=None,
        )
        if target is None or candidates.get(target, 0.0) < 0.20:
            return next(a for a in legal if a["type"] == "end_turn")
        buy = next(
            (a for a in legal if a["type"] == "buy" and a["card"] == target), None
        )
        if buy is not None:
            return buy
        spend = [
            a
            for a in legal
            if a["type"] == "spend"
            and (
                a["mode"] == "coin"
                or CARDS[card_type(a["card"])]["color"] not in ("y", "w")
            )
        ]
        if spend:
            # Preserve the larger draws and versatile permanent movement.
            return min(
                spend,
                key=lambda a: (
                    (0 if a["mode"] == "coin" else 1),
                    (CARDS[card_type(a["card"])]["item"] if a["mode"] == "coin" else 0),
                    _CARD_PRIORITY.get(card_type(a["card"]), 0.0),
                ),
            )
        return next(a for a in legal if a["type"] == "end_turn")

    def _movement(self, obs, hand, positions, other, candidates, original):
        width, _, shop_weight, lag, denial = self.settings
        blockades = _blockade_keys(obs["blockades"])
        flags = sum(1 << i for i, b in enumerate(blockades) if b)
        blocked_baseline = tuple(b for b in other if b is not None)
        occupied = _occupied(positions, other)
        if not hand and obs["phase"] == "play":
            return ()
        # A long chain of draw cards can produce an unusually large hand.
        # Compute purses only for states reached by the bounded beam.
        purse = {}

        def purchase_value(mask):
            if mask not in purse:
                cash = obs["money2"] + sum(
                    _checkout(c) for i, c in enumerate(hand) if mask & (1 << i)
                )
                purse[mask] = max(
                    (candidates.get(name, 0.0) for name in _option_list(obs, cash)),
                    default=0.0,
                )
            return purse[mask]

        def assess(pos, left, unpaid, trash):
            us = _quality(pos, original, lag)
            captured = (flags ^ unpaid).bit_count()
            finishers = sum(p is None for p in pos)
            if finishers == 2:
                own_ranks = obs["players"][obs["player"]]["blockades"] + [
                    blockades[i][2]
                    for i in range(len(blockades))
                    if flags & (1 << i) and not unpaid & (1 << i)
                ]
                opp_ranks = obs["players"][1 - obs["player"]]["blockades"]
                tiebreak = (len(own_ranks), max(own_ranks, default=0)) > (
                    len(opp_ranks),
                    max(opp_ranks, default=0),
                )
                return 1000.0 if tiebreak or not obs["final_round"] else -500.0
            next_block = 0.0
            if denial:
                for them in blocked_baseline:
                    spots = [
                        q
                        for q in NEIGHBORS[them]
                        if BOARD[q]["color"] != "x" and original[q] < original[them]
                    ]
                    if spots:
                        fastest = min(original[q] for q in spots)
                        free = min(
                            (original[q] for q in spots if q not in pos),
                            default=original[them],
                        )
                        next_block += min(1.8, max(0.0, free - fastest))
            thin = sum(
                (0.98 if card_type(c) in ("traveler", "explorer") else -0.70)
                for k, c in enumerate(hand)
                if trash & (1 << k)
            )
            retained = 0.03 * left.bit_count()
            return (
                us
                + (0.50 if not obs["final_round"] else 2.5) * captured
                + thin
                + shop_weight * purchase_value(left)
                + denial * next_block
                + retained
            )

        left = (1 << len(hand)) - 1
        if obs["phase"] == "move":
            active = obs["active"]
            pawn = active["pawn"]
            here = positions[pawn]
            free = tuple(sorted(occupied - {here}))
            frontier = []
            for target, blocks, path in _colored(
                here, active["color"], active["power"], flags, free, blockades
            ):
                moved = list(positions)
                moved[pawn] = target
                frontier.append(
                    (tuple(moved), left, blocks, 0, _active_actions(path, target))
                )
            frontier.append((positions, left, flags, 0, ({"type": "stop_move"},)))
        else:
            frontier = [(positions, left, flags, 0, ())]
        best = max(frontier, key=lambda t: assess(*t[:4]))
        best_value = assess(*best[:4])
        for _ in range(len(hand)):
            candidates_now = {}
            for pos, rem, live, removed, path in frontier:
                for end, after, blocks, trash, movement in _move_options(
                    pos, other, hand, rem, live, blockades
                ):
                    state = (end, after, blocks, removed | trash)
                    if state in candidates_now:
                        continue
                    points = assess(*state)
                    line = path + movement
                    if points > best_value:
                        best, best_value = (*state, line), points
                    if end != (None, None):
                        candidates_now[state] = (points, line)
            frontier = [
                (*state, info[1])
                for state, info in sorted(
                    candidates_now.items(), key=lambda pair: -pair[1][0]
                )[:width]
            ]
            if not frontier:
                break
        return best[-1]

    def decide(self, obs, legal):
        if self.plan:
            move = self.plan.pop(0)
            if move in legal:
                return move
            self.plan.clear()
        if len(legal) == 1:
            return legal[0]
        seat = obs["player"]
        phase = obs["phase"]
        p = obs["players"][seat]
        own, other = tuple(p["pawns"]), tuple(obs["players"][1 - seat]["pawns"])
        blockade_keys = _blockade_keys(obs["blockades"])
        collection = _collection(obs, seat)
        _, mix, _, _, _ = self.settings
        metric = _travel(collection, blockade_keys, mix)
        if phase == "discard":
            if len(p["hand"]) <= 2:
                # Keep a useful wildcard or a paddle near an otherwise obstructed route.
                choices = [
                    a
                    for a in legal
                    if a["type"] == "discard"
                    and card_type(a["card"]) in ("traveler", "explorer")
                ]
                return choices[0] if choices else legal[0]
            discards = [a for a in legal if a["type"] == "discard"]
            return min(
                discards, key=lambda a: _CARD_PRIORITY.get(card_type(a["card"]), -1)
            )
        if phase == "trash":
            if sum(n for _, n in collection) <= 7:
                return legal[0]
            discards = [
                a
                for a in legal
                if a.get("card") and card_type(a["card"]) in ("traveler", "explorer")
            ]
            return next(
                (a for a in discards if card_type(a["card"]) == "traveler"),
                discards[0] if discards else legal[0],
            )
        options = self._purchase_values(obs, own, collection, blockade_keys, metric)
        if phase == "transmitter":
            return max(legal, key=lambda a: options.get(a["card"], 0.0))
        special = [a for a in legal if a["type"] == "play_action"]
        if special and not obs["final_round"]:
            return max(
                special,
                key=lambda a: CARDS[card_type(a["card"])]["draw"]
                + 2 * (CARDS[card_type(a["card"])]["effect"] == "transmitter"),
            )
        if phase == "buy":
            return self._shop(obs, legal, options)
        hand = tuple(c for c in p["hand"] if c not in p["fresh"])
        path = self._movement(obs, hand, own, other, options, metric)
        if path and path[0] in legal:
            first, *self.plan = path
            return first
        end = next(a for a in legal if a["type"] in ("end_turn", "stop_move"))
        shop = next((a for a in legal if a["type"] == "start_buy"), None)
        if (
            shop is not None
            and max(
                (
                    options.get(n, 0.0)
                    for n in _option_list(obs, sum(_checkout(c) for c in hand))
                ),
                default=0.0,
            )
            > 0.20
        ):
            return shop
        return end
