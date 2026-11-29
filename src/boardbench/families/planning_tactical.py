"""Public value and move-prior terms for tactical games in bounded search."""

from collections import Counter
from functools import lru_cache
from heapq import heappop, heappush

from .games import clever, el_dorado, jaipur, toy_battle


@lru_cache(maxsize=128)
def _expedition_distances(blockades):
    """Remaining route cost, including publicly visible unpaid seams."""
    distances = [float("inf")] * len(el_dorado.BOARD)
    queue = []
    for cell in el_dorado.FINISHES:
        distances[cell] = 0.0
        heappush(queue, (0.0, cell))
    while queue:
        distance, cell = heappop(queue)
        if distance != distances[cell]:
            continue
        target = el_dorado.BOARD[cell]
        terrain = max(0.8, target["cost"]) + 0.6 * (target["color"] == "r")
        for previous in el_dorado.NEIGHBORS[cell]:
            if el_dorado.BOARD[previous]["color"] == "x":
                continue
            seam = el_dorado.SEAMS.get((previous, cell))
            cost = distance + terrain + (blockades[seam] if seam is not None else 0.0)
            if cost < distances[previous]:
                distances[previous] = cost
                heappush(queue, (cost, previous))
    return tuple(distances)


def _route_costs(obs):
    return _expedition_distances(tuple(0 if card is None else card["cost"] + 0.4
                                       for card in obs["blockades"]))


def _deck_collection(obs, seat):
    collection = Counter(el_dorado.STARTER)
    for event in obs["history"]:
        if event.get("player") != seat:
            continue
        if event["event"] == "acquire":
            collection[el_dorado.card_type(event["card"])] += 1
        elif event["event"] == "trash" or event["event"] == "play" and event.get("removed"):
            collection[el_dorado.card_type(event["card"])] -= 1
    return collection


def _expedition_value(obs, seat):
    player = obs["players"][seat]
    costs = _route_costs(obs)
    nearer, farther = sorted(costs[cell] if cell is not None else 0.0 for cell in player["pawns"])
    progress = -0.65 * nearer - 1.35 * farther
    # Deck improvements matter only while there is another cycle to use them.
    development = min(1., farther / 18.)
    collection = _deck_collection(obs, seat)
    pace = Counter()
    action_value = 0.0
    for name, count in collection.items():
        card = el_dorado.CARDS[name]
        color = card["color"]
        if color:
            pace[color] += count * (0.72 if card["item"] else 1.0) * card["power"]
        else:
            amount = 1.4 * card["draw"] + (4.0 if card["effect"] == "native" else 0.0)
            action_value += count * amount
    # Green dominates the route, but boats and coins remain useful when a
    # green-heavy deck cannot cross the visible blue and yellow sections.
    capacity = (2.3 * (pace["g"] + 0.65 * pace["w"]) ** 0.65
                + 1.5 * (pace["b"] + 0.65 * pace["w"]) ** 0.65
                + (pace["y"] + 0.65 * pace["w"]) ** 0.65)
    deck_quality = (capacity + 0.44 * action_value) * 8.0 / max(6, sum(collection.values()))
    captures = len(player["blockades"]) + 0.08 * max(player["blockades"], default=0)
    return progress + 1.35 * captures + development * deck_quality


def _expedition_bias(obs, action):
    typ = action["type"]
    if typ not in ("move", "pay_move", "native_move", "buy", "gain", "start_buy"):
        return 0.0
    costs = _route_costs(obs)
    player = obs["players"][obs["player"]]
    distances = [0.0 if cell is None else costs[cell] for cell in player["pawns"]]
    if typ in ("buy", "gain", "start_buy"):
        if typ == "gain":
            return 0.0
        # A newly bought card goes to discard and usually cannot help a pawn
        # which has only a few spaces left to reach the city.
        return -0.55 * max(0.0, 7.0 - max(distances))
    pawn = obs["active"]["pawn"] if typ == "move" else action["pawn"]
    target = action["to"]
    gain = distances[pawn] - costs[target]
    lagging = distances[pawn] >= distances[1 - pawn]
    return (0.72 if lagging else 0.38) * gain


def _toy_frontier(board, seat):
    network = toy_battle.connected(board, seat)
    frontier = {node for base in network for node in toy_battle.ADJ[base]}
    return network, frontier


def _toy_value(obs, seat):
    board = obs["board"]
    network, frontier = _toy_frontier(board, seat)
    _, enemy_frontier = _toy_frontier(board, 1 - seat)
    target = toy_battle.DATA["medal_targets"][seat]
    points = obs["medals"][seat]
    distance = toy_battle.distance(board, seat)
    vault = 0.0
    for index, region in enumerate(toy_battle.REGIONS):
        if obs["claimed"][index] is not None:
            continue
        boundary = region["boundary"]
        controlled = sum(bool(board[node]) and board[node][-1]["owner"] == seat for node in boundary)
        contest = sum(node in enemy_frontier for node in boundary)
        reachable = all(node in network or node in frontier for node in boundary)
        vault += region["medals"] * (controlled / len(boundary)) ** 2 * (
            0.7 + 0.26 * reachable - 0.36 * contest / len(boundary))
    hand = obs["hand_sizes"][seat]
    reserves = obs["reserve_sizes"][seat]
    stable = sum(0.46 if node in enemy_frontier else 1.0 for node in network)
    hq_threat = 2.8 if toy_battle.HQ[1 - seat] in frontier and hand else 0.0
    return (points * 1.55 + 0.5 * (points / target) ** 2 + vault
            - 0.82 * distance + 0.12 * stable + hq_threat
            + 0.42 * min(hand, 4) + 0.17 * max(0, hand - 4) + 0.045 * reserves)


def _toy_bias(obs, action):
    if action["type"] not in ("place", "remove"):
        return 0.0
    seat, board = obs["player"], obs["board"]
    node = action["node"]
    enemy_network, enemy_frontier = _toy_frontier(board, 1 - seat)
    if node not in enemy_network and node not in enemy_frontier:
        return 0.0
    projected = dict(board)
    if action["type"] == "place":
        projected[node] = board[node] + [{"owner": seat, "troop": action["troop"]}]
    else:
        projected[node] = board[node][:-1]
    after, after_frontier = _toy_frontier(projected, 1 - seat)
    cuts_route = toy_battle.HQ[seat] in enemy_frontier and toy_battle.HQ[seat] not in after_frontier
    # A connected enemy bridge can support several placements at once.
    return 0.36 * (len(enemy_network) - len(after)) + 2.25 * cuts_route


_BONUS_MEAN = {key: sum(values) / len(values)
               for key, values in jaipur.DATA["bonus_token_multisets"].items()}


def _sale_bonus(obs, count):
    key = str(count) if count < 5 else "5_or_more"
    return _BONUS_MEAN.get(key, 0.0) if obs["bonus_counts"].get(key) else 0.0


def _liquidation(obs, hand):
    deck = obs["deck_count"]
    depleted = sum(not pile for pile in obs["goods_tokens"].values())
    # Estimate how many hand collections can be cashed before someone empties
    # the third goods pile or consumes the last market replacement.
    horizon = min(7.0, 1.35 + 0.37 * deck, 6.6 - 2.05 * depleted)
    sales = []
    for good, count in zip(jaipur.GOODS, hand):
        if not count:
            continue
        pile = obs["goods_tokens"][good]
        minimum = jaipur.DATA["minimum_sale"][good]
        if count >= minimum:
            sales.append(sum(pile[:count]) + _sale_bonus(obs, count))
        elif pile:
            copies = obs["market"].count(good)
            sales.append((0.48 if copies else 0.20) * sum(pile[:minimum]))
    return sum(amount * max(0.0, min(0.72, (horizon - index) * 0.31))
               for index, amount in enumerate(sorted(sales, reverse=True)))


def _jaipur_value(obs, seat):
    seals = 72.0 * obs["seals"][seat]
    if seat != obs["player"]:
        # Opponent bonus kinds are seen; their amounts and hand composition
        # are not. Use a public expectation if called in the other perspective.
        opponent = obs["opponent"]
        return (seals + sum(token["value"] for token in opponent["goods_won"])
                + sum(_BONUS_MEAN[key] for key in opponent["bonus_kinds"])
                + 2.4 * opponent["hand_size"])
    points = sum(token["value"] for token in obs["goods_won"] + obs["bonus_won"])
    herd = obs["herd"]
    herd_value = min(herd, 4) * 0.78 + max(0, herd - 4) * 0.25
    return seals + points + _liquidation(obs, obs["hand"]) + herd_value


def _jaipur_bias(obs, action):
    hand = obs["hand"]
    kind = action["type"]
    if kind == "camels":
        return 0.45 * min(obs["market"].count("camel"), 4)
    after = list(hand)
    cash = 0.0
    if kind == "sell":
        good = action["good"]
        count = action["count"]
        after[jaipur.GOODS.index(good)] -= count
        cash = sum(obs["goods_tokens"][good][:count]) + _sale_bonus(obs, count)
    elif kind == "take":
        after[jaipur.GOODS.index(action["good"])] += 1
    elif kind == "exchange":
        after = [n + take - give for n, take, give in zip(hand, action["take"], action["give"])]
    return 0.30 * (cash + _liquidation(obs, after) - _liquidation(obs, hand))


def _line_opportunity(values, marked, weight, scarcity):
    missing = sum(value not in marked for value in values)
    return weight * scarcity ** missing if 0 < missing < len(values) else 0.0


def _clever_value(obs, seat):
    sheet = obs["sheets"][seat]
    yellow = set(sheet["yellow"])
    blue = set(sheet["blue"])
    scores = clever.color_scores(sheet)
    if obs["terminated"]:
        return sum(scores) + sheet["foxes"] * min(scores)
    remaining = max(0.0, 6 - obs["round"] + (0.35 if obs["turn_in_round"] else 0.85))
    invest = min(1.0, remaining / 2.2)
    yellow_lines = sum(_line_opportunity(range(col, 16, 4), yellow, points, 0.54)
                       for col, points in enumerate(clever.DATA["yellow"]["column_scores"]))
    yellow_bonus = sum(_line_opportunity(range(4 * row, 4 * row + 4), yellow,
                                          4.8 if row == 3 else 3.2, 0.52)
                       for row in range(4))
    blue_bonus = sum(_line_opportunity([v for v in row if v is not None], blue, 3.3, 0.50)
                     for row in clever.BLUE)
    blue_bonus += sum(_line_opportunity([row[col] for row in clever.BLUE if row[col] is not None],
                                        blue, 3.1, 0.50) for col in range(4))
    purple_top = sheet["purple"][-1] if sheet["purple"] else 6
    purple_flex = 0.55 * (6 if purple_top == 6 else 6 - purple_top)
    tracks = (1.6 * len(blue) + 0.9 * sheet["green"] + 0.48 * len(sheet["orange"])
              + 0.8 * len(sheet["purple"]) + purple_flex)
    fox_floor = min(scores[0] + yellow_lines * invest,
                    scores[1] + 1.6 * len(blue) * invest,
                    scores[2] + 0.8 * sheet["green"] * invest,
                    scores[3], scores[4])
    resources = 5.3 * min(sheet["extras"], max(1.0, 2.0 * remaining))
    resources += 2.4 * min(sheet["rerolls"], remaining)
    if seat == obs["current_player"]:
        resources += 4.0 * len(obs["bonuses"])
    return sum(scores) + fox_floor * sheet["foxes"] + resources + invest * (
        yellow_lines + yellow_bonus + blue_bonus + tracks)


def _clever_bias(obs, action):
    if action["type"] == "reroll":
        return -0.8 if obs["round"] < 4 else 0.0
    if "color" not in action:
        return 0.0
    color = action["color"]
    sheet = obs["sheets"][obs["player"]]
    if color == "yellow":
        target = action["target"]
        column = range(target % 4, 16, 4)
        marked = sum(cell in sheet["yellow"] for cell in column)
        return 0.62 * marked if marked < 3 else 0.5
    if color == "blue":
        number = action["target"]
        return 0.18 * abs(number - 7)
    if color == "purple" and len(sheet["purple"]) < 10:
        return 0.8 if action["value"] == 6 else -0.25 * max(0, action["value"] - 4)
    if color == "green":
        index = sheet["green"] + 1
        return 0.65 if str(index + 1) in clever.DATA["green"]["bonuses"] else 0.0
    return 0.0


_VALUES = {"el_dorado": _expedition_value, "toy_battle": _toy_value,
           "jaipur": _jaipur_value, "clever": _clever_value}
_BIASES = {"el_dorado": _expedition_bias, "toy_battle": _toy_bias,
           "jaipur": _jaipur_bias, "clever": _clever_bias}


def value(game, obs, seat):
    """State utility from public observations, in game-specific units."""
    return float(_VALUES[game](obs, seat))


def action_bias(game, obs, action):
    """Extra proposal score conditioned on the acting player's observation."""
    return float(_BIASES[game](obs, action))
