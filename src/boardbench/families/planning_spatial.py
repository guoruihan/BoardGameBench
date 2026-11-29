"""Public board value estimates for three spatial planning tasks."""
from collections import Counter, defaultdict
from functools import lru_cache

from .games import calico, cascadia, patchwork


@lru_cache(maxsize=8192)
def _quilt_goal(color_counts, pattern_counts, goal):
    """Use the existing exact feasibility count with some placement choice."""
    spec = calico.GOALS[goal]
    color = calico.completion_probability(color_counts, goal)
    pattern = calico.completion_probability(pattern_counts, goal)
    blanks = 6 - sum(color_counts)
    opportunities = 1 + min(4, blanks)
    color = 1 - (1 - color) ** opportunities
    pattern = 1 - (1 - pattern) ** opportunities
    return (spec['single'] * (color + pattern)
            + (spec['double'] - 2 * spec['single']) * color * pattern)


def _quilt_goal_at(board, cell, goal):
    faces = [board[n] for n in calico.ADJ[cell] if board[n] >= 0]
    colors = Counter(x // 6 for x in faces)
    patterns = Counter(x % 6 for x in faces)
    return _quilt_goal(tuple(sorted(colors.values(), reverse=True)),
                       tuple(sorted(patterns.values(), reverse=True)), goal)


def _quilt_potential(board, attribute, tokens, pattern_cats, blanks):
    marked = {token['cell'] for token in tokens}
    visited = set()
    total = 0.
    for start, face in enumerate(board):
        if face < 0 or start in visited:
            continue
        group = calico.component(board, start, attribute)
        visited.update(group)
        if group & marked:
            continue
        cat = calico.CATS[pattern_cats[face % 6]]
        needed = (3 if attribute == 'color' else cat['size']) - len(group)
        frontier = {n for cell in group for n in calico.ADJ[cell] if board[n] == -1}
        if frontier and blanks >= needed:
            points = 3 if attribute == 'color' else cat['points']
            # Growth through an available neighbor is possible; immediate
            # completions and groups with several ways to extend are safer.
            total += points * .44 ** max(1, needed) * min(1., .7 + .15 * len(frontier))
    return total


def _calico_value(obs, seat):
    board = obs['boards'][seat]
    score = obs['score_breakdown'][seat]
    blanks = board.count(-1)
    if blanks == 0:
        return float(score['total'])
    goals = obs['goals'][seat] or ()
    goal_potential = sum(_quilt_goal_at(board, i, g) for i, g in zip(calico.GOAL_INDICES, goals))
    buttons = obs['buttons'][seat]
    diversity = len({token['color'] for token in buttons})
    rainbow = 0. if obs['rainbow'][seat] else 3. * (.45 ** (6 - diversity))
    return (score['buttons'] + score['cats'] + goal_potential + rainbow
            + _quilt_potential(board, 'color', buttons, obs['pattern_cats'], blanks)
            + _quilt_potential(board, 'pattern', obs['cats'][seat], obs['pattern_cats'], blanks))


@lru_cache(maxsize=32768)
def _habitat_opportunities(layout):
    edge_map = {(q, r): cascadia.edges(tile, rot) for q, r, tile, rot in layout}
    total = 0.
    for habitat in cascadia.HABITATS:
        unseen = {coord for coord, edges in edge_map.items() if habitat in edges}
        groups = []
        while unseen:
            start = min(unseen)
            unseen.remove(start)
            todo, size, frontier = [start], 0, set()
            while todo:
                src = todo.pop()
                size += 1
                for edge, dst in enumerate(cascadia.neighbors(src)):
                    if edge_map[src][edge] != habitat:
                        continue
                    if dst not in edge_map:
                        frontier.add(dst)
                    elif dst in unseen and edge_map[dst][(edge + 3) % 6] == habitat:
                        unseen.remove(dst)
                        todo.append(dst)
            groups.append((size, frontier))
        if not groups:
            continue
        main = max(range(len(groups)), key=lambda i: (groups[i][0], len(groups[i][1])))
        _, frontier = groups[main]
        total += .14 * min(5, len(frontier))
        # A shared frontier may join two existing corridors in one tile.
        total += .28 * max((size for i, (size, edge) in enumerate(groups)
                            if i != main and frontier & edge), default=0)
    return total


def _cascadia_value(obs, seat):
    score = obs['score_breakdown'][seat]
    left = 20 - obs['turns'][seat]
    if left <= 0:
        return float(score['total'])
    board = obs['boards'][seat]
    placed = cascadia.wildlife(board)
    occupied = {(c['q'], c['r']) for c in board}
    supports = defaultdict(set)
    for cell in board:
        if cell['animal'] is None:
            for animal in cascadia.TILES[cell['tile']]['supported_animals']:
                supports[animal].add((cell['q'], cell['r']))
    bears = {(q, r) for q, r, animal in placed if animal == 'bear'}
    bear_sites = supports['bear']
    pair_setup = 0.
    for q, r in bears:
        adj = cascadia.neighbors((q, r))
        if any(n in bears for n in adj):
            continue
        if any(n in bear_sites and sum(m in bears for m in cascadia.neighbors(n)) == 1 for n in adj):
            pair_setup += 1.45
        elif any(n not in occupied for n in adj):
            pair_setup += .65
    capacity = sum(.24 * min(2, len(sites)) for sites in supports.values())
    wildlife_potential = pair_setup + capacity
    corridor_potential = _habitat_opportunities(cascadia.geometry(board))
    return score['total'] + min(1., left / 3) * (wildlife_potential + corridor_potential)


@lru_cache(maxsize=32768)
def _quilt_cavities(board):
    empty = patchwork.FULL ^ board
    isolated, pairs, triples = 0, 0, 0
    while empty:
        comp = empty & -empty
        while True:
            expanded = comp | (patchwork.neighbors(comp) & empty)
            if expanded == comp:
                break
            comp = expanded
        empty ^= comp
        size = comp.bit_count()
        isolated += size == 1
        pairs += size == 2
        triples += size == 3
    return isolated, pairs, triples


def _patchwork_value(obs, seat):
    score = obs['score_breakdown'][seat]['total']
    board = int(obs['board_masks'][seat], 16)
    position = obs['positions'][seat]
    left = patchwork.END - position
    pending = obs['pending_events'] if obs['current_player'] == seat else ()
    waiting_income = sum(e in patchwork.INCOME for e in pending)
    if not left and not pending:
        return float(score)
    payments = sum(e > position for e in patchwork.INCOME) + waiting_income
    income = obs['income'][seat] * payments
    leather_left = sum(e > position for e in obs['leather']) + sum(e in patchwork.LEATHER for e in pending)
    isolated, pairs, triples = _quilt_cavities(board)
    cavities = 1.15 * max(0., isolated - .65 * leather_left) + .55 * pairs + .27 * triples
    packing = 0.
    if obs['bonus_owner'] is None:
        closest = patchwork.board_metrics(board)[1]
        packing = 6.5 * (closest / 49) ** 3
    spendable = .28 * min(obs['buttons'][seat], 12) * min(1., left / 20)
    # Reserve track time for future patches, including the option to advance
    # for buttons. Otherwise a shallow horizon overvalues long purchases.
    tempo = 1.55 * left
    return score + income + tempo + spendable + packing - cavities * min(1., left / 8)


VALUES = {
    'calico': _calico_value,
    'cascadia': _cascadia_value,
    'patchwork': _patchwork_value,
}


def value(game, obs, seat):
    """Estimate one player's future score from their visible board."""
    return float(VALUES[game](obs, seat))


def action_bias(game, obs, action):
    """Secondary root ordering when immediate score does not distinguish plans."""
    seat = obs['current_player']
    kind = action['type']
    if game == 'calico' and kind == 'place':
        board = obs['boards'][seat]
        cell = action['cell']
        placed = list(board)
        placed[cell] = obs['hand'][action['hand']]
        return .65 * sum(_quilt_goal_at(placed, i, g) - _quilt_goal_at(board, i, g)
                         for i, g in zip(calico.GOAL_INDICES, obs['goals'][seat])
                         if cell in calico.ADJ[i])
    if game == 'cascadia' and kind == 'place_tile':
        board = obs['boards'][seat]
        q, r = action['q'], action['r']
        lookup = {(c['q'], c['r']): c for c in board}
        edges = cascadia.edges(obs['pending_tile'], action['rotation'])
        kept = 0
        for side, neighbor in enumerate(cascadia.neighbors((q, r))):
            if neighbor in lookup:
                other = lookup[neighbor]
                kept += edges[side] == cascadia.edges(other['tile'], other['rotation'])[(side + 3) % 6]
        return .23 * kept
    if game == 'patchwork' and kind in ('buy', 'leather'):
        board = int(obs['board_masks'][seat], 16)
        if kind == 'leather':
            mask = 1 << (9 * action['y'] + action['x'])
        else:
            mask = patchwork.MASKS[action['patch'], action['orientation'], action['x'], action['y']]
        old = _quilt_cavities(board)
        new = _quilt_cavities(board | mask)
        return sum(weight * (a - b) for weight, a, b in zip((.44, .22, .08), old, new))
    return 0.
