"""Calico whole-turn tile sequencing from the market and the retained hand."""

from functools import lru_cache

from boardbench.families.games import calico as game


@lru_cache(maxsize=32768)
def _goal_probability(counts, goal):
    shape = tuple(sorted(filter(None, counts), reverse=True))
    probability = game.completion_probability(shape, goal)
    windows = 1 + min(6, 2 * (6 - sum(counts)))
    return 1 - max(0., 1 - min(1., probability)) ** windows


def _goal_value(colors, patterns, goal):
    color = _goal_probability(tuple(colors), goal)
    pattern = _goal_probability(tuple(patterns), goal)
    score = game.GOALS[goal]
    return score['single'] * (color + pattern) + (score['double'] - 2 * score['single']) * color * pattern


def _attribute(face, color):
    return face // 6 if color else face % 6


class _Quilt:
    def __init__(self, board, goals, buttons, cats, pattern_cats):
        self.board, self.goals = tuple(board), tuple(goals)
        self.buttons, self.cats = tuple(buttons), tuple(cats)
        self.pattern_cats = pattern_cats
        self.empty = tuple(cell for cell in range(22) if board[cell] == -1)
        self.colors = {kind for kind, _ in buttons}
        self.labels = []
        for color, marked in ((True, {i for _, i in buttons}), (False, {i for _, i in cats})):
            remaining = {cell for cell, face in enumerate(board) if face >= 0}
            groups = {}
            while remaining:
                source = min(remaining)
                cells = game.component(board, source, 'color' if color else 'pattern')
                frontier = frozenset(n for cell in cells for n in game.ADJ[cell] if board[n] == -1)
                item = source, len(cells), frontier, bool(cells & marked), _attribute(board[source], color)
                groups.update((cell, item) for cell in cells)
                remaining.difference_update(cells)
            self.labels.append(groups)
        self.goal_states = []
        for cell, goal in zip(game.GOAL_INDICES, self.goals):
            if goal is None:
                continue
            faces = [board[n] for n in game.ADJ[cell] if board[n] >= 0]
            colors = [sum(face // 6 == k for face in faces) for k in range(6)]
            patterns = [sum(face % 6 == k for face in faces) for k in range(6)]
            self.goal_states.append((cell, goal, colors, patterns, _goal_value(colors, patterns, goal)))
        self.evals = {}

    @classmethod
    def from_observation(cls, observation, side):
        return cls(observation['boards'][side], observation['goals'][side] or (None,) * 3,
                   tuple((b['color'], b['cell']) for b in observation['buttons'][side]),
                   tuple((c['pattern'], c['cell']) for c in observation['cats'][side]),
                   tuple(observation['pattern_cats']))

    def target(self, feature, color):
        if color:
            return 3, 3
        cat = game.CATS[self.pattern_cats[feature]]
        return cat['size'], cat['points']

    def preparation(self, size, frontier, awarded, feature, color):
        threshold, points = self.target(feature, color)
        need = max(1, threshold - size)
        if awarded or not frontier or need > len(self.empty):
            return 0.
        return points * .46 ** need * min(1., .65 + .13 * len(frontier))

    def group_gain(self, face, cell, color):
        value = _attribute(face, color)
        threshold, points = self.target(value, color)
        layer = self.labels[0 if color else 1]
        touched = {layer[n] for n in game.ADJ[cell] if n in layer}
        homes = [g for g in touched if g[4] == value]
        size = 1 + sum(g[1] for g in homes)
        used = any(g[3] for g in homes)
        earns = size >= threshold and not used
        openings = ({n for n in game.ADJ[cell] if self.board[n] == -1}
                    | {n for item in homes for n in item[2]}) - {cell}
        future = self.preparation(size, openings, used or earns, value, color)
        for _, size, frontier, covered, feature in touched:
            future -= self.preparation(size, frontier, covered, feature, color)
            if feature != value and cell in frontier:
                future += self.preparation(size, frontier - {cell}, covered, feature, color)
        immediate = points * earns
        if color and earns and value not in self.colors:
            immediate += 3 if len(self.colors) == 5 else .065 * 2 ** len(self.colors)
        return immediate + future, earns

    def evaluate(self, face, cell):
        key = face, cell
        if key not in self.evals:
            goal_gain = 0.
            for goal_cell, goal, colors, patterns, prior in self.goal_states:
                if cell in game.ADJ[goal_cell]:
                    x, y = colors.copy(), patterns.copy()
                    x[face // 6] += 1
                    y[face % 6] += 1
                    goal_gain += _goal_value(x, y, goal) - prior
            color_gain, button = self.group_gain(face, cell, True)
            pattern_gain, cat = self.group_gain(face, cell, False)
            self.evals[key] = color_gain + pattern_gain + 1.27 * goal_gain, button, cat
        return self.evals[key]

    def place(self, face, cell, button, cat):
        board = list(self.board)
        board[cell] = face
        return _Quilt(board, self.goals,
                      self.buttons + (((face // 6, cell),) if button else ()),
                      self.cats + (((face % 6, cell),) if cat else ()),
                      self.pattern_cats)

    def rank(self, hand):
        return sorted(((self.evaluate(face, cell), index, cell)
                       for index, face in enumerate(hand) for cell in self.empty),
                      key=lambda row: row[0][0], reverse=True)

    def best(self, faces):
        return max((self.evaluate(face, cell)[0] for face in set(faces) for cell in self.empty),
                   default=0.)


class CalicoSequencePolicy:
    """Plan the current placement and the best compatible next retained tile."""

    def decide(self, observation, legal_actions):
        if len(legal_actions) == 1:
            return legal_actions[0]
        seat = observation['current_player']
        board = _Quilt.from_observation(observation, seat)
        phase = observation['phase']
        if phase == 'goals':
            def goal_value(action):
                chosen = _Quilt(board.board, action['goals'], (), (), board.pattern_cats)
                return sum(state[-1] for state in chosen.goal_states)
            return max(legal_actions, key=goal_value)
        hand, market = observation['hand'], observation['market']
        if phase == 'draft':
            if not board.empty:
                return legal_actions[0]
            rival = _Quilt.from_observation(observation, 1 - seat)
            rival_values = [rival.best([face]) for face in market]
            values = []
            for slot, face in enumerate(market):
                hand_after = hand + [face]
                extra_market = [tile for i, tile in enumerate(market) if i != slot]
                local = board.best([face])
                paths = []
                if len(board.empty) > 1:
                    for (score, button, cat), index, cell in board.rank(hand_after)[:3]:
                        after = board.place(hand_after[index], cell, button, cat)
                        held = hand_after[1 - index]
                        reserve = after.best([held])
                        fallback = sum(after.best([tile, held]) for tile in extra_market) / len(extra_market)
                        paths.append(score + .68 * reserve + .22 * fallback)
                own_value = .72 * max(paths) + .28 * local if paths else local
                blocking = max(0., rival_values[slot]
                               - max(value for i, value in enumerate(rival_values) if i != slot))
                values.append(own_value + .16 * blocking)
            return max(legal_actions, key=lambda action: values[action['slot']])
        ranked = board.rank(hand)
        _, index, location = ranked[0]
        if len(board.empty) > 1:
            best = float('-inf')
            for (score, button, cat), i, cell in ranked[:11]:
                after = board.place(hand[i], cell, button, cat)
                follow = after.best([hand[1 - i]] + market)
                reserve = after.best([hand[1 - i]])
                value = score + .82 * (.85 * follow + .15 * reserve)
                if value > best:
                    best, index, location = value, i, cell
        return dict(type='place', hand=index, cell=location)
