"""Public project selection with trigger dividends for two-player Gizmos."""

from collections import Counter
import random
import time
from dataclasses import dataclass
from functools import lru_cache

from boardbench.families.games.gizmos import CARDS
from boardbench.families.planning_engines import _gizmos_gap
from boardbench.families.public_world import sampled_world
from boardbench.families.simulation import clone, step_legal, terminated


@dataclass(frozen=True)
class Layout:
    engine: float
    convert: float
    color: float
    file: float
    cost: float
    vp: float = 1.0
    final: float = 1.0
    research: float = 0.0


TRIGGER_GAIN = {
    "pick": 1.0,
    "random": 0.84,
    "vp": 0.65,
    "file": 0.25,
    "research": 0.44,
    "free_build": 1.5,
}


def remaining(obs):
    own = obs["built"]
    return min(
        min(16 - len(cards), 3.35 * (4 - sum(CARDS[c]["level"] == 3 for c in cards)))
        for cards in own
    )


def available(obs, seat):
    return [(c, "market") for row in obs["market"] for c in row] + [
        (c, "archive") for c in obs["archives"][seat]
    ]


def discount(obs, c, source, seat):
    limits = obs["limits"][seat]
    return limits.get("discount_" + source, 0) + limits["discount_level2"] * (c["level"] == 2)


@lru_cache(maxsize=4096)
def converter_units(built):
    return tuple(unit for cid in built for unit in CARDS[cid].get("converters", []))


def _yield(built, kind, *, color=None, source=None, level=None, disabled=frozenset()):
    gain = 0.0
    for cid in built:
        if cid in disabled:
            continue
        card = CARDS[cid]
        if card.get("trigger") != kind:
            continue
        if color is not None and "colors" in card and color not in card["colors"]:
            continue
        if "source" in card and source != card["source"]:
            continue
        if "level_filter" in card and level != card["level_filter"]:
            continue
        gain += TRIGGER_GAIN[card["effect"]] * card["amount"]
    return gain


class GizmosEngine:
    def __init__(self):
        self.options = Layout(3.9, 2.6, 2.4, 4.5, 0.7)

    def decide(self, obs, actions):
        if len(actions) == 1:
            return actions[0]
        values = self.ranks(obs, actions)
        return actions[max(range(len(actions)), key=values.__getitem__)]

    def ranks(self, obs, actions):
        seat = obs["player"]
        energy = tuple(obs["energy"][seat])
        room = obs["limits"][seat]["storage"] - sum(energy)
        built = tuple(obs["built"][seat])
        cards = available(obs, seat)
        disabled = frozenset(obs["used"] + obs["pending"])
        if obs["phase"] == "research_choose":
            cards += [(c, "research") for c in obs["research"]["cards"]]
        left = remaining(obs)
        horizon = 0.0 if obs["final_round"] else min(1.0, max(0.0, (left - 1.0) / 9.0))
        converters = converter_units(built)
        color_row = Counter(obs["energy_row"])
        prior = self.project(obs, seat, cards, built, converters, energy, color_row, horizon)
        return [
            self.rank(
                obs,
                a,
                seat,
                energy,
                room,
                built,
                disabled,
                cards,
                converters,
                color_row,
                horizon,
                prior,
            )
            for a in actions
        ]

    def card_value(self, obs, c, seat, energy, horizon):
        opts = self.options
        kind = c["kind"]
        if kind == "trigger":
            effect = c["effect"]
            flow = {
                "pick": 1.2,
                "random": 1.0,
                "vp": 0.32,
                "file": 0.20,
                "research": 0.26,
                "free_build": 1.5,
            }[effect] * c["amount"]
            trigger = c["trigger"]
            if trigger == "pick":
                flow *= 1.21 * (0.74 + 0.26 * (len(c.get("colors", ())) == 2))
            if trigger == "build":
                flow *= 1.1
            if trigger == "file":
                flow *= 0.70
            if c.get("source") == "archive":
                flow *= 0.55
            if "level_filter" in c:
                flow *= 0.62
            engine = opts.engine * flow
        elif kind == "converter":
            engine = (
                opts.convert
                * sum(
                    1.25 if u["source"] is None else 1.0 if u["type"] == "wild" else 0.83
                    for u in c["converters"]
                )
                / (1 + 0.2 * len(converter_units(tuple(obs["built"][seat]))))
            )
        elif kind == "upgrade":
            engine = (
                1.00 * c.get("storage", 0)
                + 0.23 * c.get("file", 0)
                + 0.16 * c.get("research", 0)
                + 0.7 * c.get("discount_archive", 0)
                + 0.9 * c.get("discount_level2", 0)
                + 0.20 * c.get("discount_research", 0)
            )
            engine += 0.25 * (sum(energy) >= obs["limits"][seat]["storage"])
        else:
            engine = 0.0
        if c.get("award") == "energy":
            points = sum(energy) + 1.6 * horizon
        elif c.get("award") == "vp":
            points = obs["vp"][seat] + 1.5 * horizon
        else:
            points = c["points"]
        return opts.vp * points + horizon * engine

    def project(self, obs, seat, cards, built, converters, energy, color_row, horizon):
        options = []
        for cid, source in cards:
            c = CARDS[cid]
            gap = _gizmos_gap(c, energy, converters, discount(obs, c, source, seat))
            color = c["color"]
            lag = 0.8 if color is not None and color_row[color] == 0 and gap > 0 else 0.0
            yield_ = self.card_value(obs, c, seat, energy, horizon)
            chain = _yield(built, "build", color=color, source=source, level=c["level"])
            options.append((yield_ + 1.4 * chain) / (1.0 + (gap + lag) * 0.7))
        options.sort(reverse=True)
        return sum(w * p for w, p in zip((1.0, 0.25, 0.08), options))

    def rank(
        self,
        obs,
        a,
        seat,
        energy,
        room,
        built,
        disabled,
        cards,
        converters,
        color_row,
        horizon,
        prior,
    ):
        opts = self.options
        kind = a["type"]
        if kind == "build":
            c = CARDS[a["card"]]
            post = tuple(e - p for e, p in zip(energy, a["pay"]))
            chain = _yield(
                built,
                "build",
                color=c["color"],
                source=a["source"],
                level=c["level"],
                disabled=disabled,
            )
            points = self.card_value(obs, c, seat, post, horizon)
            mult = 0.7 if horizon <= 0.1 else 1.0
            cost = opts.cost * sum(a["pay"]) * mult
            reward = 5.0 + points + 2.1 * chain - cost - 0.1 * len(a["converters"])
            if obs["final_round"]:
                return 5.0 + points + 0.4 * chain - cost
            closes = (
                len(built) == 15
                or c["level"] == 3
                and sum(CARDS[cid]["level"] == 3 for cid in built) == 3
            )
            if closes:
                advantage = obs["scores"][seat] + points - obs["scores"][1 - seat]
                if advantage > 1:
                    reward += opts.final * (4.0 if seat != obs["first_player"] else 2.0)
                elif advantage < -2:
                    reward -= opts.final * 7.0
            return reward
        if kind == "pick":
            color = a["color"]
            post = list(energy)
            post[color] += 1
            change = (
                self.project(obs, seat, cards, built, converters, post, color_row, horizon) - prior
            )
            triggers = _yield(built, "pick", color=color, disabled=disabled)
            awarded = sum(CARDS[c].get("award") == "energy" for c in built)
            return (
                0.6
                + opts.color * change
                + 2.65 * min(triggers, max(0, room - 1))
                + 0.24 * min(post[color], 3)
                + awarded
            )
        if kind == "file":
            c = CARDS[a["card"]]
            gap = _gizmos_gap(c, energy, converters, discount(obs, c, "archive", seat))
            eff = _yield(built, "file", disabled=disabled)
            value = self.card_value(obs, c, seat, energy, horizon)
            return (
                0.16 * value / (1 + gap)
                + opts.file * min(eff, max(0, room))
                - 0.25
                + 0.3 * (gap <= 1.0)
            )
        if kind == "activate":
            c = CARDS[a["card"]]
            effect = c["effect"]
            if effect in ("random", "pick"):
                capacity = min(c["amount"], room)
                return (0.1 if not capacity else 8.5 + capacity) + 0.3 * (effect == "pick")
            if effect == "vp":
                return 15.0
            if effect == "free_build":
                return 14.0
            return 10.0 + 0.2 * c["amount"]
        if kind == "research":
            if "bonus" in a:
                return 0.1 + opts.research
            return -2.0 + opts.research
        if kind == "return_research":
            return -0.01 * self.card_value(obs, CARDS[a["card"]], seat, energy, horizon)
        if kind == "research_pass":
            return -0.7
        if kind == "end_turn":
            return 0.0
        return -8.0


class GizmosTurnPolicy:
    def __init__(self, seat, seed):
        self.policy = GizmosEngine()
        self.seconds = 0.10
        self.rounds = 1
        self.turns = 2
        self.seat = seat
        self.rng = random.Random(seed)

    def evaluate(self, world):
        if terminated(world):
            winners = world.outcome()["winners"]
            return 0 if len(winners) != 1 else (75 if self.seat in winners else -75)
        obs = world.observe(self.seat)
        remaining_turns = remaining(obs)
        horizon = 0 if obs["final_round"] else min(1.0, max(0.0, (remaining_turns - 1.0) / 9.0))

        def side(seat):
            energy = obs["energy"][seat]
            built = tuple(obs["built"][seat])
            row = Counter(obs["energy_row"])
            options = self.policy.project(
                obs, seat, available(obs, seat), built, converter_units(built), energy, row, horizon
            )
            capacity = obs["limits"][seat]["storage"]
            engine = sum(
                self.policy.card_value(obs, CARDS[c], seat, energy, 1.0)
                - self.policy.card_value(obs, CARDS[c], seat, energy, 0.0)
                for c in built
            )
            resources = 0.6 * sum(energy) + 0.07 * sum(x * x for x in energy)
            return (
                obs["scores"][seat]
                + horizon * engine * 0.9
                + resources
                + 0.54 * options
                + 0.11 * len(built)
                + 0.2 * capacity
            )

        return side(self.seat) - 0.72 * side(1 - self.seat)

    def decide(self, env):
        legal = env.legal_actions(self.seat)
        obs = env.observe(self.seat)
        if len(legal) < 2 or obs["phase"] not in ("main", "research_choose"):
            return self.policy.decide(obs, legal)
        start = time.process_time()
        deadline = start + self.seconds
        scores = self.policy.ranks(obs, legal)
        ordered = sorted(range(len(legal)), key=scores.__getitem__, reverse=True)
        seen = set()
        candidates = []
        for i in ordered:
            a = legal[i]
            key = (a["type"], a.get("card"), a.get("color"), a.get("level"))
            if key in seen:
                continue
            seen.add(key)
            candidates.append(i)
            if len(candidates) >= 5:
                break
        if len(candidates) < 2:
            return legal[ordered[0]]
        n0 = sum(obs["turns"])
        completed = 0
        sums = [0.0] * len(candidates)
        for _ in range(self.rounds):
            if time.process_time() > deadline:
                break
            try:
                world = sampled_world(env, self.seat, self.rng.getrandbits(63), verify=True)
            except ValueError:
                break
            # Older public history has already been conditioned on by the sampler.
            world.state["history"] = []
            group = []
            for i in candidates:
                branch = clone(world)
                actions = branch.legal_actions(self.seat)
                if legal[i] not in actions:
                    break
                step_legal(branch, actions, actions.index(legal[i]))
                for _ in range(30):
                    if time.process_time() > deadline:
                        break
                    if terminated(branch) or sum(branch.state["turns"]) >= n0 + self.turns:
                        group.append(self.evaluate(branch))
                        break
                    actor = branch.current_player
                    actions = branch.legal_actions(actor)
                    if not actions:
                        break
                    a = self.policy.decide(branch.observe(actor), actions)
                    step_legal(branch, actions, actions.index(a))
                if len(group) != candidates.index(i) + 1:
                    break
            if len(group) != len(candidates):
                break
            sums = [a + b for a, b in zip(sums, group)]
            completed += 1
        if not completed:
            return legal[ordered[0]]
        best = max(
            range(len(candidates)), key=lambda j: sums[j] / completed + 0.10 * scores[candidates[j]]
        )
        return legal[candidates[best]]
