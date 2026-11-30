"""Deck-building purchase policies for Dominion's fixed First Game kingdom."""

from collections import Counter
from dataclasses import dataclass

from boardbench.families.games.dominion import CARDS


@dataclass(frozen=True)
class Economy:
    smithy: int = 0
    militia: int = 0
    market: int = 0
    moat: int = 0
    merchant: int = 0
    duchy: int = 4
    estate: int = 2
    silver_cap: int = 99
    mine: int = 0
    village: int = 0
    timing: bool = False
    market_gold: int = 1
    early_moat: bool = False
    terminal_limit: int = 99
    early_silver: int = 0
    green_margin: int = 0
    merchant_silver: int = 2


CANTRIPS = {"village": 30, "market": 29, "merchant": 28, "cellar": 27}
TREASURES = frozenset(("copper", "silver", "gold"))


def counts(obs):
    decks = [Counter(copper=7, estate=3), Counter(copper=7, estate=3)]
    for e in obs["history"]:
        if e["event"] == "gain":
            decks[e["player"]][e["card"]] += 1
        elif e["event"] == "trash":
            decks[e["player"]][e["card"]] -= 1
    return decks


def points(deck):
    return sum(CARDS[c].get("points", 0) * n for c, n in deck.items())


def endgame_reward(obs, action, deck, rival):
    card = action.get("card")
    if card is None:
        close = not obs["supply"]["province"] or sum(x == 0 for x in obs["supply"].values()) >= 3
    else:
        close = (
            not obs["supply"]["province"]
            or obs["supply"][card] == 1
            and (card == "province" or sum(x == 0 for x in obs["supply"].values()) >= 2)
        )
    if not close:
        return None
    i = obs["player"]
    mine = (points(deck) + CARDS.get(card, {}).get("points", 0), -obs["players"][i]["turns"] - 1)
    theirs = (points(rival), -obs["players"][1 - i]["turns"])
    return 1 if mine > theirs else 0 if mine == theirs else -1


class DominionThresholdPolicy:
    def __init__(self):
        self.options = Economy(smithy=1, silver_cap=4, duchy=4, estate=2)

    def decide(self, obs, actions):
        if len(actions) == 1:
            return actions[0]
        phase = obs["phase"]
        i = obs["player"]
        hand = obs["players"][i]["hand"]
        if phase == "treasure":
            # All treasure should be played. Merchant bonuses attach to the first silver.
            return max(
                actions, key=lambda a: {"gold": 5, "silver": 4, "copper": 3}.get(a.get("card"), 0)
            )
        if phase == "reaction":
            return max(actions, key=lambda a: a["type"] == "reveal_moat")
        if phase not in ("buy", "gain"):
            return max(actions, key=lambda a: self.position(obs, a, hand))
        mine, theirs = counts(obs)
        if i:
            mine, theirs = theirs, mine
        return max(actions, key=lambda a: self.purchase(obs, a, mine, theirs))

    def position(self, obs, action, hand):
        card = action.get("card")
        phase = obs["phase"]
        spec = CARDS.get(card, {})
        if phase == "action":
            if card in CANTRIPS:
                return CANTRIPS[card]
            if card is None:
                return 0
            coins = sum(CARDS[c].get("coins", 0) for c in hand)
            return {
                "militia": 12 + 5 * (coins in (3, 4, 6, 7) and obs["supply"]["province"] > 0),
                "smithy": 14,
                "moat": 10,
                "mine": 9 if "silver" in hand else 7,
                "remodel": 7,
                "workshop": 6,
            }.get(card, -1)
        if phase == "militia_discard":
            if "victory" in spec["types"] or "curse" in spec["types"]:
                return 20
            if card in CANTRIPS:
                return -2
            if "action" in spec["types"]:
                return (
                    5
                    if sum(c not in CANTRIPS and "action" in CARDS[c]["types"] for c in hand) > 1
                    else -1
                )
            return 2 - spec.get("coins", 0)
        if phase == "cellar":
            return (
                5
                if card and ("victory" in spec["types"] or "curse" in spec["types"])
                else 0
                if card is None
                else -1
            )
        if phase == "mine":
            return {"silver": 4, "copper": 3, None: 0, "gold": -1}[card]
        if phase == "remodel":
            if obs["supply"]["province"] <= 3 and card == "gold":
                return 35
            return {"curse": 30, "estate": 15, "copper": 9, "gold": -5}.get(card, 4)
        return 0

    def purchase(self, obs, action, mine, theirs):
        opts = self.options
        c = action.get("card")
        closing = endgame_reward(obs, action, mine, theirs)
        if closing == 1:
            return 1000
        if closing == 0:
            return 75
        if closing == -1 and c is not None:
            return -100
        if c is None:
            return -0.001 * CARDS.get(action.get("discard_top"), {}).get("cost", 0)
        p = obs["supply"]["province"]
        ours, other = points(mine), points(theirs)
        low = sum(sorted(obs["supply"].values())[:3])
        bonus = float(opts.timing and other >= ours + 4 and p <= 5)
        green_delta = opts.green_margin * (1 if other >= ours - 2 else 0)
        terminal_count = mine["smithy"] + mine["militia"] + mine["mine"] + mine["moat"]
        terminal_space = terminal_count < opts.terminal_limit
        turn = obs["players"][obs["player"]]["turns"]
        finance = mine["silver"] + mine["gold"] + mine["market"]
        if c == "province":
            return 100
        if c == "duchy":
            return 72 if p <= opts.duchy + bonus + green_delta or low <= 3 else -2
        if c == "estate":
            return 65 if p <= opts.estate + bonus + max(0, green_delta - 1) or low <= 2 else -3
        if c == "gold":
            return 55
        if c == "market":
            return (
                62
                if opts.market_gold <= mine["gold"] and mine[c] < opts.market and p > opts.duchy
                else 34
            )
        if c == "militia":
            return 63 if terminal_space and mine[c] < opts.militia and p >= 4 else 15
        if c == "smithy":
            return (
                64
                if terminal_space
                and mine[c] < opts.smithy
                and p >= 4
                and (not mine[c] or sum(mine.values()) >= 17)
                else 15
            )
        if c == "mine":
            return (
                59
                if terminal_space and mine[c] < opts.mine and mine["silver"] >= 1 and p >= 5
                else 7
            )
        if c == "village":
            return (
                46
                if mine[c] < opts.village and mine["smithy"] + mine["militia"] > 1 and p >= 4
                else -1
            )
        if c == "merchant":
            return (
                49
                if mine[c] < opts.merchant and opts.merchant_silver <= mine["silver"] and p >= 4
                else 20
            )
        if c == "moat":
            return (
                43
                if (terminal_space or opts.early_moat and turn < 3)
                and mine[c] < opts.moat
                and (theirs["militia"] > 0 or opts.early_moat and turn < 3)
                and p >= 4
                else -1
            )
        if c == "silver":
            return 68 if finance < opts.early_silver else 42 if mine[c] < opts.silver_cap else -1
        if c == "copper" and obs["gain_destination"] == "hand" and action["type"] == "gain":
            return 1
        return -12
