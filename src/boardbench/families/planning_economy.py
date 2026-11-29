"""Public-state leaf values and tactical priors for economic games."""

from collections import Counter
from functools import lru_cache

from .games import century_a_new_world as new_world
from .games import century_spice_road as spice_road
from .games import stone_age, targi


def _inventory(resources, weights, limits):
    # Extra cubes have diminishing value once several future payments are covered.
    return sum(w * (min(n, cap) + .24 * max(0, n - cap))
               for n, w, cap in zip(resources, weights, limits))


def _order_options(resources, offers):
    """Value the best feasible routes to distinct orders, not just cube tiers."""
    options = []
    for cost, points in offers:
        # Missing expensive tiers are harder to reproduce than cheap cubes.
        gap = sum(max(0, n - have) * cost_weight
                  for n, have, cost_weight in zip(cost, resources, (1., 1.4, 1.9, 2.4)))
        options.append(points / (1.8 + gap))
    options.sort(reverse=True)
    return (.48 * options[0] if options else 0.) + (.12 * options[1] if len(options) > 1 else 0.)


def _spice_coin(obs, slot):
    if slot == 0 and obs['gold']:
        return 3
    if obs['silver'] and slot == int(bool(obs['gold'])):
        return 1
    return 0


@lru_cache(maxsize=8192)
def _merchant_options(cards):
    """Engine quality measured by conversions on modest, attainable inputs."""
    qualities = []
    for cid in cards:
        card = spice_road.MERCHANTS[cid]
        if card['kind'] == 'produce':
            quality = sum(n * w for n, w in zip(card['gain'], (1., 1.55, 2.1, 2.65)))
        elif card['kind'] == 'upgrade':
            quality = .82 * card['steps']
        else:
            cost = sum(n * w for n, w in zip(card['input'], (1., 1.55, 2.1, 2.65)))
            added = sum(n * w for n, w in zip(card['output'], (1., 1.55, 2.1, 2.65)))
            quality = max(0., added - cost) * (1.22 if sum(card['input']) <= 2 else .82)
        qualities.append(quality)
    return sum(discount * max(0., quality - 1.0)
               for discount, quality in zip((1., .75, .55, .35, .2), sorted(qualities, reverse=True)))


def _spice_value(obs, seat):
    r = obs['resources'][seat]
    # The search normally supplies the seat's public observation. Preserve a
    # meaningful estimate if asked to score the opponent from the same view.
    own = obs['player'] == seat
    horizon = max(0., min(1., (6 - max(obs['claimed_counts'])) / 4))
    if obs['final_round']:
        horizon = 0.
    if own:
        secured = sum(spice_road.ORDERS[c]['points'] for c in obs['claimed'])
    else:
        # Claimed orders and the order in which they disappeared are public:
        # a claim includes its card identity in the history action.
        secured = sum(spice_road.ORDERS[e['action']['card']]['points']
                      for e in obs['history'] if e['player'] == seat and e['action']['type'] == 'claim')
    gold, silver = obs['coins'][seat]
    inventory = _inventory(r, (.76, 1.3, 1.8, 2.3), (4, 3, 3, 2))
    ready = obs['hand'] if own else ()
    used = obs['played'][seat]
    engine = _merchant_options(tuple(sorted([*ready, *used])))
    offers = [(spice_road.ORDERS[c]['cost'], spice_road.ORDERS[c]['points'] + _spice_coin(obs, i))
              for i, c in enumerate(obs['order_market'])]
    return (secured + 3 * gold + silver + sum(r[1:])
            + horizon * (inventory - sum(r[1:]) + _order_options(r, offers)
                         + .85 * engine + .19 * min(5, len(ready))
                         - .75 * max(0, sum(r) - 10)))


def _new_world_value(obs, seat):
    p = obs['players'][seat]
    cards = [new_world.CARDS[c] for c in p['cards']]
    secured = (sum(c['vp'] for c in cards)
               + sum(new_world.bonus_value(b, p) for b in p['bonuses'])
               + sum(new_world.EXPLORATIONS[t]['value'] for t in p['explorations']
                     if new_world.EXPLORATIONS[t]['kind'] == 'points'))
    r = p['resources']
    horizon = max(0., min(1., (8 - max(len(x['cards']) for x in obs['players'])) / 5))
    if obs['final_round']:
        horizon = 0.
    production = Counter(c['target'] for c in cards if c['ability'] == 'tool')
    discounts = Counter(c['target'] for c in cards if c['ability'] == 'help')
    engine = (1.0 * (5 - p['reserve'])
              + sum(1.45 * min(2, n) for n in production.values())
              + sum(1.05 * min(2, n) for n in discounts.values()))
    offers = [(new_world.CARDS[c]['cost'], new_world.CARDS[c]['vp'])
              for c in obs['market'] if c is not None]
    inventory = _inventory(r, (.7, 1.25, 1.75, 2.25), (4, 3, 3, 2))
    return (secured + sum(r[1:]) + horizon * (
        inventory - sum(r[1:]) + _order_options(r, offers) + engine
        + .38 * min(6, p['available']) - .65 * max(0, sum(r) - 10)))


def _stone_value(obs, seat):
    p = obs['players'][seat]
    known = p['cards']
    points = stone_age.final_breakdown(p)['total'] if known is not None else (
        p['points'] + sum(p['resources']) + 3.5 * p['card_count'])
    # Exhaustion of either building stack ends the game. The civilization
    # deck is a second clock and can matter in card-heavy lines.
    stacks = [n for n in obs['building_stack_sizes'] if n > 0]
    horizon = min(5., min(stacks, default=0) * 1.25, obs['card_deck_size'] * .32 + .5)
    if obs['terminated'] or any(n == 0 for n in obs['building_stack_sizes']):
        horizon = 0.
    food_need = max(0, p['population'] - p['agriculture'])
    food_stock = max(0, p['food'])
    expected_hunt = 1.55 * obs['placements']['hunt'][seat]
    shortage = max(0., food_need - food_stock - expected_hunt)
    tool_power = sum(t['value'] for t in p['tools'])
    # New population is more useful when it will be fed without spending workers.
    engine = (1.05 * (p['population'] - 5)
              + .72 * min(p['agriculture'], p['population'])
              + .38 * tool_power)
    stock = (_inventory(p['resources'], (2.1, 2.55, 3., 3.4), (5, 4, 4, 3))
             - sum(p['resources']))
    remaining_work = sum(
        max(0., (3.5 * obs['placements'][r][seat] - .5 * (d - 1)) / d) * (d * .54)
        for r, d in zip(stone_age.RESOURCES, stone_age.VALUES) if obs['placements'][r][seat])
    # A cutoff may land between placing workers and resolving them. Carry a
    # conservative portion of booked work into the leaf estimate.
    placements = obs['placements']
    remaining_work += min(1., horizon) * (
        1.4 * placements['field'][seat] * (p['agriculture'] < p['population'])
        + 1.15 * placements['hut'][seat] * (p['population'] < 10)
        + .8 * placements['tool'][seat] * (tool_power < 12))
    stock_count = sum(p['resources'])
    for slot, cid in enumerate(obs['market']):
        if cid is not None and placements[f'card{slot}'][seat] and stock_count > slot:
            remaining_work += 1.2
    for slot, bid in enumerate(obs['buildings']):
        if bid is not None and placements[f'building{slot}'][seat]:
            building = stone_age.BUILDINGS[bid]
            if building['kind'] == 'fixed':
                playable = all(have >= cost for have, cost in zip(p['resources'], building['cost']))
            else:
                playable = stock_count >= building['minimum'] and (
                    building['kinds'] is None or sum(n > 0 for n in p['resources']) >= building['kinds'])
            remaining_work += 2.1 * playable
    pending = obs['pending'] or {}
    if obs['phase'] == 'roll' and obs['current_player'] == seat:
        divisor = 2 if pending['resource'] == 'food' else stone_age.VALUES[
            stone_age.RESOURCES.index(pending['resource'])]
        rolled = sum(pending['dice']) // divisor
        if pending['resource'] == 'food':
            shortage = max(0., shortage - rolled)
        else:
            remaining_work += .54 * divisor * rolled
    return (points + horizon * engine + min(1., horizon) * (
        stock + .38 * min(food_stock + expected_hunt, food_need * 2)
        - 1.2 * min(shortage, sum(p['resources']))
        - min(9., 2.5 * max(0., shortage - sum(p['resources']) - .6 * p['unplaced']))
        + remaining_work + 1.5 * len(p['deferred']) + .24 * sum(
            t['value'] for t in p['tools'] if not t['used'])
        + .43 * sum(stone_age.CARDS[c]['effect']['amount'] for c in p['one_use'])))


def _row_potential(rows):
    score = 0.
    for row in rows:
        if not 0 < len(row) < 4:
            continue
        distinct = len({targi.TRIBES[c]['kind'] for c in row})
        if distinct == 1:
            score += (.0, .24, .95, 2.15)[len(row)]
        elif distinct == len(row):
            score += (.0, .0, .42, .95)[len(row)]
    return score


_PERMANENT_EFFECT = {
    'robber_placement': 1.3,
    'raid_immunity': 1.25,
    'raid_point': .8,
    'bonus_salt': 1.1,
    'bonus_pepper': 1.1,
    'bonus_dates': 1.1,
    'no_goods': .65,
    'trader_discount': .6,
    'hand_surcharge': .35,
    'noble_discount': .35,
}


def _targi_offer_value(slot, p):
    card_id = slot['card']
    if card_id is None:
        return 0.
    if slot['kind'] == 'goods':
        card = targi.GOODS[card_id]
        return .6 if card is None else .48 * sum(card[:3]) + 1.1 * card[3] + card[4]
    card = targi.TRIBES[card_id]
    resources = [*p['resources'][:3], p['resources'][3] + p['bank_gold']]
    deficit = min(sum(max(0, need - have) for need, have in zip(cost, resources))
                  for cost in card['costs'])
    # The actual build resolves all discounts and payments in the engine.
    # Partial readiness here keeps turns with a viable resource route alive.
    return (.85 + .29 * card['vp']) / (1 + 1.25 * deficit)


def _targi_value(obs, seat):
    p, q = obs['players'][seat], obs['players'][1-seat]
    remaining = min(16 - obs['robber'], 2 * (12 - max(len(targi.displayed(p)), len(targi.displayed(q)))))
    horizon = max(0., min(1., remaining / 6))
    stock = _inventory(p['resources'], (.67, .67, .67, 1.6), (3, 3, 3, 2))
    effects = targi.effects(p)
    # Completed cards already contribute their printed VP and all achieved
    # row bonuses. Add only future conversion possibilities.
    bank = min(2, p['bank_gold']) * 1.15
    engine = sum(_PERMANENT_EFFECT.get(e, .7 if e.startswith('discount_') else 0.) for e in effects)
    reserve = p['reserve']
    reserve_bonus = .35 * targi.TRIBES[reserve]['vp'] if reserve is not None and targi.payments(
        p, reserve, 'noble') else 0.
    markers = targi.intersections(p['pawns']) if obs['phase'] == 'place' else p['markers']
    queued = .65 * sum(_targi_offer_value(obs['center'][i], p) for i in markers)
    queued += .36 * sum(targi.BORDER[b] in targi.RESOURCE_NAMES for b in p['pawns'])
    if obs['phase'] == 'tribe' and obs['current_player'] == seat:
        queued += .65 * _targi_offer_value(dict(kind='tribe', card=obs['pending']['card']), p)
    return (float(obs['score_breakdown'][seat]['total'])
            + horizon * (stock + bank + engine + _row_potential(p['rows']) + reserve_bonus)
            + queued)


_VALUES = {
    'century_spice_road': _spice_value,
    'century_a_new_world': _new_world_value,
    'stone_age': _stone_value,
    'targi': _targi_value,
}


def value(game, obs, seat):
    """Estimate remaining economic value from the supplied public view."""
    return float(_VALUES[game](obs, seat))


def action_bias(game, obs, action):
    """Small move-order prior; exact transitions and scores remain in the game."""
    seat, typ = obs['player'], action['type']
    if game == 'century_spice_road':
        if typ == 'claim':
            cost = spice_road.ORDERS[action['card']]['cost']
            rival = obs['resources'][1-seat]
            slot = obs['order_market'].index(action['card'])
            return .75 * _spice_coin(obs, slot) + .65 * all(a >= b for a, b in zip(rival, cost))
        if typ == 'acquire':
            return .6 * _merchant_options((action['card'],)) - .19 * sum(action['payment'])
    elif game == 'century_a_new_world' and typ == 'work':
        p = obs['players'][seat]
        loc = new_world.LOCATIONS[action['location']]
        occupied = obs['occupation'][action['location']]
        workers = new_world.location_cost(loc, occupied, p)
        # After spending the last worker, a rest is effectively forced.
        return -.6 * (p['available'] <= workers) - .14 * workers
    elif game == 'stone_age' and typ == 'place':
        p = obs['players'][seat]
        loc = action['location']
        n = action['count']
        if loc == 'field':
            return .85 if p['agriculture'] < p['population'] else -.55
        if loc == 'hut':
            return .65 if p['agriculture'] + p['food'] >= p['population'] + 1 else -.25
        if loc == 'hunt':
            needs = max(0, p['population'] - p['food'] - p['agriculture'])
            return .48 * min(needs, n * 1.55)
        if loc.startswith('card'):
            cost = int(loc[4:]) + 1
            reserved = sum(i + 1 for i in range(4) if obs['placements'][f'card{i}'][seat])
            return .45 if sum(p['resources']) >= cost + reserved else -.35
    elif game == 'targi':
        p = obs['players'][seat]
        if typ == 'build':
            old = p['rows'][action['row']]
            card = targi.TRIBES[action['card']]
            kinds = [targi.TRIBES[c]['kind'] for c in old] + [card['kind']]
            if len(kinds) == 4:
                return 1.2 if len(set(kinds)) == 1 else .65 if len(set(kinds)) == 4 else 0.
            return .25 * (len(set(kinds)) in (1, len(kinds)))
        if typ == 'trade':
            after = list(p['resources'])
            after[action['give']] -= action['rate']
            after[action['take']] += 1
            weights, limits = (.67, .67, .67, 1.6), (3, 3, 3, 2)
            return .7 * (_inventory(after, weights, limits)
                         - _inventory(p['resources'], weights, limits))
    return 0.
