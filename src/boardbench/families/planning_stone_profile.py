"""Public-state economy estimates used by the Stone Age round planner."""

from .games import stone_age


def _inventory(resources, weights, limits):
    # Extra cubes have diminishing value once several future payments are covered.
    return sum(w * (min(n, cap) + .24 * max(0, n - cap))
               for n, w, cap in zip(resources, weights, limits))


def _stone_horizon(obs):
    if obs['terminated']:
        return 0.
    # Either building stack or failure to refill civilization ends the game.
    return min(5., min(obs['building_stack_sizes']) * 1.25, obs['card_deck_size'] * .32 + .5)


def _stone_cards(obs, seat):
    visible = obs['players'][seat]['cards']
    if visible is not None:
        return visible
    # The market purchase is public even if the resulting hand is obscured.
    # Only private bonus draws are unidentified.
    return [e['card'] for e in obs['public_history']
            if e['type'] == 'card_acquired' and e['player'] == seat]


def _stone_growth(p, horizon):
    tools = sum(t['value'] for t in p['tools'])
    return {
        'farmers': min(.55 * horizon, max(0, p['population'] + 1 - p['agriculture'])),
        'toolmakers': min(.72 * horizon, 12 - tools),
        'builders': .34 * horizon,
        'shamans': min(.22 * horizon, 10 - p['population']),
    }


def _stone_card_premium(p, card, horizon):
    bottom = stone_age.CARDS[card]['bottom']
    if bottom['kind'] == 'culture':
        return 0.
    return bottom['count'] * _stone_growth(p, horizon)[bottom['stat']]


def _stone_value(obs, seat):
    p = obs['players'][seat]
    known = _stone_cards(obs, seat)
    points = stone_age.final_breakdown(dict(p, cards=known))['total']
    points += 3.5 * max(0, p['card_count'] - len(known))
    horizon = _stone_horizon(obs)
    food_need = max(0, p['population'] - p['agriculture'])
    food_stock = max(0, p['food'])
    expected_hunt = 1.55 * obs['placements']['hunt'][seat]
    shortage = max(0., food_need - food_stock - expected_hunt)
    tool_power = sum(t['value'] for t in p['tools'])
    # Tools compound with future rolls and agriculture frees workers from
    # hunting. Extra population pays a recurring feeding cost.
    engine = (.83 * (p['population'] - 5)
              + 1.30 * min(p['agriculture'], p['population'])
              + 1.12 * tool_power)
    _, multipliers = stone_age.card_totals(known)
    projected = sum(multipliers[stat] * gain for stat, gain in _stone_growth(p, horizon).items())
    stock = (_inventory(p['resources'], (2.1, 2.55, 3., 3.4), (5, 4, 4, 3))
             - sum(p['resources']))
    remaining_work = sum(
        max(0., (3.5 * obs['placements'][r][seat] - .5 * (d - 1)) / d) * (d * .54)
        for r, d in zip(stone_age.RESOURCES, stone_age.VALUES) if obs['placements'][r][seat])
    # A cutoff may land between placing workers and resolving them. Carry a
    # conservative portion of booked work into the leaf estimate.
    placements = obs['placements']
    if obs['phase'] == 'place':
        remaining_work += 1.4 * p['unplaced']
    remaining_work += min(1., horizon) * (
        (1.35 * horizon + multipliers['farmers']) * placements['field'][seat]
        * (p['agriculture'] < p['population'])
        + (.72 * horizon + multipliers['shamans']) * placements['hut'][seat]
        * (p['population'] < 10)
        + (1.25 * horizon + multipliers['toolmakers']) * placements['tool'][seat]
        * (tool_power < 12))
    stock_count = sum(p['resources'])
    for slot, cid in enumerate(obs['market']):
        if cid is not None and placements[f'card{slot}'][seat] and stock_count > slot:
            premium = _stone_card_premium(p, cid, horizon)
            # Credit a reserved card without assuming its payment is free.
            card_value = stone_age.public_card_value(dict(p, cards=known), cid)
            remaining_work += .36 * max(0., card_value + premium - 2.4 * (slot + 1))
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
    return (points + projected + horizon * engine + min(1., horizon) * (
        stock + .38 * min(food_stock + expected_hunt, food_need * 2)
        - 1.2 * min(shortage, sum(p['resources']))
        - min(9., 2.5 * max(0., shortage - sum(p['resources']) - .6 * p['unplaced']))
        + remaining_work + 1.5 * len(p['deferred']) + .24 * sum(
            t['value'] for t in p['tools'] if not t['used'])
        + .43 * sum(stone_age.CARDS[c]['effect']['amount'] for c in p['one_use'])))


def _stone_action_bias(obs, action):
    seat, typ = obs['player'], action['type']
    p = obs['players'][seat]
    horizon = _stone_horizon(obs)
    if typ == 'buy_card':
        card = obs['pending']['card']
        return .65 * _stone_card_premium(p, card, horizon)
    if typ != 'place':
        return 0.
    loc, n = action['location'], action['count']
    if loc == 'tool':
        room = 12 - sum(t['value'] for t in p['tools'])
        return .94 * horizon if room else -4.
    if loc == 'field':
        room = min(10, p['population'] + 1) - p['agriculture']
        return .60 * horizon if room > 0 else -1.1
    if loc == 'hut':
        deficit = max(0., p['population'] + 1 - p['agriculture'] - .5 * p['food'])
        return .22 * horizon - .53 * deficit
    if loc == 'hunt':
        needs = max(0, p['population'] - p['food'] - p['agriculture'])
        return .62 * min(needs, n * 1.55) - .25 * max(0., n * 1.55 - needs - 3)
    if loc.startswith('card'):
        slot = int(loc[4:])
        card = obs['market'][slot]
        reserved = sum(i + 1 for i in range(4) if obs['placements'][f'card{i}'][seat])
        funded = .52 if sum(p['resources']) >= slot + 1 + reserved else -.80
        return funded + .60 * _stone_card_premium(p, card, horizon) / (1 + .30 * (slot + 1))
    return 0.


def value(game, obs, seat):
    if game != 'stone_age':
        raise ValueError('Stone Age profile requires a Stone Age game')
    return float(_stone_value(obs, seat))


def action_bias(game, obs, action):
    if game != 'stone_age':
        raise ValueError('Stone Age profile requires a Stone Age game')
    return _stone_action_bias(obs, action)
