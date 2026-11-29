"""Receding-horizon Stone Age resolution with a jointly funded purchase package."""
from collections import Counter
from functools import lru_cache
from math import floor
from time import process_time

from .games import stone_age as rules
from .planning_stone_profile import _stone_horizon, _stone_card_premium

DIVISOR = dict(zip(rules.GATHER, (2,*rules.VALUES)))
RESOURCE_KEYS = tuple(rules.RESOURCES)
ROOT_PRICES = (1.85,2.22,2.60,3.05)


@lru_cache(maxsize=20)
def dice_counts(n):
    counts = Counter({0:1})
    for _ in range(n):
        next_counts = Counter()
        for total, multiplicity in counts.items():
            for die in range(1,7):
                next_counts[total+die] += multiplicity
        counts = next_counts
    return tuple(counts.items()), sum(counts.values())


@lru_cache(maxsize=4096)
def expected_units(n, divisor, boost):
    counts, total = dice_counts(n)
    return sum(((score+boost)//divisor)*count for score,count in counts) / total


def discounted_stock(stock, prices):
    return sum(weight*(min(n,5)+.42*max(0,n-5)) for n,weight in zip(stock,prices))


def consume(stock,cost):
    return tuple(n-k for n,k in zip(stock,cost))


def _card_payoff(player, cid, horizon, multipliers):
    card = rules.CARDS[cid]
    bottom = card['bottom']
    if bottom['kind']=='culture':
        culture,_ = rules.card_totals(player['cards'])
        layer = culture[bottom['symbol']]+1
        points = 2*sum(n>=layer for n in culture.values())+1
        points += 1.80*min(1.,horizon/4)*int(layer==1)
    else:
        stat = bottom['stat']
        points = bottom['count'] * {
            'farmers':player['agriculture'],
            'builders':len(player['buildings']),
            'toolmakers':sum(t['value'] for t in player['tools']),
            'shamans':player['population'],
        }[stat] + _stone_card_premium(player,cid,horizon)
    effect = card['effect']; typ = effect['type']; amount=effect.get('amount',0)
    resource = [0]*4
    food = 0
    if typ=='resource':
        resource[RESOURCE_KEYS.index(effect['resource'])]=amount
    elif typ=='food':
        food=amount
    elif typ=='agriculture':
        n=min(amount,10-player['agriculture'])
        food=n
        points += n*(multipliers['farmers']+.95*horizon)
    elif typ=='tool':
        if sum(t['value'] for t in player['tools'])<12:
            points += multipliers['toolmakers']+1.05*horizon+1.0
    elif typ=='points':
        points += amount
    elif typ=='deferred_resources':
        points += 3.4+min(1.,.18*horizon)
    elif typ=='roll':
        points += 2.5
    elif typ=='dice_draft':
        points += 3.3
    elif typ=='extra_card':
        points += 5.2
    elif typ=='one_use_tool':
        points += .55*amount
    return points,tuple(resource),food


def _max_food(stock, deficit, prices):
    if deficit<=0:
        return discounted_stock(stock,prices)+.24*min(7,-deficit)
    best=discounted_stock(stock,prices)-10.
    # A cube spent on food would otherwise score at least one point.
    # Select the least valuable affordable reserve, or take the penalty.
    left=list(stock); owed=deficit
    for i in range(4):
        n=min(left[i],owed); left[i]-=n; owed-=n
    if not owed:
        best=max(best,discounted_stock(left,prices))
    return best


def _forecasts(sites, tools, prices):
    """Globally allocate unused tools across future gathers in expectation."""
    pips=tuple(tools)
    n=len(pips)
    boost=[sum(t for i,t in enumerate(pips) if mask&(1<<i)) for mask in range(1<<n)]

    @lru_cache(maxsize=100)
    def solve(i,available):
        if i==len(sites):
            return (0.,())
        site, workers, value=sites[i]
        divisor=DIVISOR[site]
        best=None; subset=available
        while True:
            quantity=expected_units(workers,divisor,boost[subset])
            tail, allocation=solve(i+1,available^subset)
            score=tail+quantity*value
            if best is None or score>best[0]:
                best=(score,(quantity,)+allocation)
            if not subset:
                break
            subset=(subset-1)&available
        return best
    return solve(0,(1<<n)-1)[1]


class Delivery:
    """Only supplements settlement phases; a separate policy picks placements."""

    def __init__(self, seconds=.092, width=18):
        self.seconds=seconds
        self.width=width
        self.last=None

    def decide(self, obs, actions):
        phase=obs['phase']
        if phase not in ('resolve','pay_card','pay_building','roll','feed','resource_window'):
            return None
        began=process_time()
        deadline=began+self.seconds
        seat=obs['player']
        p=obs['players'][seat]
        horizon=_stone_horizon(obs)
        prices=tuple(1.+(w-1.)*min(1.,.75*horizon) for w in ROOT_PRICES)
        owned=obs['placements']
        stock=tuple(p['resources'])
        food=p['food']+min(10,p['agriculture']+bool(owned['field'][seat]))
        deficit=max(0,min(10,p['population']+bool(owned['hut'][seat]))-food)
        due=p['population']+bool(owned['hut'][seat])-food
        _,multipliers=rules.card_totals(p['cards'])
        available=tuple(t['value'] for t in p['tools'] if not t['used'])
        pending=obs['pending']
        tasks=[]
        for slot, cid in enumerate(obs['market']):
            if cid is not None and owned[f'card{slot}'][seat]:
                points,gain,foodgain=_card_payoff(p,cid,horizon,multipliers)
                tasks.append((f'card{slot}',slot+1,points,gain,foodgain))
        tasks.sort(key=lambda t:(-sum(t[3])-t[4]*.3,-t[2]+t[1]*1.8))
        for slot, bid in enumerate(obs['buildings']):
            if bid is not None and owned[f'building{slot}'][seat]:
                tasks.append((f'building{slot}',bid,multipliers['builders'],(0,)*4,0))
        site_weights=[]
        for site in rules.GATHER:
            workers=owned[site][seat]
            if workers:
                value=(1.95 if deficit else .28) if site=='hunt' else prices[RESOURCE_KEYS.index(site)]
                site_weights.append((site,workers,value))

        @lru_cache(maxsize=64)
        def forecast(pips):
            gain=[0]*4; hunt=0
            for (site,_,_),qty in zip(site_weights,_forecasts(tuple(site_weights),pips,prices)):
                n=floor(qty+.54)
                if site=='hunt':
                    hunt=n
                else:
                    gain[RESOURCE_KEYS.index(site)]=n
            return tuple(gain),hunt

        @lru_cache(maxsize=600)
        def plan(raw, missing, tools, exclude=None):
            gain, extra_food=forecast(tools)
            initial=tuple(a+b for a,b in zip(raw,gain))
            state={(initial,missing-extra_food):0.}
            for key, identity, points, added, meals in tasks:
                if key==exclude:
                    continue
                successor=state.copy()
                for (budget,debt),score in state.items():
                    if key.startswith('card'):
                        options=rules.payments(budget,identity,identity)
                    else:
                        options=rules.building_payments(budget,rules.BUILDINGS[identity])
                    for cost in options:
                        new=tuple(r-c+b for r,c,b in zip(budget,cost,added))
                        value=score+points
                        if key.startswith('building'):
                            spec=rules.BUILDINGS[identity]
                            value+=spec['points'] if spec['kind']=='fixed' else sum(n*v for n,v in zip(cost,rules.VALUES))
                        next_key=(new,debt-meals)
                        if value>successor.get(next_key,float('-inf')):
                            successor[next_key]=value
                if len(successor)>self.width:
                    cache=sorted(successor.items(), key=lambda item:item[1]+_max_food(*item[0],prices),
                                 reverse=True)[:self.width]
                    state=dict(cache)
                else:
                    state=successor
            return max(score+_max_food(budget,debt,prices) for (budget,debt),score in state.items())

        def local(value):
            return value+plan(stock,due,available)

        if phase=='resolve':
            # Roll before spending when a site can fund multiple possible
            # allocations. First claim funded supply cards and permanent tools
            # only when they have a live use this round.
            legal={a['location']:a for a in actions if a['type']=='resolve'}
            if not legal:
                return None
            if 'tool' in legal and site_weights:
                return legal['tool']
            arrivals=[]
            for key,price,v,gain,bonus_food in tasks:
                if not key.startswith('card') or key not in legal or sum(stock)<price:
                    continue
                effect=rules.CARDS[obs['market'][int(key[4:])]]['effect']['type']
                offers=rules.payments(stock,price,price)
                best=max(v+plan(tuple(n-c+x for n,c,x in zip(stock,cost,gain)),
                                due-bonus_food,available,key) for cost in offers)
                compared=plan(stock,due,available,key)
                # Buying supply or improving tools now may fund the next claim.
                if best>compared+.15 and (sum(gain) or bonus_food or effect in ('deferred_resources','tool')):
                    arrivals.append((best-compared,key))
            if arrivals:
                return legal[max(arrivals)[1]]
            if site_weights:
                loc,n,_=max(site_weights,key=lambda s:(s[2]*expected_units(s[1],DIVISOR[s[0]],0),s[1]))
                return legal[loc]
            if 'field' in legal:
                return legal['field']
            if 'hut' in legal:
                return legal['hut']
            if 'tool' in legal:
                return legal['tool']
            return max(legal.values(), key=lambda a: (
                next((v for key,_,v,_,_ in tasks if key==a['location']),0.),
                a['location'].startswith('card')))

        def score(action):
            typ=action['type']
            if typ=='take_two':
                gained=tuple(a+b for a,b in zip(stock,action['resources']))
                return plan(gained,due,available) - (2.9 if horizon>1.5 else .5)
            if typ in ('wait','decline'):
                return plan(stock,due,available)
            if typ=='starve':
                return discounted_stock(stock,prices)-10.
            if typ=='feed':
                return discounted_stock(consume(stock,action['resources']),prices)
            if typ=='use_tools':
                res=pending['resource']
                d=2 if res=='food' else rules.VALUES[RESOURCE_KEYS.index(res)]
                b=sum(p['tools'][i]['value'] for i in action['permanent'])
                once=sum(rules.CARDS[c]['effect']['amount'] for c in action['one_use'])
                got=(sum(pending['dice'])+b+once)//d
                kept=tuple(t['value'] for i,t in enumerate(p['tools'])
                           if not t['used'] and i not in action['permanent'])
                if res=='food':
                    s=plan(stock,due-got,kept)
                else:
                    r=list(stock);r[RESOURCE_KEYS.index(res)]+=got
                    s=plan(tuple(r),due,kept)
                return s - (.38 if horizon>1 else .15)*once + .015*sum(kept)
            paid=consume(stock,action['resources'])
            if typ=='buy_card':
                v,g,meals=_card_payoff(p,pending['card'],horizon,multipliers)
                paid=tuple(a+b for a,b in zip(paid,g))
                return v+plan(paid,due-meals,available)
            if typ=='build':
                spec=rules.BUILDINGS[pending['building']]
                won=spec['points'] if spec['kind']=='fixed' else sum(a*v for a,v in zip(action['resources'],rules.VALUES))
                return won+multipliers['builders']+plan(paid,due,available)
            return float('-inf')

        if phase=='pay_building' and len(actions)>18:
            # Preserve diverse payments from the exact option list before
            # spending extra time on the combined follow-on purchases.
            def stage(a):
                if a['type']!='build':
                    return float('inf')
                cost=a['resources']; amount=sum(n*v for n,v in zip(cost,rules.VALUES))
                amount=rules.BUILDINGS[pending['building']].get('points',amount)
                return amount-discounted_stock(cost,prices)
            actions=sorted(actions,key=stage,reverse=True)[:18]
        best=actions[0]
        maxval=score(best)
        scanned=1
        for a in actions[1:]:
            if process_time() >= deadline:
                break
            v=score(a)
            scanned+=1
            if v>maxval:
                best,maxval=a,v
        self.last={'phase':phase,'scanned':scanned,'reservations':len(tasks)}
        return best
