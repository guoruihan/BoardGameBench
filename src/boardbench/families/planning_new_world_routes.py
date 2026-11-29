"""Four-turn worker cycle and contract planning for Century: A New World."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from time import process_time

from boardbench.families.games.century_a_new_world import (
    CARDS, EXPLORATIONS, LOCATIONS, add, affordable, bonus_value,
    location_cost, tool_gain, upgrade_results,
)
from boardbench.families.games.century_spice_road import bounded_vectors
from boardbench.families.century_new_world_policy import public_turn_fingerprint
from boardbench.families.public_planner import action_key

LOC_KEYS = tuple(LOCATIONS)
LOC_INDEX = {key:i for i,key in enumerate(LOC_KEYS)}
WEIGHTS = (0.68,1.38,1.91,2.45)
GAP = (1.,1.45,2.05,2.7)


@dataclass(frozen=True)
class Route:
    cubes: tuple
    available: int
    reserve: int
    own: tuple
    rivals: int
    cards: tuple
    bonus: tuple
    exploration: tuple
    market: tuple
    deck_top: str | None
    bonus_taken: int = 0
    opened: int = 0
    risk: float = 0.
    rival_work: tuple = ()


class NewWorldPlans:
    def __init__(self, cls=None, seat=None, seed=None, *, width=14, horizon=3, seconds=.13, short=False):
        self.width = width
        self.horizon = 2 if short else horizon
        self.seconds = seconds
        self.last = {}
        self.visits = defaultdict(dict)
        self.last_cards = None
        self.last_progress = 0
        self.target = None

    def decide(self, obs, legal):
        if not legal:
            raise ValueError('No legal New World actions')
        visits=None
        if obs['phase']=='turn':
            visits=self.visits[public_turn_fingerprint(obs)]
            least=min(visits.get(action_key(a),0) for a in legal)
            legal=[a for a in legal if visits.get(action_key(a),0)==least]
        def use(action):
            if visits is not None:
                k=action_key(action)
                visits[k]=visits.get(k,0)+1
            return action
        seat = obs['player']
        p,q = obs['players'][seat],obs['players'][1-seat]
        counts = len(p['cards']),len(q['cards'])
        if counts!=self.last_cards:
            self.last_cards=counts
            self.last_progress=p['turns']
            self.target=None
        stalled=obs['phase']=='turn' and p['turns']-self.last_progress>=10
        if stalled and self.target not in obs['market']:
            cards=[c for c in obs['market'] if c is not None]
            self.target=min(cards,key=lambda c:(
                sum(max(0,n-x)*w for n,x,w in zip(CARDS[c]['cost'],p['resources'],GAP))
                -.10*CARDS[c]['vp']),default=None)
        if stalled:
            affordable_purchases=[a for a in legal if a.get('buy')]
            if affordable_purchases:
                legal=affordable_purchases
        if len(legal)==1:
            self.last = {'horizon':0,'expanded':1,'stalled':stalled}
            return use(legal[0])
        own = tuple(o['count'] if (o:=obs['occupation'][k]) and o['owner']==seat else 0
                    for k in LOC_KEYS)
        rivals = sum(1<<i for i,k in enumerate(LOC_KEYS)
                     if (o:=obs['occupation'][k]) and o['owner']!=seat)
        root = Route(tuple(p['resources']),p['available'],p['reserve'],own,rivals,tuple(p['cards']),
                     tuple(p['bonuses']),tuple(p['explorations']),tuple(obs['market']),obs['deck_top'])
        covers = tuple(obs['covers'][k] for k in LOC_KEYS)
        deadline = process_time()+self.seconds
        horizon = 1 if obs['final_round'] else self.horizon
        rival_scored = (sum(CARDS[c]['vp'] for c in q['cards'])
                        + sum(bonus_value(b,q) for b in q['bonuses'])
                        + sum(EXPLORATIONS[t]['value'] for t in q['explorations']
                              if EXPLORATIONS[t]['kind']=='points')
                        + sum(q['resources'][1:]))

        @lru_cache(maxsize=8192)
        def view(cards,reserve,exploration):
            return dict(cards=cards,reserve=reserve,explorations=exploration)

        @lru_cache(maxsize=10000)
        def value(route):
            player = view(route.cards,route.reserve,route.exploration)
            scored = sum(CARDS[c]['vp'] for c in route.cards)
            scored += sum(bonus_value(b,player) for b in route.bonus)
            scored += sum(EXPLORATIONS[t]['value'] for t in route.exploration
                          if EXPLORATIONS[t]['kind']=='points')
            raw = sum(route.cubes[1:])
            if obs['final_round'] or len(route.cards)>=8:
                margin=scored+raw-rival_scored-route.risk
                if not obs['final_round'] and obs['first_player']==seat:
                    margin-=2.5
                return scored+raw+.32*margin+(3.5 if margin>0 else -3.5)
            time = min(1.,min((8-len(route.cards))/4,(9-len(q['cards']))/4))
            cards = [CARDS[c] for c in route.cards]
            engines = Counter((c['ability'],c['target']) for c in cards if c['ability'] in ('tool','help'))
            compound = sum((1.90 if k[0]=='tool' else 1.37)*min(2,n) for k,n in engines.items())
            stock = sum(w*(min(n,b)+.28*max(0,n-b)) for n,w,b in zip(route.cubes,WEIGHTS,(4,3,3,2)))
            offers = []
            for card_id in route.market:
                if card_id is not None:
                    card = CARDS[card_id]
                    gap = sum(max(0,n-x)*w for n,x,w in zip(card['cost'],route.cubes,GAP))
                    offers.append((card['vp']+1.)/(1.8+gap))
            offers.sort(reverse=True)
            readiness = .52*(offers[0] if offers else 0.)+.14*(offers[1] if len(offers)>1 else 0.)
            tempo = .39*min(6,route.available)+.16*max(0,route.available-6)
            crew = .85*(5-route.reserve)+.2*route.opened.bit_count()
            progress=(6.8 if stalled else 1.2)*(len(route.cards)-len(root.cards))
            if stalled and self.target is not None:
                if self.target in route.cards:
                    progress+=4.2
                elif self.target in route.market:
                    gap=sum(max(0,n-x)*w for n,x,w in zip(CARDS[self.target]['cost'],route.cubes,GAP))
                    progress-=1.05*gap
            return (scored+progress-.68*route.risk+(1-time)*raw
                    +time*(.85*stock+readiness+tempo+crew+compound))

        def fit(route):
            extra = sum(route.cubes)-10
            if extra<=0:
                return (route,)
            out = [replace(route,cubes=tuple(x-n for x,n in zip(route.cubes,removed)))
                   for removed in bounded_vectors(route.cubes,extra)]
            return tuple(sorted(out,key=value,reverse=True)[:2])

        def reveal(route,i):
            tile_id = covers[i]
            tile = EXPLORATIONS[tile_id]
            out = replace(route,opened=route.opened|(1<<i),exploration=route.exploration+(tile_id,))
            if tile['kind']=='resources':
                return replace(out,cubes=tuple(add(out.cubes,tile['value'])))
            if tile['kind']=='settler':
                n=min(out.reserve,tile['value'])
                return replace(out,available=out.available+n,reserve=out.reserve-n)
            return out

        @lru_cache(maxsize=8192)
        def work_values(route,i):
            key = LOC_KEYS[i]
            occupation = None
            if route.rivals&(1<<i):
                occupation = (dict(count=route.rival_work[1]) if route.rival_work and route.rival_work[0]==i
                              else obs['occupation'][key])
            player = view(route.cards,route.reserve,route.exploration)
            loc = LOCATIONS[key]
            return loc,location_cost(loc,occupation,player),tuple(add(route.cubes,tool_gain(loc,player)))

        def advance(route,action):
            typ = action['type']
            if typ=='rest':
                if not sum(route.own):
                    return ()
                return fit(replace(route,available=route.available+sum(route.own),own=(0,)*len(LOC_KEYS)))
            if typ=='discard':
                cubes = list(route.cubes)
                cubes[action['color']] -= 1
                return fit(replace(route,cubes=tuple(cubes)))
            i = LOC_INDEX[action['location']]
            if typ=='explore':
                out=reveal(route,i)
                pending=obs['pending_slot']
                if pending is not None:
                    out=replace(out,market=out.market[:pending]+out.market[pending+1:]+(out.deck_top,),deck_top=None)
                return fit(out)
            loc,cost,resources = work_values(route,i)
            crew=list(route.own)
            crew[i]=cost
            out=replace(route,own=tuple(crew),available=route.available-cost,
                        rivals=route.rivals&~(1<<i),cubes=resources)
            kind=loc['kind']
            if kind=='produce':
                out=replace(out,cubes=tuple(add(resources,loc['gain'])))
            elif kind=='trade':
                t=action['repeats']
                out=replace(out,cubes=tuple(add(add(resources,loc['cost'],-t),loc['gain'],t)))
            elif kind=='upgrade':
                out=replace(out,cubes=tuple(action['resources']))
            else:
                stack=action['bonus_stack']
                if stack is not None:
                    b=obs['bonus_stacks'][stack]['top']
                    out=replace(out,bonus=out.bonus+(b,),bonus_taken=out.bonus_taken|(1<<stack))
                if action['buy']:
                    idx=loc['slot']
                    cid=out.market[idx]
                    card=CARDS[cid]
                    out=replace(out,cubes=tuple(add(resources,card['cost'],-1)),cards=out.cards+(cid,),
                                market=out.market[:idx]+out.market[idx+1:]+(out.deck_top,),deck_top=None)
                    if card['ability']=='settlers':
                        n=min(out.reserve,card['payload'])
                        out=replace(out,available=out.available+n,reserve=out.reserve-n)
                    elif card['ability']=='explore':
                        candidates=[reveal(out,j) for j,c in enumerate(covers) if c and not out.opened&(1<<j)]
                        if candidates:
                            out=max(candidates,key=value)
            return fit(out)

        def rival_reply(route):
            # A deterministic adverse scenario: the rival may claim the most
            # rewarding currently fundable public order after the real move.
            # Later projected own turns see the resulting slot/refill and
            # freed worker from being bumped.
            if stalled or len(route.cards)>=8 or obs['final_round'] or obs['phase']!='turn':
                return route
            threats=[]
            for i,key in enumerate(LOC_KEYS):
                loc=LOCATIONS[key]
                if loc['kind']!='fort' or covers[i] or route.rivals&(1<<i):
                    continue
                occupied=dict(count=route.own[i]) if route.own[i] else None
                workers=location_cost(loc,occupied,q)
                if q['available']<workers:
                    continue
                c=route.market[loc['slot']]
                res=add(q['resources'],tool_gain(loc,q))
                if c is None or not affordable(res,CARDS[c]['cost']):
                    continue
                card=CARDS[c]
                synergy=sum(bonus_value(b,dict(q,cards=[*q['cards'],c]))-bonus_value(b,q)
                            for b in q['bonuses'])
                threats.append((card['vp']+synergy-.45*sum(card['cost']),i,loc['slot'],workers))
            if not threats:
                return route
            utility,i,slot,workers=max(threats)
            if utility<2.5:
                return route
            returned=route.own[i]
            crew=route.own[:i]+(0,)+route.own[i+1:]
            return replace(route,market=route.market[:slot]+route.market[slot+1:]+(route.deck_top,),
                           deck_top=None,own=crew,available=route.available+returned,
                           rivals=route.rivals|(1<<i),rival_work=(i,workers),
                           risk=max(0.,utility-.2*returned))

        def expand(route):
            if sum(route.own):
                yield {'type':'rest'}
            for i,key in enumerate(LOC_KEYS):
                if route.own[i] or (covers[i] and not route.opened&(1<<i)):
                    continue
                loc,cost,resources=work_values(route,i)
                if route.available<cost:
                    continue
                base={'type':'work','location':key}
                kind=loc['kind']
                if kind=='produce':
                    yield base
                elif kind=='trade':
                    n=min(resources[j]//x for j,x in enumerate(loc['cost']) if x)
                    for t in range(1,n+1):
                        yield dict(base,repeats=t)
                elif kind=='upgrade':
                    for r in upgrade_results(resources,loc['upgrades']):
                        if r!=resources:
                            yield dict(base,resources=r)
                else:
                    c=route.market[loc['slot']]
                    buy=c is not None and affordable(resources,CARDS[c]['cost'])
                    bonuses=[i for i in loc['bonus_stacks'] if obs['bonus_stacks'][i]['top'] is not None
                             and not route.bonus_taken&(1<<i)] if len(route.bonus)<3 else []
                    if buy:
                        yield dict(base,buy=True,bonus_stack=None)
                    for stack in bonuses:
                        yield dict(base,buy=False,bonus_stack=stack)
                        if buy:
                            yield dict(base,buy=True,bonus_stack=stack)

        states={}
        for action in legal:
            for route in advance(root,action):
                states.setdefault(rival_reply(route),action)
        if not states:
            return use(legal[0])
        beam=sorted(states.items(),key=lambda item:value(item[0]),reverse=True)[:self.width]
        best=beam[0][1]
        expanded=len(states)
        reached=1
        for step in range(2,horizon+1):
            next_states={}
            deadline_reached=False
            for route,first in beam:
                if process_time()>=deadline:
                    deadline_reached=True
                    break
                if len(route.cards)>=8:
                    next_states.setdefault(route,first)
                    continue
                for action in expand(route):
                    for successor in advance(route,action):
                        next_states.setdefault(successor,first)
            if deadline_reached or not next_states:
                break
            beam=sorted(next_states.items(),key=lambda item:value(item[0]),reverse=True)[:self.width]
            best=beam[0][1]
            expanded+=len(next_states)
            reached=step
        self.last={'horizon':reached,'expanded':expanded}
        return use(best)
