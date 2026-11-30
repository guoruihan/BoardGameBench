"""Round allocation with a public model of threatened work slots."""
from functools import lru_cache
from math import floor
from time import process_time

from .games import stone_age as rules
from .public_planner import PublicPlanner

from . import planning_stone_profile as profile

LOC = rules.LOCATIONS
INDEX = {k:i for i,k in enumerate(LOC)}
RESOURCE = (2.0,2.55,3.05,3.65)


def _cheap_payment(stock, amount):
    remainder=list(stock)
    price=0.
    for i,w in enumerate(RESOURCE):
        n=min(remainder[i],amount)
        remainder[i]-=n
        amount-=n
        price+=w*n
    return (tuple(remainder),price) if not amount else (None,0.)


def _build_estimate(stock, bid):
    spec=rules.BUILDINGS[bid]
    if spec['kind']=='fixed':
        out=tuple(have-need for have,need in zip(stock,spec['cost']))
        return (out,spec['points']) if min(out)>=0 else (None,0.)
    options=rules.building_payments(stock,spec)
    if not options:
        return None,0.
    cost=max(options,key=lambda p:sum(a*v for a,v in zip(p,rules.VALUES)))
    return tuple(have-need for have,need in zip(stock,cost)),sum(n*v for n,v in zip(cost,rules.VALUES))


class StoneRoundPlans:
    def __init__(self, cls, seat, seed, *, width=9, horizon=4, seconds=.065, short=False, growth=False):
        self.growth=growth
        self.width=width
        self.horizon=2 if short else horizon
        self.seconds=seconds
        self.other=PublicPlanner(cls,seat,seed,seconds=18.,decision_seconds=.10,width=5,rounds=2)
        self.other.profile=profile
        self.last=None

    def decide(self, env):
        obs=env.observe()
        legal=env.legal_actions()
        if not legal:
            raise ValueError('No legal Stone Age move')
        if len(legal)==1:
            self.last=None
            return legal[0]
        if obs['phase']!='place' or not any(a['type']=='place' for a in legal):
            self.last=None
            return self.other.decide(env)
        take_two=next((a for a in legal if a['type']=='take_two'),None)
        if take_two is not None:
            return self.other.decide(env)
        seat=obs['player']; p=obs['players'][seat]
        deadline=process_time()+self.seconds
        horizon=profile._stone_horizon(obs)
        initial=tuple(obs['placements'][k][seat] for k in LOC)
        budget=p['unplaced']
        rival_used=sum(obs['placements'][loc][1-seat]>0 for loc in rules.VILLAGE)
        tools=sum(t['value'] for t in p['tools'])
        _,mult=rules.card_totals(p['cards'])
        card_values={cid:rules.public_card_value(p,cid)+profile._stone_card_premium(p,cid,horizon)
                     for cid in obs['market'] if cid is not None}
        choices={}
        for a in legal:
            if a['type']=='place':
                choices.setdefault(a['location'],[]).append(a['count'])
        bias={ (a['location'],a['count']):
               .10*rules.StoneAge.features(obs,a)[0]+.12*profile.action_bias('stone_age',obs,a)
               for a in legal if a['type']=='place'}
        opponent=obs['players'][1-seat]
        threatened=[]
        if opponent['unplaced']:
            rival=dict(obs,player=1-seat,current_player=1-seat,players=list(obs['players']))
            rival['players'][1-seat]=dict(opponent,cards=profile._stone_cards(obs,1-seat))
            for loc in LOC:
                if loc=='hunt' or any(obs['placements'][loc]):
                    continue
                counts=choices.get(loc,[])
                if not counts:
                    continue
                n=min(opponent['unplaced'],max(counts)) if loc in rules.GATHER else counts[0]
                if n>opponent['unplaced']:
                    continue
                a={'type':'place','location':loc,'count':n}
                v=rules.StoneAge.features(rival,a)[0]+profile.action_bias('stone_age',rival,a)
                threatened.append((v,loc))
        threatened.sort(reverse=True)
        reply_weights=tuple((INDEX[loc],w) for (v,loc),w in zip(threatened,(.58,.26,.16)))

        @lru_cache(maxsize=4500)
        def value(work):
            used=sum(work)-sum(initial)
            free=budget-used
            stock=list(p['resources'])
            field, hut, tool = work[INDEX['field']]>0,work[INDEX['hut']]>0,work[INDEX['tool']]>0
            food_need=max(0,min(10,p['population']+hut)-min(10,p['agriculture']+field))
            hunted=work[INDEX['hunt']]
            food=p['food']+max(0,1.75*hunted-.25)
            if tools>0 and hunted and food<food_need:
                food+=min(1.5,tools*.35)
            amount=0.
            for i,k in enumerate(rules.RESOURCES):
                n=work[INDEX[k]]
                if n:
                    divisor=rules.VALUES[i]
                    mean=max(0.,(3.5*n-.5*(divisor-1))/divisor)
                    stock[i]+=floor(mean+.45)
                    amount+=(mean-floor(mean+.45))*RESOURCE[i]*.55
            amount += min(1.35,len([k for k in rules.RESOURCES if work[INDEX[k]]])*.3)*min(3,tools)*.7
            agriculture=field*(p['agriculture']<10)
            population=hut*(p['population']<10)
            tool_up=tool*(tools<12)
            amount+=(1.17*horizon+mult['toolmakers']+1.1)*tool_up
            amount+=(1.14*horizon+mult['farmers']+1.0)*agriculture*(1 if p['agriculture']<=p['population'] else .42)
            if self.growth:
                # Food capacity and worker growth return value across the remaining rounds.
                amount += .90*horizon*agriculture*(p['agriculture']<p['population'])
                surplus=max(0,p['food']+p['agriculture']-p['population'])
                amount += (1.05 + .22*min(4,surplus))*horizon*population*(horizon>2)
            amount+=(.80*horizon+mult['shamans'])*population
            amount-=.72*horizon*population*(p['agriculture']<=p['population'])
            claims=[]
            for slot,cid in enumerate(obs['market']):
                if cid is not None and work[INDEX[f'card{slot}']]:
                    claims.append((card_values[cid] - 2.5*(slot+1),slot,cid))
            claims.sort(reverse=True)
            collect=0.
            for _,slot,cid in claims:
                out,_=_cheap_payment(stock,slot+1)
                if out is not None:
                    stock=list(out)
                    collect+=card_values[cid] + .7
                else:
                    collect -= .9
            for slot,bid in enumerate(obs['buildings']):
                if bid is not None and work[INDEX[f'building{slot}']]:
                    out,points = _build_estimate(tuple(stock),bid)
                    if out is not None:
                        stock=list(out)
                        collect+=points+mult['builders']
                    else:
                        collect-=.5
            need=max(0,food_need-floor(food+.45))
            reduced,price=_cheap_payment(stock,need)
            famine=price if reduced is not None else 10.
            # Workers not committed by the search cutoff still have productive
            # value, preventing short paths from favoring one oversized gather.
            inventory=sum(n*v*(.85 if horizon>0 else .5) for n,v in zip(stock,RESOURCE))
            return (collect+inventory+amount+1.75*free-min(10.,famine)
                    +.6*min(food,food_need)+.19*min(max(0.,food-food_need),food_need*2))

        @lru_cache(maxsize=8192)
        def robust(work,first):
            mean=value(work)
            expected_loss=0.
            for idx,chance in reply_weights:
                if LOC[idx]==first[0] or initial[idx] or not work[idx]:
                    continue
                shrinking=work[:idx]+(0,)+work[idx+1:]
                # The removed workers remain available. Rebook them into
                # a surviving location if that is better than this partial
                # plan fallback. No alternative uses the contested location.
                fallback=value(shrinking)
                for alternative,_ in expand(shrinking):
                    if not alternative[idx]:
                        fallback=max(fallback,value(alternative))
                expected_loss+=chance*max(0.,mean-fallback)
            return mean-.76*expected_loss

        def expand(work):
            remaining=budget-(sum(work)-sum(initial))
            villages=rival_used+sum(work[INDEX[v]]>0 for v in rules.VILLAGE)
            for key, amounts in choices.items():
                idx=INDEX[key]
                if work[idx] or (key in rules.VILLAGE and villages>=2):
                    continue
                for n in amounts:
                    if n<=remaining:
                        yield work[:idx]+(n,)+work[idx+1:], (key,n)
        states={}
        for outcome,first in expand(initial):
            states.setdefault(outcome,(first,bias[first]))
        if not states:
            return self.other.decide(env)
        expanded=len(states)
        beam=sorted(states.items(),key=lambda row:robust(row[0],row[1][0])+row[1][1],reverse=True)[:self.width]
        chosen=beam[0][1][0]
        depth=1
        for step in range(2,self.horizon+1):
            frontier={}
            timeout=False
            for allocation, (first,prior) in beam:
                if process_time()>=deadline:
                    timeout=True
                    break
                valid=False
                for nxt,_ in expand(allocation):
                    valid=True
                    current=frontier.get(nxt)
                    if current is None or robust(nxt,first)+prior>robust(nxt,current[0])+current[1]:
                        frontier[nxt]=(first,prior)
                if not valid:
                    frontier.setdefault(allocation,(first,prior))
            if timeout or not frontier:
                break
            beam=sorted(frontier.items(),key=lambda row:robust(row[0],row[1][0])+row[1][1],reverse=True)[:self.width]
            chosen=beam[0][1][0]
            depth=step
            expanded+=len(frontier)
        self.last={'horizon':depth,'expanded':expanded,
                   'threats':[(LOC[i],w) for i,w in reply_weights],
                   'allocation':[(k,n) for k,n in zip(LOC,beam[0][0]) if n]}
        for move in legal:
            if move['type']=='place' and (move['location'],move['count'])==chosen:
                return move
        raise AssertionError('Placement beam lost its legal first action')
