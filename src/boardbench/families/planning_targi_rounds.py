"""Targi round placement game with jointly funded tribal action bundles."""
from functools import lru_cache
from time import process_time

from boardbench.families.games import targi as rules
from boardbench.families.planning_economy import _row_potential
from boardbench.families.public_planner import PublicPlanner

BORDERS = tuple(rules.OPPOSITE)


def _stock_value(stock):
    return sum(.70*min(3,n)+.22*max(0,n-3) for n in stock[:3])+1.37*min(3,stock[3])


class TargiPlans:
    def __init__(self, cls, seat, seed, *, width=3, seconds=.13, short=False):
        self.continuation=PublicPlanner(cls,seat,seed,seconds=20.)
        self.width=width
        self.seconds=seconds
        self.short=short
        self.last=None

    def decide(self, env):
        obs=env.observe()
        legal=env.legal_actions()
        if not legal:
            raise ValueError('No legal Targi actions')
        if len(legal)==1:
            self.last=None
            return legal[0]
        if obs['phase']!='place':
            self.last=None
            return self.continuation.decide(env)
        deadline=process_time()+self.seconds
        seat=obs['player']
        players=obs['players']
        roots=tuple(tuple(sorted(p['pawns'])) for p in players)
        quota=tuple(p['quota'] for p in players)
        max_depth=sum(n-len(r) for n,r in zip(quota,roots))
        max_depth=min(max_depth,2) if self.short else max_depth
        robber=obs['robber']
        future=max(0., min(1., (15-robber)/7.))
        permitted=tuple(tuple(b for b in BORDERS if b!=robber or 'robber_placement' in rules.effects(p))
                        for p in players)

        @lru_cache(maxsize=6000)
        def projection(actor, pawns):
            p,q=players[actor],players[1-actor]
            center=tuple(obs['center'][i] for i in rules.intersections(pawns))
            relative_score=rules.breakdown(p,q)['total']
            supply=list(p['resources'])
            volatility=0.
            bonus=0.
            tribes=[]
            for cell in center:
                card=cell['card']
                if card is None:
                    continue
                if cell['kind']=='tribe':
                    tribes.append(card)
                else:
                    rewards=rules.GOODS[card]
                    if rewards is None:
                        volatility+=.50
                    else:
                        supply=[x+y for x,y in zip(supply,rewards[:4])]
                        bonus+=rewards[4]
            for b in pawns:
                kind=rules.BORDER[b]
                if kind in rules.RESOURCE_NAMES:
                    supply[rules.RESOURCE_NAMES.index(kind)]+=1
                elif kind=='noble' and p['reserve'] is not None and p['reserve_round']<obs['round']:
                    tribes.append(p['reserve'])
                elif kind=='caravan':
                    volatility+=.9
                elif kind=='tribal_expansion':
                    volatility+=.52
                elif kind=='trader':
                    volatility+=.2 if max(supply[:3])<3 else .58
                elif kind=='silversmith':
                    volatility+=.50 if sum(supply[:3])>4 or supply[3] else .13
                elif kind=='fata_morgana':
                    volatility+=.35 if center else .12
            rows=tuple(tuple(r) for r in p['rows'])
            bank=p['bank_gold']
            phase_gain=0.
            for card in sorted(set(tribes), key=lambda c:-rules.TRIBES[c]['vp']):
                context=dict(p, resources=supply, rows=rows, bank_gold=bank)
                source='noble' if card==p['reserve'] else 'center'
                payment=rules.payments(context,card,source)
                if not payment:
                    # Gather cells and black-border effects may still fund a
                    # nearly affordable card if later placements work out.
                    best_gap=min(sum(max(0,c-n) for c,n in zip(cost, [*supply[:3],supply[3]+bank]))
                                 for cost in rules.TRIBES[card]['costs'])
                    volatility+=.5/(1.0+best_gap)
                    continue
                choices=[]
                for r,row in enumerate(rows):
                    if len(row)>=4:
                        continue
                    new_rows=rows[:r]+(row+(card,),)+rows[r+1:]
                    card_effect=rules.TRIBES[card]['effect']
                    for pay,used_bank in payment:
                        remaining=tuple(x-y for x,y in zip(supply,pay))
                        scored=rules.breakdown(dict(p,rows=new_rows),q)['total']
                        v=scored+(.33+.67*future)*_stock_value(remaining)+future*_row_potential(new_rows)
                        v+=.56*max(0,bank-used_bank)
                        if card_effect=='bank_gold':
                            v+=.7*future
                        if card_effect in ('display_goods','empty_goods','choice_bonus'):
                            v+=.85*future
                        choices.append((v,new_rows,remaining,bank-used_bank))
                if choices:
                    v,new_rows,supply_after,bank_after=max(choices,key=lambda x:x[0])
                    no_purchase=(rules.breakdown(dict(p,rows=rows),q)['total']+(.33+.67*future)*_stock_value(supply)
                                 +future*_row_potential(rows)+.56*bank)
                    if v>=no_purchase:
                        phase_gain+=v-no_purchase
                        rows,supply,bank=new_rows,list(supply_after),bank_after
            # Include only incremental unspent resource value; funded tribal
            # builds already include each payment in the compared outcome.
            return (phase_gain+(.33+.67*future)*(_stock_value([
                        p['resources'][0]+sum(1 for b in pawns if rules.BORDER[b]=='dates'),
                        p['resources'][1]+sum(1 for b in pawns if rules.BORDER[b]=='salt'),
                        p['resources'][2]+sum(1 for b in pawns if rules.BORDER[b]=='pepper'),
                        p['resources'][3]])-_stock_value(p['resources']))
                    +bonus+volatility
                    +.34*sum(.70*sum(rules.GOODS[cell['card']][:3])+1.37*rules.GOODS[cell['card']][3]
                              for cell in center if cell['kind']=='goods' and cell['card'] is not None
                              and rules.GOODS[cell['card']] is not None))

        def moves(pawns, actor):
            other=1-actor
            forbidden=set(pawns[0]+pawns[1])
            forbidden.update(rules.OPPOSITE[b] for b in pawns[other])
            return [b for b in permitted[actor] if b not in forbidden]

        def child(pawns,actor,b):
            if actor==0:
                return (tuple(sorted(pawns[0]+(b,))),pawns[1])
            return (pawns[0],tuple(sorted(pawns[1]+(b,))))

        def value(pawns):
            return projection(seat,pawns[seat])-.95*projection(1-seat,pawns[1-seat])

        def order(pawns,actor,b):
            after=child(pawns,actor,b)
            result=projection(actor,after[actor])
            # Rank first pawns by their best still-possible perpendicular
            # partner. This credit is never counted as secured resources.
            if len(after[actor])==1 and quota[actor]>1:
                potentials=[]
                for c in moves(after,actor):
                    positions=rules.intersections((b,c))
                    if positions:
                        card=obs['center'][positions[0]]
                        if card['kind']=='tribe' and card['card'] is not None:
                            potentials.append(.11*rules.TRIBES[card['card']]['vp'])
                        elif card['kind']=='goods':
                            potentials.append(.24)
                result+=max(potentials,default=0.)
            return result

        visited=0
        def solve(pawns, actor, depth, alpha, beta):
            nonlocal visited
            visited+=1
            if depth<=0 or all(len(pawns[i])>=quota[i] for i in (0,1)):
                return value(pawns)
            if process_time()>=deadline:
                raise TimeoutError
            if len(pawns[actor])>=quota[actor]:
                actor=1-actor
            legal_moves=sorted(moves(pawns,actor), key=lambda b:order(pawns,actor,b), reverse=True)[:self.width]
            if not legal_moves:
                return value(pawns)
            if actor==seat:
                score=float('-inf')
                for b in legal_moves:
                    score=max(score,solve(child(pawns,actor,b),1-actor,depth-1,alpha,beta))
                    alpha=max(alpha,score)
                    if alpha>=beta:
                        break
                return score
            score=float('inf')
            for b in legal_moves:
                score=min(score,solve(child(pawns,actor,b),1-actor,depth-1,alpha,beta))
                beta=min(beta,score)
                if alpha>=beta:
                    break
            return score

        ranked=self.continuation.rank(obs,legal)
        eligible=[a for a,_ in ranked[:3]]
        for a in sorted(legal,key=lambda a:order(roots,seat,a['border']),reverse=True):
            if a not in eligible and len(eligible)<7:
                eligible.append(a)
        best=eligible[0]
        reached=0
        for depth in range(1,max_depth+1):
            completed=[]
            try:
                for index,action in enumerate(eligible):
                    if process_time()>=deadline:
                        raise TimeoutError
                    score=solve(child(roots,seat,action['border']),1-seat,depth-1,float('-inf'),float('inf'))
                    completed.append((score+.075*(len(eligible)-index),action))
            except TimeoutError:
                break
            best=max(completed,key=lambda item:item[0])[1]
            reached=depth
            # Move the currently strongest root first without changing the
            # fixed ordering prior mixed into complete-depth scores.
        self.last={'horizon':reached,'expanded':visited}
        return best
