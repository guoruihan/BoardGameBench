"""Distinguish payment variants and evaluate a fixed number of completed turns."""
from time import process_time

from boardbench.families.public_planner import PublicPlanner
from boardbench.families.simulation import clone, step_legal, terminated


def _same_project(action):
    kind=action['type']
    if kind in ('buy','reserve'):
        return kind, action.get('card',action.get('level'))
    if kind=='return':
        return kind,tuple(action['tokens'])
    return kind,tuple(action.get('colors',(action.get('color',action.get('noble')),)))


class SplendorTurnPlanner(PublicPlanner):
    """Check financing and purchases through five complete turns."""
    def __init__(self, cls, seat, seed):
        if cls.game_id!='splendor':
            raise ValueError('SplendorTurnPlanner requires Splendor')
        super().__init__(cls,seat,seed,seconds=35.,decision_seconds=.235,width=7,rounds=4)

    def roots(self, ranked):
        kept, seen=[],set()
        for action, score in ranked:
            target=_same_project(action)
            if target not in seen:
                kept.append((action,score))
                seen.add(target)
                if len(kept)==self.width:
                    return kept
        kept.extend([row for row in ranked if row not in kept][:self.width-len(kept)])
        return kept

    def branch(self, world, first, root_actions, deadline):
        board=clone(world)
        initial=sum(board.state['turns'])
        step_legal(board,root_actions,root_actions.index(first))
        steps=1
        # A return or noble selection is part of the same buy/take/reserve turn.
        while not terminated(board) and sum(board.state['turns'])<initial+5 and steps<13:
            if process_time()>=deadline:
                return None,steps
            actions=board.legal_actions()
            if not actions:
                return None,steps
            index=0 if len(actions)==1 else actions.index(self.rank(board.observe(),actions)[0][0])
            step_legal(board,actions,index)
            steps+=1
        return self.leaf(board),steps


def make(mode, cls, seat, seed):
    if mode!='fullturn':
        raise ValueError(f'Unknown Splendor strategy {mode}')
    return SplendorTurnPlanner(cls,seat,seed)
