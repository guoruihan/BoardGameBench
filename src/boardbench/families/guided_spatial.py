"""Public-board neighbor encoding for Patchwork and Harmonies policies."""

import numpy as np
import torch
from torch import nn

from .rich_observation import BYTE, DEPTH


class SpatialBoardBranch(nn.Module):
    """Read complete public board cells and the target of each legal action.

    Geometry is fixed by each game's public rules. Other observation fields stay
    in the original full-tree actor; this branch only adds a local correction.
    """

    def __init__(self, game, symbols, hidden):
        super().__init__()
        if game not in ('patchwork', 'harmonies'):
            raise ValueError('Spatial branch is qualified only for Patchwork/Harmonies')
        self.game, self.symbols = game, dict(symbols)
        if game=='patchwork':
            self.cell_count=81
            neighbors=[[(y+dy)*9+x+dx for dx,dy in ((-1,0),(1,0),(0,-1),(0,1))
                        if 0<=x+dx<9 and 0<=y+dy<9]
                       for y in range(9) for x in range(9)]
        else:
            from boardbench.environments.harmonies import NEIGHBORS
            self.cell_count=len(NEIGHBORS)
            neighbors=NEIGHBORS
        sources=[];destinations=[]
        for dst,adjacent in enumerate(neighbors):
            for src in adjacent:
                sources.append(src);destinations.append(dst)
        self.register_buffer('edge_source',torch.tensor(sources,dtype=torch.long),persistent=False)
        self.register_buffer('edge_target',torch.tensor(destinations,dtype=torch.long),persistent=False)
        self.message1=nn.Sequential(nn.Linear(2*hidden,hidden),nn.Tanh(),nn.LayerNorm(hidden))
        self.message2=nn.Sequential(nn.Linear(2*hidden,hidden),nn.Tanh(),nn.LayerNorm(hidden))
        self.actor=nn.Sequential(nn.Linear(3*hidden,hidden),nn.Tanh(),nn.Linear(hidden,1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def _indices(self, records):
        cell_rows=[];cell_ids=[];target_ids=[];target_mask=[];offset=0
        root=self.symbols['boards' if self.game=='patchwork' else 'players']
        board=self.symbols.get('board')
        for state_index,record in enumerate(records):
            state=np.asarray(record['state'])
            player=state[(state[:,0]==self.symbols['player']) & (state[:,DEPTH+1]==0)]
            if len(player)!=1:raise ValueError('Expected one public player field')
            seat=int(player[0,-1])
            if seat not in (0,1):raise ValueError('Invalid public player seat')
            path=state[:,DEPTH:2*DEPTH]
            if self.game=='patchwork':
                selected=np.flatnonzero((state[:,0]==root) & (path[:,1]==seat+1)
                                        & (path[:,2]>0) & (path[:,3]>0)
                                        & (state[:,-3]==BYTE))
                cells=(path[selected,2].astype(np.int64)-1)*9+path[selected,3].astype(np.int64)-1
            else:
                selected=np.flatnonzero((state[:,0]==root) & (state[:,2]==board)
                                        & (path[:,1]==seat+1) & (path[:,3]>0))
                cells=path[selected,3].astype(np.int64)-1
            if set(cells.tolist())!=set(range(self.cell_count)):
                raise ValueError('Public board cell coverage or path alignment failed')
            cell_rows.extend((selected+offset).tolist())
            cell_ids.extend((cells+state_index*self.cell_count).tolist())
            offset+=len(state)
            owners=np.asarray(record['owners'])
            actions=np.asarray(record['actions'])
            for action_index in range(int(owners[-1])+1):
                part=actions[owners==action_index]
                if self.game=='patchwork':
                    x=part[part[:,1]==self.symbols['x']]
                    y=part[part[:,1]==self.symbols['y']]
                    valid=len(x)==1 and len(y)==1
                    if valid:
                        xx,yy=int(x[0,-1]),int(y[0,-1])
                        valid=0<=xx<9 and 0<=yy<9
                        cell=yy*9+xx if valid else 0
                    else:cell=0
                else:
                    index=part[part[:,1]==self.symbols['cell_id']]
                    valid=len(index)==1
                    cell=int(index[0,-1]) if valid else 0
                    valid=valid and 0<=cell<self.cell_count
                target_ids.append(state_index*self.cell_count+cell)
                target_mask.append(valid)
        return cell_rows,cell_ids,target_ids,target_mask

    def forward(self, records, state_nodes, choices):
        row_ids,cell_ids,target_ids,target_mask=self._indices(records)
        device=state_nodes.device
        row_ids=torch.tensor(row_ids,device=device,dtype=torch.long)
        cell_ids=torch.tensor(cell_ids,device=device,dtype=torch.long)
        count=len(records)*self.cell_count
        cells=state_nodes.new_zeros((count,state_nodes.shape[-1]))
        cells.index_add_(0,cell_ids,state_nodes[row_ids])
        sizes=torch.bincount(cell_ids,minlength=count).clamp_min(1).to(cells.dtype)
        cells=cells/sizes[:,None]
        offsets=torch.arange(len(records),device=device)[:,None]*self.cell_count
        source=(self.edge_source[None,:]+offsets).flatten()
        target=(self.edge_target[None,:]+offsets).flatten()
        counts=torch.bincount(target,minlength=count).clamp_min(1).to(cells.dtype)
        for layer in (self.message1,self.message2):
            pooled=cells.new_zeros(cells.shape).index_add_(0,target,cells[source])/counts[:,None]
            cells=cells+layer(torch.cat((cells,pooled),-1))
        locations=cells[torch.tensor(target_ids,device=device,dtype=torch.long)]
        valid=torch.tensor(target_mask,device=device,dtype=locations.dtype)
        return self.actor(torch.cat((choices,locations),-1)).squeeze(-1)*valid
