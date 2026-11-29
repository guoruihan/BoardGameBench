"""Full-public-state residual actor/critic initialized around a frozen policy.

The frozen policy and optional 24-dimensional features are advice, not a
replacement for the complete public state/action tree. No engine is accepted.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .neural import prepare, collate
from .play import action_features, make_policy
from .registry import game_class
from .rich_neural import ContextActorCritic, TreePool, batch_inputs
from .rich_observation import PublicTreeEncoder
from .guided_spatial import SpatialBoardBranch

FORMAT = 'boardbench_guided_public_tree_v1'


class GuidedActorCritic(nn.Module):
    ARCHITECTURES = ('pooled', 'field_attention', 'deep_residual', 'split_actor_critic', 'spatial')

    def __init__(self, vocabulary_size, hidden=64, auxiliary_count=0, architecture='pooled',
                 game=None, symbols=None):
        super().__init__()
        if architecture not in self.ARCHITECTURES:
            raise ValueError(f'Unknown guided architecture: {architecture}')
        self.hidden, self.auxiliary_count, self.architecture = hidden, auxiliary_count, architecture
        self.core = ContextActorCritic(vocabulary_size, hidden,
                                       residual_blocks=2 if architecture=='deep_residual' else 0)
        self.feature_actor = nn.Sequential(nn.Linear(24, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.auxiliary = nn.Linear(2*hidden, auxiliary_count) if auxiliary_count else None
        if architecture=='field_attention':
            self.field_query=nn.Linear(2*hidden,hidden)
            self.field_key=nn.Linear(hidden,hidden)
            self.field_actor=nn.Sequential(nn.Linear(3*hidden,hidden),nn.Tanh(),nn.Linear(hidden,1))
            nn.init.zeros_(self.field_actor[-1].weight)
            nn.init.zeros_(self.field_actor[-1].bias)
        if architecture=='split_actor_critic':
            self.value_state=TreePool(vocabulary_size,hidden,hierarchical=True)
            self.value_norm=nn.LayerNorm(2*hidden)
        if architecture=='spatial':
            self.spatial=SpatialBoardBranch(game,symbols,hidden)
        # Initial greedy decisions exactly retain the frozen prior.
        for layer in (self.core.actor[-1], self.feature_actor[-1]):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)

    def forward(self, records, device='cpu'):
        sr, so, ar, ao, ast, n = batch_inputs(records, device)
        if self.architecture=='field_attention':
            pooled,fields,field_owners=self.core.state.field_vectors(sr,so,n)
        else:pooled=self.core.state(sr,so,n)
        context = self.core.context_norm(pooled)
        choices = self.core.choice_norm(self.core.action(ar, ao, len(ast)))
        own = context[ast]
        x = torch.as_tensor(np.concatenate([r['features'] for r in records]), device=device)
        prior = torch.as_tensor(np.concatenate([r['prior'] for r in records]), device=device)
        logits = (self.core.actor(torch.cat((own, choices, own*choices), -1)).squeeze(-1)
                  + self.feature_actor(x).squeeze(-1) + prior)
        if self.architecture=='field_attention':
            scores=self.field_query(choices) @ self.field_key(fields).T / math.sqrt(self.hidden)
            scores=scores.masked_fill(ast[:,None]!=field_owners[None,:],-torch.inf)
            weights=torch.softmax(scores,-1)
            attended=weights @ fields
            logits=logits+self.field_actor(torch.cat((choices,attended),-1)).squeeze(-1)
        if self.architecture=='spatial':
            logits=logits+self.spatial(records,self.core.state.encode_nodes(sr),choices)
        counts = [len(r['prior']) for r in records]
        padded = nn.utils.rnn.pad_sequence(logits.split(counts), batch_first=True,
                                           padding_value=-torch.inf)
        value_context=(self.value_norm(self.value_state(sr,so,n))
                       if self.architecture=='split_actor_critic' else context)
        values = self.core.critic(value_context).squeeze(-1)
        auxiliary = self.auxiliary(value_context) if self.auxiliary is not None else None
        return padded, values, auxiliary


def base_policy(game, spec, seed=0):
    # The actual played policy owns any repetition guard, not the advice call.
    spec = dict(spec); spec.pop('decision_guard', None)
    return make_policy(game_class(game), spec, seed)


def encode_record(game, encoder, base, observation, actions, anchor_scale=1.):
    if not actions: raise ValueError('Empty legal candidates')
    cls = game_class(game)
    features = np.asarray(action_features(cls, observation, actions), np.float32)
    normalized = np.sign(features)*np.log1p(np.abs(features))/5.
    if hasattr(base, 'prior_weights') and hasattr(base, 'model'):
        x, prior = prepare(features, base.prior_weights)
        with torch.inference_mode(): logits, _ = base.model(*collate([dict(x=x, prior=prior)], 'cpu'))
        prior = logits[0].numpy().astype(np.float32).copy()
        prior -= prior.max()
        prior = np.maximum(prior, -30.)
    else:
        action = base.decide(observation, actions)
        prior = np.full(len(actions), -3.-math.log(len(actions)), np.float32)
        prior[actions.index(action)] = 0.
    encoded, owners = encoder.encode_actions(actions)
    return dict(state=encoder.encode(observation), actions=encoded, owners=owners,
                features=normalized, prior=np.asarray(prior*anchor_scale, np.float32))


def save_model(path, model, encoder, metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(format=FORMAT, encoding=encoder.metadata, hidden=model.hidden,
                   architecture=model.architecture,
                   symbols=[k for k,v in sorted(encoder.symbols.items(),key=lambda x:x[1])],
                   auxiliary_count=model.auxiliary_count, metadata=metadata,
                   model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    temporary = path.with_suffix('.part'); torch.save(payload, temporary); temporary.replace(path)


def load_model(path, game, device='cpu', expected_hash=None):
    path = Path(path)
    if expected_hash and hashlib.sha256(path.read_bytes()).hexdigest()!=expected_hash:
        raise ValueError('Guided model checksum mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    symbols=payload.get('symbols')
    sidecar=path.parent/'vocabulary.json'
    if symbols is None and sidecar.exists():
        frozen=json.loads(sidecar.read_text())
        if frozen['game']!=game:raise ValueError('Frozen vocabulary game mismatch')
        symbols=frozen['symbols']
    encoder = PublicTreeEncoder(game,symbols=symbols)
    if payload.get('format')!=FORMAT or payload.get('encoding')!=encoder.metadata:
        raise ValueError('Guided checkpoint game/rules/encoding mismatch')
    if any(v.dtype!=torch.float32 or not torch.isfinite(v).all() for v in payload['model'].values()):
        raise ValueError('Expected finite FP32 weights')
    model = GuidedActorCritic(encoder.metadata['vocabulary_size'], payload['hidden'],
                              payload['auxiliary_count'],payload.get('architecture','pooled'),
                              game=game,symbols=encoder.symbols)
    model.load_state_dict(payload['model'], strict=True)
    return model.to(device).eval(), encoder, payload['metadata']


class GuidedPolicy:
    def __init__(self, game, spec, seed=0, model=None, encoder=None, metadata=None, record=False):
        torch.set_num_threads(1)
        if model is None:
            model, encoder, metadata = load_model(spec['path'], game, expected_hash=spec.get('sha256'))
        self.game, self.model, self.encoder, self.metadata = game, model.eval(), encoder, metadata
        self.base = base_policy(game, metadata['base_spec'], seed)
        self.rng = np.random.default_rng(seed)
        self.stochastic = spec.get('stochastic', False)
        self.sampling_temperature=float(spec.get('sampling_temperature',metadata.get('sampling_temperature',1.)))
        if not math.isfinite(self.sampling_temperature) or self.sampling_temperature<=0:
            raise ValueError('Positive finite sampling temperature required')
        self.record, self.records = record, []

    def decide(self, observation, actions):
        row = encode_record(self.game, self.encoder, self.base, observation, actions,
                            self.metadata.get('anchor_scale', 1.))
        with torch.inference_mode():
            logits, values, _ = self.model([row])
            temperature=self.sampling_temperature if self.stochastic else 1.
            logp = torch.log_softmax(logits[0]/temperature, -1).numpy()
        if self.stochastic:
            probabilities = np.exp(logp.astype(np.float64)); probabilities /= probabilities.sum()
            index = int(self.rng.choice(len(actions), p=probabilities))
        else: index = int(logp.argmax())
        if self.record:
            row.update(action=index, old_logp=float(logp[index]), value=float(values[0]),
                       sampling_temperature=temperature)
            self.records.append(row)
        return actions[index]
