"""Trusted runtime for the frozen Harmonies white-box opponents."""

import importlib.util
from pathlib import Path

from .evaluate import file_hash


P0_HASHES = {
    'p0': 'd98bf32d5857ab309713cfe14f917cdb995d7d7ca95aa3d6ffd6afecc896bcb8',
    'bridge.py': '04d3d6c2e36903b4e558bd5894ad083e8fcbf9047868006d8b7736ebda3a2e8e',
    'catalog.json': 'a4874a23792c530d1a2af8f05d7c3ddd818ee93aa5dd2280ee835eb53ee3b43f',
}
WEAK_SHA256 = '3ed10d49027b40a1bb114cb0a193140b9af648119e55fd2e760b88e17305f947'
TURN_SECONDS = {'strong': 18.0, 'middle': 0.08, 'weak': 0.08}
GAME_SECONDS = 120


class HarmoniesTierArtifacts:
    """Verify the evaluator's local artifacts once before opening games."""

    def __init__(self, p0_root, weak_binary=None):
        root = Path(p0_root).resolve()
        for name, expected in P0_HASHES.items():
            if file_hash(root / name) != expected:
                raise ValueError(f'Frozen Harmonies P0 artifact changed: {name}')
        self.p0 = root / 'p0'
        self.weak = Path(weak_binary).resolve() if weak_binary is not None else None
        if self.weak is not None and file_hash(self.weak) != WEAK_SHA256:
            raise ValueError('Frozen Harmonies weak binary changed')
        spec = importlib.util.spec_from_file_location('boardbench_harmonies_p0_bridge', root / 'bridge.py')
        self.bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.bridge)

    def make_policy(self, tier, seat):
        """Create a fresh callable for one seat in one official game."""
        if tier not in TURN_SECONDS or seat not in (0, 1):
            raise ValueError('Invalid Harmonies tier or seat')
        binary = self.weak if tier == 'weak' else self.p0
        if binary is None:
            raise ValueError('The Harmonies weak tier requires its frozen binary')
        return _HarmoniesPolicy(self.bridge, binary, TURN_SECONDS[tier], seat)


class _HarmoniesPolicy:
    def __init__(self, bridge, binary, turn_seconds, seat):
        self.bridge = bridge
        self.seat = seat
        self.events = []
        self.cpu_seconds = 0.0

        class CappedPolicy(bridge.Policy):
            def allowance(policy, outer):
                return min(turn_seconds, super().allowance(outer))

        self.planner = CappedPolicy(cap=GAME_SECONDS, log=self._record)
        self.planner.binary = binary

    def _record(self, event, *_args):
        self.events.append(event)

    def __call__(self, env):
        if env.game_id != 'harmonies' or env.current_player != self.seat:
            raise ValueError('Harmonies planner called with the wrong game or actor')
        observation = env.observe(self.seat)
        legal = env.legal_actions(self.seat)
        started = self.bridge.cpu_used()
        if len({self.bridge.action_key(action, observation) for action in legal}) != len(legal):
            raise ValueError('Harmonies legal action mapping collision')
        outer = {'seat': self.seat, 'observation': observation,
                 'budget': {'limits': {'cpu_core_seconds': GAME_SECONDS}}}
        indexed = [{'action': action, 'action_index': index} for index, action in enumerate(legal)]
        self.planner.start = self.bridge.cpu_used() - self.cpu_seconds
        index = self.planner(outer, indexed)
        self.cpu_seconds += self.bridge.cpu_used() - started
        if type(index) is not int or not 0 <= index < len(legal):
            raise ValueError('Harmonies planner returned an illegal action index')
        return legal[index]
