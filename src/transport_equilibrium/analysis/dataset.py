"""An immutable view of one already loaded Execution. No project handle is retained."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from types import MappingProxyType

from ..artifacts.references import PublicationRef
from .diagnostics import ConditionSummary, overview, summarize_conditions
from .observations import build
from .records import NodeState, Observation


@dataclass(frozen=True, slots=True)
class AnalysisDataset:
    reference: PublicationRef
    execution_id: str
    plan_hash: str
    status: str
    policy: str
    _specification: bytes
    _design: bytes
    _nodes: Mapping[str, NodeState]
    _positions: Mapping[tuple[int, int], Observation]
    _conditions: tuple[ConditionSummary, ...]

    @classmethod
    def from_execution(cls, state):
        """Use project.experiments.execution(eid) to establish authenticity first."""
        ref, specification, design, nodes, positions = build(state)
        return cls(ref, state.execution_id, state.experiment.plan_hash, state.status, state.policy,
                   specification, design, MappingProxyType(nodes), MappingProxyType(positions),
                   summarize_conditions(positions.values()))

    @property
    def project_id(self):
        return self.reference.project_id

    @property
    def experiment_id(self):
        return self.reference.object_id

    @property
    def specification(self):
        return json.loads(self._specification)

    @property
    def design(self):
        return json.loads(self._design)

    def observations(self):
        return tuple(self._positions.values())

    def observation(self, *, case_index: int, repetition_index: int):
        for i in (case_index, repetition_index):
            if type(i) is not int:
                raise TypeError("Expected integer indices")
            if i < 0:
                raise ValueError("Indices start at zero")
        return self._positions[case_index, repetition_index]

    def node(self, node_id):
        return self._nodes[node_id]

    def conditions(self):
        return self._conditions

    def overview(self):
        return overview(self._positions.values(), self._nodes.values(), self._conditions)
