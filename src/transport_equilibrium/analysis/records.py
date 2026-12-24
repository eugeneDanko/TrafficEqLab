"""Immutable records. Nested documents are decoded only into caller-owned copies."""

from collections.abc import Mapping
from dataclasses import dataclass
import json

from ..artifacts.references import PublicationRef
from ..experiments.records import Path, ResolvedCondition
from ..registry.repositories.executions import Attempt


class AnalysisError(ValueError):
    def __init__(self, reason, *, node_id=None, case_index=None, repetition_index=None):
        self.reason = reason
        self.node_id = node_id
        self.case_index = case_index
        self.repetition_index = repetition_index
        super().__init__(f"{reason} (case={case_index}, repetition={repetition_index}, node={node_id})")


@dataclass(frozen=True, slots=True)
class ObservationKey:
    project_id: str
    experiment_id: str
    execution_id: str
    case_index: int
    repetition_index: int


@dataclass(frozen=True, slots=True)
class NodeState:
    node_id: str
    kind: str
    status: str
    error: str | None
    attempts: tuple[Attempt, ...]
    reference: PublicationRef | None
    result_hash: str | None
    blocked_by: str | None
    computation_key: str | None
    requires_test_approval: bool
    _procedure: bytes | None
    _training_inputs: bytes | None = None
    pinned_reference: PublicationRef | None = None
    explicit_model: bool = False

    @property
    def last_attempt(self):
        return self.attempts[-1] if self.attempts else None

    @property
    def procedure(self):
        return json.loads(self._procedure) if self._procedure else None

    @property
    def partition(self):
        return self.procedure["evaluation"]["partition"] if self._procedure else None

    @property
    def missing_reason(self):
        if self.reference is None and self.kind in ("TrainModel", "EvaluateModel"):
            return self.status
        return None

    # Physical evidence and identities derived from it belong to later checks.
    verification = "NOT_CHECKED"
    training_id = None
    evaluation_key = None


@dataclass(frozen=True, slots=True)
class Observation:
    key: ObservationKey
    condition: ResolvedCondition
    condition_hash: str
    run_hash: str
    model_seed: int
    shuffle_seed: int
    parent_seed: int | None
    group_path: Path
    choices: Mapping[str, str]
    load_id: str
    inspect_id: str
    prepare_id: str
    dataset: PublicationRef
    split: PublicationRef
    scheme: PublicationRef
    training: NodeState
    evaluation: NodeState

    @property
    def train_node_id(self):
        return self.training.node_id

    @property
    def evaluate_node_id(self):
        return self.evaluation.node_id

    @property
    def seed_source(self):
        return "explicit" if self.parent_seed is None else "derived"

    @property
    def has_model_only(self):
        return self.training.reference is not None and self.evaluation.reference is None
