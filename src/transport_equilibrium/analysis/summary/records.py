"""Detached evidence. Decoded mappings are copies owned by the caller."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import json
from uuid import UUID

from ...artifacts.references import PublicationRef
from ..records import ObservationKey


@dataclass(frozen=True, slots=True)
class TrainingSummary:
    project_id: str
    training_id: UUID
    scheme: PublicationRef
    split: PublicationRef
    train_fingerprint: str
    val_fingerprint: str
    computation_key: str
    model_seed: int
    shuffle_seed: int
    completed_at: str
    seconds: float
    best_epoch: int
    best_val_mae_smp: float
    _model: bytes
    _representation: bytes
    _training: bytes
    _versions: bytes
    _numerical_policy: bytes
    _environment: bytes
    _origin: bytes

    @property
    def model(self):
        return json.loads(self._model)

    @property
    def representation(self):
        return json.loads(self._representation)

    @property
    def training(self):
        return json.loads(self._training)

    @property
    def versions(self):
        return json.loads(self._versions)

    @property
    def numerical_policy(self):
        return json.loads(self._numerical_policy)

    @property
    def environment(self):
        return json.loads(self._environment)

    @property
    def origin(self):
        return json.loads(self._origin)


@dataclass(frozen=True, slots=True)
class ModelSummary:
    reference: PublicationRef
    training_id: UUID
    scheme: PublicationRef
    split: PublicationRef
    architecture: str
    role: str
    epoch: int
    bundle_version: int
    model_hash: str
    weights_sha256: str
    transform_hash: str
    verification: str = "VERIFIED"

    @property
    def model_id(self):
        return self.reference.object_id


@dataclass(frozen=True, slots=True)
class ModelDiagnostic:
    stage: str
    reason: str
    detail: str
    verification: str
    reference: PublicationRef | None
    node_id: str
    keys: tuple[ObservationKey, ...]


@dataclass(frozen=True, slots=True)
class ModelUse:
    key: ObservationKey
    run_hash: str
    train_node_id: str
    status: str
    selection: str
    reference: PublicationRef | None
    verification: str
    reason: str | None
    source_relation: str | None
    training: TrainingSummary | None
    model: ModelSummary | None

    @property
    def origin(self):
        return self.training.origin if self.training else None


@dataclass(frozen=True, slots=True)
class ModelSummaries:
    reference: PublicationRef
    execution_id: str
    plan_hash: str
    positions: tuple[ModelUse, ...]
    trainings: Mapping[tuple[str, UUID], TrainingSummary]
    models: Mapping[PublicationRef, ModelSummary]
    diagnostics: tuple[ModelDiagnostic, ...]
    _by_key: Mapping[ObservationKey, ModelUse]

    def position(self, key: ObservationKey) -> ModelUse:
        return self._by_key[key]

    def overview(self):
        """Counts are confirmed lower bounds when some outputs could not be verified."""
        nodes = {p.train_node_id: p for p in self.positions}
        refs = {p.reference for p in self.positions if p.reference}
        relations = {p.training.training_id: p.source_relation for p in self.positions if p.training}
        verified = sum(p.model is not None for p in self.positions)
        linked = sum(p.reference is not None for p in self.positions)
        new = sum(r == "OWN" for r in relations.values())
        return dict(
            positions=len(self.positions), positions_with_mdl=linked,
            positions_without_mdl=len(self.positions)-linked, verified_positions=verified,
            unverified_positions=linked-verified, unique_runs=len({p.run_hash for p in self.positions}),
            train_nodes=len(nodes), selection_by_node=dict(Counter(p.selection for p in nodes.values())),
            unique_references=len(refs), verified_models=len(self.models),
            unverified_references=len(refs)-len(self.models), confirmed_trainings=len(self.trainings),
            new_trainings=new, previous_trainings=len(self.trainings)-new,
            source_by_training=dict(Counter(relations.values())),
            origin_by_training=dict(Counter(t.origin["kind"] for t in self.trainings.values())),
            verification_by_position=dict(Counter(p.verification for p in self.positions)),
            all_outputs_verified=linked == verified, complete=verified == len(self.positions))
