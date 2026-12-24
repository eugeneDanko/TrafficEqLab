"""Selection of an adapter and streaming inspection of a registered split."""

from dataclasses import dataclass, fields

from ..dataloading.loader import DataModule, Sampler, safe_inputs, uint64
from ..preprocessing.transforms import fit
from ..dataloading.contracts import InputSignature, Adapter, CompatibilityIssue, CompatibilityReport, PhysicalBatch

AUTO = "auto"


def resolve(architecture, scheme, adapter):
    req = architecture.get_requirements(scheme)
    default = architecture.get_default_adapter(scheme)
    if type(adapter) is str and adapter == AUTO:
        return default
    if not isinstance(adapter, Adapter) or adapter.name != req.adapter:
        raise ValueError(f"Expected adapter {req.adapter}")
    return _CheckedAdapter(adapter, default)


@dataclass(frozen=True, slots=True)
class _CheckedAdapter:
    """A supplied implementation must reproduce the registered wire format."""

    actual: Adapter
    reference: Adapter

    @property
    def name(self):
        return self.reference.name

    def describe(self, row, req, output):
        expected = self.reference.describe(row, req, output)
        if self.actual.describe(row, req, output) != expected:
            raise ValueError("Adapter declared a different DataSpec")
        return expected

    @staticmethod
    def compare(value, expected):
        import numpy as np
        if isinstance(expected, np.ndarray):
            if (not isinstance(value, np.ndarray) or value.dtype != expected.dtype
                    or not np.array_equal(value, expected)):
                raise ValueError("Adapter changed field order, values or dtype")
        elif value != expected:
            raise ValueError("Adapter changed batch mapping")

    def statistics_rows(self, inputs, spec):
        for row, expected in zip(self.actual.statistics_rows(inputs, spec),
                                 self.reference.statistics_rows(inputs, spec), strict=True):
            self.compare(row, expected)
            yield row

    def collate(self, inputs, spec, transform):
        expected = self.reference.collate(inputs, spec, transform)
        result = self.actual.collate(inputs, spec, transform)
        if not isinstance(result, PhysicalBatch):
            raise ValueError("Expected physical batch")
        for field in fields(expected):
            self.compare(getattr(result, field.name), getattr(expected, field.name))
        return result


def inspect_model(*, split, architecture, scheme, adapter=AUTO):
    adapter = resolve(architecture, scheme, adapter)
    req = architecture.get_requirements(scheme)
    output = architecture.get_output_spec(scheme)
    if (split.registration.preview_hash != split.preview.preview_hash
            or split.registration.audit_hash != split.audit.audit_hash):
        raise ValueError("Inconsistent split registration")
    spec = None
    issues = {}
    for part in ("train", "val", "test"):
        view = getattr(split, part)
        if (view.partition != part or view.registration != split.registration
                or view.sample_ids != split.preview.partitions[part]):
            raise ValueError(f"Foreign split view: {part}")
        count = 0
        for row in view.iter_metadata():
            if row.sample_id != view.sample_ids[count]:
                raise ValueError(f"Wrong metadata membership in {part}")
            count += 1
            if spec is None:
                signature = InputSignature(row.nodes, row.edges, row.topology_hash, row.network_hash)
                spec = adapter.describe(signature, req, output)
                architecture.validate_data(scheme, spec)
            fields = ("nodes", "edges", "topology_hash") if req.fixed_topology else ()
            if req.fixed_network:
                fields += ("network_hash",)
            for name in fields:
                expected, actual = getattr(spec, name), getattr(row, name)
                if expected != actual:
                    reason = "variable BPR or network for Q-only" if name == "network_hash" else name
                    issues.setdefault((part, name), CompatibilityIssue(
                        part, str(row.sample_id), reason, expected, actual))
        if not count or count != len(view):
            raise ValueError(f"Incomplete split view: {part}")
    return CompatibilityReport(spec, tuple(issues.values()), warnings=getattr(req, "warnings", ()))


@dataclass(frozen=True, slots=True)
class ModelPipeline:
    architecture: object
    scheme: object
    data: DataModule
    seed: int

    def build(self):
        return self.architecture.build(self.scheme, self.data.spec, seed=self.seed)


def _preprocessing_mode(spec, preprocessing):
    """Select the mode from a representation class or its bound instance."""
    allowed = getattr(spec, "transforms", ("standardize", "identity"))
    if preprocessing is None:
        preprocessing = allowed[0]
    if preprocessing not in allowed:
        raise ValueError(f"Expected preprocessing in {allowed}")
    return preprocessing


def prepare_model(*, split, architecture, scheme, adapter=AUTO, batch_size=32, seed=42,
                  shuffle_seed=7, preprocessing=None):
    """Inspect all metadata, validate train arrays and fit only on train, in source order."""
    uint64(seed)
    sampler = Sampler(batch_size, shuffle_seed)
    spec = inspect_model(split=split, architecture=architecture, scheme=scheme, adapter=adapter).require()
    adapter = resolve(architecture, scheme, adapter)

    preprocessing = _preprocessing_mode(spec, preprocessing)

    def training_rows():
        for rows in split.train.iter_batches(batch_size=batch_size):
            for sample in rows:
                yield from adapter.statistics_rows(safe_inputs(sample), spec)

    if preprocessing == "identity":
        for _ in training_rows():
            pass
    transform = fit(training_rows(), spec.width, preprocessing)
    # Verify the actual collation before allocating weights, without reading validation or test.
    first = split.train.read_positions((0,))[0]
    adapter.collate((safe_inputs(first),), spec, transform)
    return ModelPipeline(architecture, scheme, DataModule(split, sampler, adapter, spec, transform), seed)
