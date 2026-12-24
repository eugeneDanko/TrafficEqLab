"""Streaming partition identities and the scientific scope of training."""

from copy import deepcopy
from types import SimpleNamespace
import weakref

import pytest

from transport_equilibrium.experiments.identity import operation_key, partition_fingerprint, training_inputs


class View:
    def __init__(self, ids=(1, 2, 3), partition="train", **edits):
        self.sample_ids = ids
        self.partition = partition
        self.edits = edits

    def __len__(self):
        return len(self.sample_ids)

    def iter_metadata(self):
        for oid in self.sample_ids:
            fields = dict(sample_id=oid, nodes=3, edges=4, topology_hash="a", graph_hash="b",
                          network_hash="c", demand_hash="d", problem_hash="e",
                          solution_hash="f", sample_hash="g")
            yield SimpleNamespace(**(fields | self.edits))


@pytest.mark.parametrize("field", [
    "nodes", "edges", "topology_hash", "graph_hash", "network_hash", "demand_hash",
    "problem_hash", "solution_hash", "sample_hash",
])
def test_sample_identity(field):
    assert partition_fingerprint(View()) != partition_fingerprint(View(**{field: 10}))


def test_order_membership_partition_and_coverage():
    values = [View(), View((2, 1, 3)), View((1, 2, 4)), View(partition="val")]
    assert len({partition_fingerprint(v) for v in values}) == 4
    for v in (View(()), View(sample_id=3)):
        with pytest.raises(ValueError):
            partition_fingerprint(v)
    short = View()
    short.iter_metadata = View((1, 2)).iter_metadata
    with pytest.raises(ValueError):
        partition_fingerprint(short)


def test_constant_number_of_live_rows():
    live = weakref.WeakSet()

    class Row:
        pass

    class Stream(View):
        def iter_metadata(self):
            for source in super().iter_metadata():
                row = Row()
                vars(row).update(vars(source))
                live.add(row)
                assert len(live) <= 3
                yield row

    partition_fingerprint(Stream(range(10000)))
    assert not live


def test_training_identity_inclusions_and_exclusions():
    condition = dict(data={"project_id": "P", "split_id": "S1"},
                     model={"architecture": "hetgat-v1", "scheme": {"decoder": "kan"}},
                     representation={"adapter": "graph", "preprocessing": "identity", "data_spec": {}},
                     training={"epochs": 4, "loss": {"mse": 1.0}, "selection": "first"},
                     evaluation={"partition": "val"}, versions=dict(training=1, representation=1, evaluation=1))
    fingerprints = dict(train="t", val="v", test="x")

    def key(c=condition, parts=fingerprints, model=42, shuffle=7):
        return operation_key("TrainModel", training_inputs(c, parts, model, shuffle))

    expected = key()
    assert expected == key(dict(condition, data={}, evaluation={"partition": "test"},
                                versions=dict(condition["versions"], evaluation=2)),
                           dict(fingerprints, test="y"))
    assert expected != key(model=43)
    assert expected != key(shuffle=8)
    for role in ("train", "val"):
        assert expected != key(parts=dict(fingerprints, **{role: "other"}))
    for section, field in (("model", "scheme"), ("model", "architecture"),
                           ("representation", "preprocessing"), ("representation", "adapter"),
                           ("representation", "data_spec"), ("training", "epochs"), ("training", "loss"),
                           ("training", "selection"), ("versions", "representation"), ("versions", "training")):
        changed = deepcopy(condition)
        changed[section][field] = "different"
        assert expected != key(changed)
