"""EXP-003.2.1: full effective descriptions with no SPL, weights or model build."""

from dataclasses import FrozenInstanceError
from itertools import product
import json
import subprocess
import sys

import pytest

from transport_equilibrium.artifacts.schemes import SchemeDescriptor, describe_scheme
from transport_equilibrium.core.hashing import canonical_bytes, content_hash
from transport_equilibrium.models import EdgeArchitecture, HetGATArchitecture, MLPArchitecture, MPNNArchitecture


ARCHITECTURES = (MLPArchitecture, EdgeArchitecture, MPNNArchitecture, HetGATArchitecture)
MAX = 2**63 - 1
VECTORS = [
    ("mlp", "VR", "3c56d6ac000e3eb4a631048e98772215dd694fd89db05480a4cd45bbf7b60d0f"),
    ("kan", "VR", "3b0824a08e752ede733fb0f619e1b4b4ebb0ff0ac18a161e6f2c83d1971bd44e"),
    ("kan", "RV", "2475c620a90a5143501227b6733df3a75868089dfceacabc37f141dd0728bed0"),
]


def descriptor(cls=HetGATArchitecture, **options):
    arch = cls()
    return describe_scheme(arch, arch.create_scheme(**options))


@pytest.mark.parametrize("decoder,order,digest", VECTORS)
def test_control_vector(decoder, order, digest):
    d = descriptor(hidden_dim=32, all_bpr=True, decoder=decoder, order=order)
    expected = dict(format_version=1, architecture="hetgat-v1",
                    scheme=dict(version=1, hidden_dim=32, all_bpr=True, variant="C",
                                od_use="both", order=order, decoder=decoder,
                                virtual_score="add", road_score="add"))
    assert d.to_dict() == expected
    assert content_hash("scheme", expected, version=1) == d.scheme_hash == digest
    expected["scheme"] = dict(reversed(expected["scheme"].items()))
    assert SchemeDescriptor.from_dict(dict(reversed(expected.items()))) == d


@pytest.mark.parametrize("cls", ARCHITECTURES)
def test_round_trip_and_experiment_defaults(cls):
    from transport_equilibrium.experiments import compile_design, iter_configured_conditions

    request = dict(data=dict(split_id="SPL-0001"), model=dict(architecture=cls.name), training=dict(epochs=1))
    row, = iter_configured_conditions(compile_design(condition=request))
    configured = row.to_dict()["condition"]["model"]
    d = descriptor(cls)
    assert d.architecture == configured["architecture"]
    assert d.to_dict()["scheme"] == configured["scheme"]
    restored = SchemeDescriptor.from_dict(json.loads(canonical_bytes(d.to_dict())))
    arch, scheme = restored.restore()
    assert type(arch) is cls and scheme == cls.create_scheme()
    assert restored == d == describe_scheme(arch, scheme)
    a2, s2 = restored.restore()
    assert a2 is not arch and s2 is not scheme


def test_scheme_space_and_normalization():
    assert descriptor(variant="C") == descriptor(variant="C", od_use="both")
    assert descriptor(variant="B").scheme["od_use"] == "both"
    assert descriptor(variant="A").scheme["od_use"] is None
    assert descriptor(EdgeArchitecture).scheme == descriptor(MPNNArchitecture).scheme
    assert descriptor(EdgeArchitecture).scheme_hash != descriptor(MPNNArchitecture).scheme_hash
    scores = ("add", "multiply")
    seen = set()
    for variant, order, decoder, virtual, road, bpr, width in product(
            "ABC", ("VR", "RV"), ("kan", "mlp"), scores, scores, (True, False), (8, 32)):
        for mode in ([None] if variant == "A" else ["both", "modifier", "value"]):
            d = descriptor(variant=variant, order=order, decoder=decoder, od_use=mode,
                           virtual_score=virtual, road_score=road, all_bpr=bpr, hidden_dim=width)
            assert d.scheme_hash not in seen
            seen.add(d.scheme_hash)
            assert describe_scheme(*SchemeDescriptor.from_dict(d.to_dict()).restore()) == d
    assert len(seen) == 448
    assert len({descriptor(MLPArchitecture, hidden_dims=dims, activation=act, include_bpr=bpr).scheme_hash
                for dims, act, bpr in product([(4, 8), (8, 4)], ["relu", "silu"], [False, True])}) == 8


def test_independent_mutable_exports_and_frozen_parameters():
    source = descriptor(MLPArchitecture, hidden_dims=(MAX, 1)).to_dict()
    direct = SchemeDescriptor(**source)
    loaded = SchemeDescriptor.from_dict(source)
    before = loaded.scheme_hash
    source["scheme"]["hidden_dims"].clear()
    direct.to_dict()["scheme"]["hidden_dims"][0] = 9
    loaded.to_dict()["scheme"].clear()
    assert loaded == direct and direct.scheme_hash == before
    assert loaded.to_dict()["scheme"]["hidden_dims"] == [MAX, 1]
    assert loaded.restore()[1].hidden_dims == (MAX, 1)
    assert descriptor(EdgeArchitecture, hidden_dim=MAX).restore()[1].hidden_dim == MAX
    with pytest.raises(FrozenInstanceError):
        direct.architecture = "other"
    with pytest.raises(TypeError):
        direct.scheme["activation"] = "relu"
    with pytest.raises(TypeError):
        loaded.scheme["hidden_dims"][0] = 3


class Text(str):
    pass


def reject(doc, section="scheme"):
    for invoke in (lambda: SchemeDescriptor.from_dict(doc), lambda: SchemeDescriptor(**doc)):
        with pytest.raises(ValueError, match=section):
            invoke()


@pytest.mark.parametrize("cls", ARCHITECTURES)
def test_closed_sections(cls):
    doc = descriptor(cls).to_dict()
    for field in doc:
        with pytest.raises(ValueError, match="descriptor"):
            SchemeDescriptor.from_dict({k: v for k, v in doc.items() if k != field})
    for field in doc["scheme"]:
        reject(dict(doc, scheme={k: v for k, v in doc["scheme"].items() if k != field}))
    for extra in ("self", "format_version", "split_id", "weights", "loss", "model_seed", "transform"):
        reject(dict(doc, scheme=dict(doc["scheme"], **{extra: 1})))
    for bad in (None, [], dict(doc, self=True), dict(doc, scheme_hash="0"*64),
                {Text(k): v for k, v in doc.items()}):
        with pytest.raises(ValueError, match="descriptor"):
            SchemeDescriptor.from_dict(bad)
    reject(dict(doc, scheme={Text(k): v for k, v in doc["scheme"].items()}))


@pytest.mark.parametrize("value", [True, False, None, 1.0, "1", 0, 2, MAX+1])
def test_version_and_architecture(value):
    doc = descriptor().to_dict()
    reject(dict(doc, format_version=value), "format_version")
    reject(dict(doc, scheme=dict(doc["scheme"], version=value)))
    reject(dict(doc, architecture=value), "architecture")


@pytest.mark.parametrize("field,value", [
    ("hidden_dim", MAX+1), ("hidden_dim", True), ("hidden_dim", 8.0), ("all_bpr", 1),
    ("variant", Text("C")), ("order", "V"), ("od_use", None), ("od_use", "auto"),
    ("virtual_score", "sum"), ("road_score", []), ("decoder", "KAN"),
])
def test_graph_rejects_noncanonical_values(field, value):
    doc = descriptor().to_dict()
    reject(dict(doc, scheme=dict(doc["scheme"], **{field: value})))
    reject(dict(doc, scheme=dict(doc["scheme"], variant="A", od_use="both")))
    reject(dict(doc, scheme=dict(doc["scheme"], variant="B", od_use=None)))


@pytest.mark.parametrize("dims", [(16,), [], [0], [True], [8.], [MAX+1], ["8"], None])
def test_flat_wire_widths(dims):
    doc = descriptor(MLPArchitecture).to_dict()
    reject(dict(doc, scheme=dict(doc["scheme"], hidden_dims=dims)))


def test_wrong_family_spoofed_architecture_and_mutated_scheme():
    class Fake:
        name = "edge-v1"

    class Derived(EdgeArchitecture):
        pass

    for cls in ARCHITECTURES:
        arch = cls()
        scheme = cls.create_scheme()
        for other in ARCHITECTURES:
            wrong = other.create_scheme()
            if type(wrong) is not type(scheme):
                with pytest.raises(ValueError, match="scheme"):
                    describe_scheme(arch, wrong)
        for name in ("unknown", "edge-v2", Text("edge-v1"), "transport_equilibrium.models.EdgeArchitecture"):
            reject(dict(descriptor(cls).to_dict(), architecture=name), "architecture")
    for fake in (Fake(), Derived(), EdgeArchitecture, "edge-v1"):
        with pytest.raises(ValueError, match="architecture"):
            describe_scheme(fake, EdgeArchitecture.create_scheme())
    arch = EdgeArchitecture()
    arch.name = "mpnn-v1"
    with pytest.raises(ValueError, match="architecture"):
        describe_scheme(arch, arch.create_scheme())
    flat = MLPArchitecture.create_scheme()
    object.__setattr__(flat, "hidden_dims", [32, 16])
    with pytest.raises(ValueError, match="hidden_dims"):
        describe_scheme(MLPArchitecture(), flat)
    with pytest.raises(ValueError, match="scheme"):
        descriptor(MLPArchitecture, hidden_dims=(MAX+1,))


@pytest.mark.parametrize("cls", ARCHITECTURES)
def test_architecture_must_have_no_instance_overrides(cls):
    for name, value in (("messages", True), ("build", lambda *args: pytest.fail("overridden build")),
                        ("create_scheme", lambda **kwargs: pytest.fail("overridden factory"))):
        arch = cls()
        scheme = arch.create_scheme()
        setattr(arch, name, value)
        with pytest.raises(ValueError, match="architecture"):
            describe_scheme(arch, scheme)


@pytest.mark.parametrize("field", ["variant", "od_use", "order", "virtual_score", "road_score", "decoder"])
def test_corrupt_text_in_effective_scheme(field):
    arch = HetGATArchitecture()
    scheme = arch.create_scheme()
    object.__setattr__(scheme, field, Text(getattr(scheme, field)))
    with pytest.raises(ValueError, match="scheme"):
        describe_scheme(arch, scheme)


def test_new_process_without_registry_weights_or_experiments(tmp_path):
    payload = [{"doc": d.to_dict(), "hash": d.scheme_hash} for d in map(descriptor, ARCHITECTURES)]
    script = """
import json, sys
def audit(event, args):
    if event == 'sqlite3.connect':
        raise AssertionError('registry access')
sys.addaudithook(audit)
from transport_equilibrium.artifacts.schemes import SchemeDescriptor, describe_scheme
for row in json.load(sys.stdin):
    d = SchemeDescriptor.from_dict(row["doc"])
    assert describe_scheme(*d.restore()).scheme_hash == row["hash"]
assert not {"torch", "h5py", "numpy", "networkx", "transport_equilibrium.experiments"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", script],
                   cwd=tmp_path, input=json.dumps(payload), text=True, timeout=30, check=True)
    assert not list(tmp_path.iterdir())
