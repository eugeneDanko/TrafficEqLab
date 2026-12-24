"""Two different published topologies through the same pipeline as Flat."""

from dataclasses import replace

import pytest

from test_flat_inspection import (BprSpec, GraphSpec, DatasetSpec, DemandGroup, DemandSpec, GenerationRecipe,
                                  GraphGroup, SplitSpec, create, np, published)
from transport_equilibrium.dataloading import SampleInputs
from transport_equilibrium.dataloading.loader import safe_inputs
from transport_equilibrium.generation import generate_graph, generate_bpr
from transport_equilibrium.models import EdgeArchitecture, MPNNArchitecture
from transport_equilibrium.models.common.adapters import GraphAdapter
from transport_equilibrium.pipelines import prepare_model, inspect_model, load_model
from transport_equilibrium.training import Trainer

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    p = create(tmp_path_factory.mktemp("graphs"))
    recipe = GenerationRecipe(
        tuple(GraphGroup(GraphSpec("grid", rows=1, cols=k)) for k in (3, 4)),
        (BprSpec(capacity=60., symmetric=False),),
        tuple(DemandGroup(DemandSpec("uniform", 10*i, active_pairs=int(i != 0))) for i in range(6)),
        seed=42, block_size=3)
    run = p.generation.start(recipe, request_key="gen").run_id
    ids = p.generation.resume(run).sample_ids
    assert len(ids) == 12
    ds = p.datasets.publish(p.datasets.preview(DatasetSpec("samples", sample_ids=ids)), request_key="ds")
    candidate = p.splits.preview(SplitSpec("graphs", ds.dataset_id, "random_problem", 42,
                                           counts=dict(train=7, val=3, test=2)))
    result = p.splits.publish(candidate, audit=p.splits.audit(candidate), request_key="spl")
    return p, p.splits.load(result.split_id)


def chain(n, transit=100):
    graph = generate_graph(GraphSpec("grid", rows=1, cols=n), seed=42)
    profile = generate_bpr(graph, BprSpec(capacity=60, symmetric=False), seed=42)
    q = np.zeros((n, n))
    if n == 4:
        q[[0, 3], 1:3] = [[1000-transit, transit], [transit, 1000-transit]]
    else:
        q[0, 2], q[2, 1] = 15, 5
    return SampleInputs(graph, profile, q)


def pack(data, *inputs):
    from transport_equilibrium.dataloading.torch_backend import convert
    return convert(data.adapter.collate(inputs, data.spec, data.transform))


def exercise(pipe, root):
    d = pipe.data
    rows = d.split.train.read_positions([1, 0, 2])
    a, b, c = map(safe_inputs, rows)
    original = pack(d, a, b, c)
    model = pipe.build().eval()
    with torch.no_grad():
        y = model(original.model_inputs)
        one = [model(pack(d, x).model_inputs) for x in (a, b, c)]
        torch.testing.assert_close(y, torch.cat(one), rtol=1e-12, atol=1e-10)
        other = model(pack(d, c, a, b).model_inputs)
        torch.testing.assert_close(other, torch.cat([one[2], *one[:2]]), rtol=1e-12, atol=1e-10)
        changed = model(pack(d, a, replace(b, demand=b.demand*2), c).model_inputs)
        torch.testing.assert_close(changed[:len(one[0])], y[:len(one[0])], rtol=0, atol=0)
        zero = replace(a, demand=a.demand*0)
        assert not model(pack(d, zero, c).model_inputs)[:len(one[0])].any()
    run = Trainer(epochs=1).fit(pipe)
    assert run.history[0].val.count == len(d.split.val)
    path = run.save(root/"result")
    loaded = load_model(path, expected_hash=run.predictor.model_hash)
    from transport_equilibrium.evaluation import evaluate
    report = evaluate(loaded, d.split, batch_size=2)
    assert report.summary["samples"] == len(d.split.val)
    assert report.summary["mae_smp"] == pytest.approx(run.history[run.best_epoch].val.mae_smp)
    assert report.summary["edges"] == sum(s["edges"] for s in report.samples)
    assert report.summary["gap_count"] == 0
    for x in (a, b, c):
        np.testing.assert_array_equal(run.predictor.predict_inputs(x), loaded.predict_inputs(x))
    return run


@pytest.mark.parametrize("arch", [EdgeArchitecture(), MPNNArchitecture()])
def test_variable_training(mixed, tmp_path, arch):
    _, split = mixed
    scheme = arch.create_scheme(all_bpr=isinstance(arch, MPNNArchitecture))
    report = inspect_model(split=split, architecture=arch, scheme=scheme)
    assert report.ok and len(report.warnings) == (1 if scheme.all_bpr else 2)
    assert report.data_spec.nodes is report.data_spec.edges is report.data_spec.topology_hash is None
    pipe = prepare_model(split=split, architecture=arch, scheme=scheme, batch_size=4, adapter=GraphAdapter())
    exercise(pipe, tmp_path)
    x, y = chain(4), chain(3)
    b = pack(pipe.data, x, y)
    assert b.mapping.node_ptr == (0, 4, 7) and b.mapping.road_ptr == (0, 6, 10)
    assert b.model_inputs.road_features.shape == (10, 4 if scheme.all_bpr else 2)
    assert b.model_inputs.capacity.tolist() == [60., 48.]*5
    assert b.tail[6:].tolist() == [4, 5, 5, 6]
    assert b.head[6:].tolist() == [5, 4, 6, 5]
    assert torch.equal(pack(pipe.data, x).model_inputs.features,
                       pack(pipe.data, chain(4, 900)).model_inputs.features)
    for wrong in (replace(x, graph=replace(x.graph, tail=x.graph.tail[::-1])),
                  replace(x, graph=replace(x.graph, edge_id=x.graph.edge_id[::-1])),
                  replace(x, graph=replace(x.graph, x=x.graph.x+10)),
                  replace(x, profile=replace(x.profile, capacity=x.profile.capacity[::-1]))):
        with pytest.raises(ValueError):
            pack(pipe.data, wrong)
    if scheme.all_bpr:
        net = pipe.build()
        captured = []
        net.message.register_forward_hook(lambda m, args, output: captured.append(output))
        with torch.no_grad():
            net.message.weight.zero_()
            net.message.bias.zero_()
            net.message.weight[0, -3] = 1
            net(b.model_inputs)
            torch.testing.assert_close(captured[0][:, 0], b.model_inputs.capacity/1000)
