"""Regressions for the standalone graph prototypes on synthetic data."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def graph():
    if find_spec("torch") is None:
        pytest.skip("optional CPU prototype requires PyTorch")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
        from prototypes import graph_cpu
        yield graph_cpu


@pytest.fixture
def cpu(graph):
    torch = graph.torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(graph.SEED)
        yield torch


def shuffled(x):
    p = np.roll(np.arange(len(x.ids)), 1)
    r = p[::-1]
    b = x.bpr
    return replace(x, ids=x.ids[p], arcs=x.arcs[p],
                   bpr=replace(b, ids=b.ids[r], arcs=b.arcs[r], parameters=b.parameters[r]))


def test_disjoint_union_and_demand_loss(graph, cpu):
    a, b = graph.chain(), graph.chain(3)
    np.testing.assert_array_equal(a.target, [1000, 0, 100, 100, 0, 1000])
    np.testing.assert_array_equal(b.target, [750, 0, 750, 250])
    batch = graph.batch([shuffled(a.inputs), shuffled(b.inputs)])
    assert batch.node_ptr == (0, 4, 7) and batch.road_ptr == (0, 6, 10)
    assert batch.local_ids.tolist() == [5, 0, 1, 2, 3, 4, 3, 0, 1, 2]
    assert batch.restore.tolist() == [5, 0, 1, 2, 3, 4, 9, 6, 7, 8]
    np.testing.assert_array_equal(batch.road[:, 6:].T, b.inputs.arcs+4)
    np.testing.assert_array_equal(batch.road[:, :6].T, a.inputs.arcs)
    other = graph.chain(transit=900)
    assert not np.array_equal(a.target, other.target)
    assert cpu.equal(graph.batch([a.inputs]).nodes, graph.batch([other.inputs]).nodes)
    load = cpu.arange(10, dtype=cpu.float64, requires_grad=True)
    flow = graph.physical(load, batch)
    expected = cpu.tensor([800., 900., 1000., 1100., 1200., 1300., 800., 900., 1000., 1100.],
                          dtype=cpu.float64)
    cpu.testing.assert_close(flow, (load * expected)[batch.restore])
    flow.sum().backward()
    cpu.testing.assert_close(load.grad, expected)


def test_validation(graph):
    x = graph.chain().inputs
    bad = x.bpr.parameters.copy()
    bad[0, 1] = 0
    nonfinite = x.q.copy()
    nonfinite[0, 1] = np.inf
    for changes in (dict(ids=x.ids*0), dict(ids=x.ids.astype(float)), dict(xy=x.xy[:-1]),
                    dict(q=x.q.T[:-1]), dict(q=nonfinite), dict(q=-x.q), dict(q=np.eye(4)),
                    dict(arcs=x.arcs+1), dict(arcs=x.arcs[:, ::-1]),
                    dict(arcs=x.arcs[:-1]), dict(nodes=(0, 1, 2, 2)),
                    dict(bpr=replace(x.bpr, arcs=x.arcs[::-1])),
                    dict(bpr=replace(x.bpr, parameters=bad)),
                    dict(bpr=replace(x.bpr, parameters=bad[:, :3]))):
        with pytest.raises(ValueError):
            graph.batch([graph.chain(3).inputs, replace(x, **changes)])


def test_directed_messages(graph, cpu):
    x = graph.chain().inputs
    roads = x.bpr.parameters.copy()
    roads[2, 1] += 500
    other = replace(x, bpr=replace(x.bpr, parameters=roads))
    model = graph.RoadNet(mpnn=True)
    messages, updates = [], []
    model.message.register_forward_hook(lambda m, args, out: messages.append(out))
    model.update.register_forward_pre_hook(lambda m, args: updates.append(args[0][:, graph.H:]))
    with cpu.no_grad():
        model.message.weight.zero_()
        model.message.bias.zero_()
        model.message.weight[0, -1] = 1
        for data in (x, shuffled(other)):
            model(graph.batch([data]))
    diff = messages[1]-messages[0]
    assert diff.nonzero().tolist() == [[2, 0]] and diff[2, 0] == .5
    incoming = updates[1]-updates[0]
    assert incoming.nonzero().tolist() == [[2, 0]] and incoming[2, 0] == .5
    assert updates[0][2, 0].item() == pytest.approx(1.0+1.3)


def check_eval(graph, torch, model, pack, a, b):
    model.eval()
    with torch.no_grad():
        both = model(pack([a.inputs, b.inputs]))
        singles = torch.cat([model(pack([x.inputs])) for x in (a, b)])
        assert both.shape == (len(a.inputs.ids)+len(b.inputs.ids),)
        assert torch.isfinite(both).all() and (both >= 0).all()
        torch.testing.assert_close(both, singles, rtol=1e-12, atol=1e-10)
        altered = replace(b.inputs, q=2*b.inputs.q)
        n = len(a.inputs.ids)
        torch.testing.assert_close(model(pack([a.inputs, altered]))[:n], both[:n], rtol=0, atol=0)
        permuted = model(pack([shuffled(a.inputs), shuffled(b.inputs)]))
        torch.testing.assert_close(permuted, torch.cat([both[:n].roll(1), both[n:].roll(1)]))
        changed = replace(a, target=-a.target, diagnostics={"max_load": 999})
        bare = graph.Case(a.inputs)
        for case in (changed, bare):
            torch.testing.assert_close(model(pack([case.inputs, b.inputs])), both, rtol=0, atol=0)


def assert_step(stats):
    assert np.isfinite(stats["mse"]) and stats["mse"] > 0
    for field in ("gradients", "changes"):
        assert stats[field] and all(np.isfinite(v) for v in stats[field].values())
        assert max(stats[field].values()) > 0


@pytest.mark.parametrize("mpnn", [False, True])
def test_training_eval_and_isolation(graph, cpu, mpnn):
    a, b = graph.chain(), graph.chain(3)
    model = graph.RoadNet(mpnn=mpnn)
    pack = graph.batch([a.inputs, b.inputs])
    stats = graph.step(model, pack, [a.target, b.target])
    assert_step(stats)
    for name in ("encode.0.weight", "decode.0.weight", *(("message.weight", "update.0.weight") if mpnn else ())):
        assert stats["gradients"][name] > 0 and stats["changes"][name] > 0
    check_eval(graph, cpu, model, graph.batch, a, b)
    with pytest.raises(ValueError):
        graph.step(model, pack, [b.target, a.target])
