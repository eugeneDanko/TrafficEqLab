"""Relation directions, OD information and the real spline replacement."""

from dataclasses import replace

import pytest

from test_proto_graph_cpu import assert_step, check_eval, cpu, graph, np


@pytest.fixture
def het(graph):
    from prototypes import hetgat_cpu
    return hetgat_cpu


def empty(x):
    return replace(x, q=np.zeros_like(x.q))


@pytest.mark.parametrize("variant", list("ABC"))
def test_relations_and_empty_readers(graph, cpu, het, variant):
    x = graph.chain().inputs
    b = het.batch([x, empty(x), x], variant)
    assert b.node_ptr == (0, 4, 8, 12) and b.road_ptr == (0, 6, 12, 18)
    assert b.od_ptr == (0, 4, 4, 8)
    np.testing.assert_array_equal(b.od[:, :4], [[0, 0, 3, 3], [1, 2, 1, 2]])
    assert cpu.equal(b.od[:, 4:], b.od[:, :4]+8)
    assert b.road[:, 0].tolist() == b.od[:, 0].tolist() == [0, 1]
    assert b.attrs[0].tolist() == [.2, .8]
    if variant != "C":
        np.testing.assert_array_equal(b.nodes[:4, :4], x.q/1000)
    if variant == "A":
        assert b.volume is None
    else:
        assert b.volume[:4, 0].tolist() == [.9, .1, .1, .9]
    model = het.HetNet(b).eval()
    h = model.encode(b.nodes)
    updated = model.virtual(h, b.od, b.volume)
    missing = [1, 2, 4, 5, 6, 7, 9, 10]
    assert cpu.equal(updated[missing], h[missing])
    no_od = het.batch([empty(x)], variant)
    assert no_od.od.shape == (2, 0) and no_od.od_ptr == (0, 0)
    if variant != "A":
        assert no_od.volume.shape == (0, 1)
    assert cpu.equal(model.virtual(h[:4], no_od.od, no_od.volume), h[:4])
    cpu.testing.assert_close(model(no_od), model(b)[6:12])
    assert cpu.isfinite(model(no_od)).all()
    tiny = empty(x)
    tiny.q[0, 1] = np.nextafter(0., 1.)
    assert het.batch([tiny], variant).od.tolist() == [[0], [1]]


def test_axes_and_offsets(graph, cpu, het):
    x, y = graph.chain().inputs, graph.chain(3).inputs
    for variant in "AB":
        model = het.HetNet(het.batch([x], variant))
        for wrong in (y, replace(x, nodes=(0, 2, 1, 3))):
            with pytest.raises(ValueError, match="destination"):
                het.batch([x, wrong], variant)
            with pytest.raises(ValueError, match="destination"):
                model(het.batch([wrong], variant))
    b = het.batch([x, y], "C")
    assert b.nodes.shape == (7, 4)
    assert b.od_ptr == (0, 4, 6) and b.od[:, 4:].tolist() == [[4, 6], [6, 5]]
    assert b.road[:, 6:].tolist() == [[4, 5, 5, 6], [5, 4, 6, 5]]


@pytest.mark.parametrize("variant", list("ABC"))
def test_attention_normalization_and_modifiers(graph, cpu, het, variant):
    x = graph.chain().inputs
    b = het.batch([x, x], variant)
    net = het.HetNet(b)
    h = net.encode(b.nodes)
    for layer, index, features in ((net.virtual, b.od, b.volume), (net.road, b.road, b.attrs)):
        _, w, _ = layer.messages(h, index, features)
        for reader in index[0].unique():
            weights = w[index[0] == reader]
            assert weights.sum().item() == pytest.approx(1., abs=1e-14)
            if len(weights) == 1:
                assert weights.item() == 1.
        with cpu.no_grad():
            for p in layer.parameters():
                p.zero_()
            # Isolate a pair modifier (neighbor property) or the directed road capacity.
            layer.modifier[0].weight[0, -1 if layer.road else graph.H] = 1.
            layer.modifier[2].weight[0, 0] = 1.
            state = cpu.zeros_like(h)
            if layer.road:
                changed = features.clone()
                changed[0, 1] += .5
                before, w0, _ = layer.messages(state, index, features)
                after, w1, _ = layer.messages(state, index, changed)
                assert (after-before).nonzero().flatten().tolist() == [0]
                assert w0[0] == w1[0] == 1  # only outgoing road of node zero
            else:
                before, _, _ = layer.messages(state, index, features)
                state[1, 0] = .5
                after, _, _ = layer.messages(state, index, features)
                assert (after-before).nonzero().flatten().tolist() == [0, 2]


@pytest.mark.parametrize("variant", list("ABC"))
def test_destination_volume_control(graph, cpu, het, variant):
    a, b = [graph.chain(transit=t).inputs for t in (100, 900)]
    batch = het.batch([a, b], variant)
    assert np.array_equal(a.q > 0, b.q > 0)
    for axis in (0, 1):
        np.testing.assert_array_equal(a.q.sum(axis), b.q.sum(axis))
    if variant == "C":
        assert cpu.equal(batch.nodes[:4], batch.nodes[4:])
    model = het.HetNet(batch)
    layer = model.virtual
    with cpu.no_grad():
        for p in model.encode.parameters():
            p.zero_()
        for p in layer.parameters():
            p.zero_()
        model.encode.weight[0, 0 if variant == "C" else 4] = 1  # destination x
        layer.value.weight[0, 0] = 1
        if variant == "A":
            model.encode.weight[1, 1] = 1  # Q[i,1]
            layer.query.weight[0, 1] = layer.key.weight[0, 0] = 1
        h = model.encode(batch.nodes)
        scores, w, mixed = layer.messages(h, batch.od, batch.volume)
        if variant == "A":
            assert scores[0] != scores[4] and mixed[0, 0] != mixed[4, 0]
        else:
            assert cpu.equal(w, cpu.full_like(w, .5))
            assert mixed[0, 0].item() == pytest.approx(.55)
            assert mixed[4, 0].item() == pytest.approx(.95)
            # Same pair mask and node inputs, different explicit volumes.
            altered = batch.volume.clone()
            altered[0] += .2
            _, _, plus = layer.messages(h, batch.od, altered)
            assert (plus-mixed).nonzero().tolist() == [[0, 0]]
            assert (plus-mixed)[0, 0].item() == pytest.approx(.1)


def test_road_reads_outgoing_neighbor(graph, cpu, het):
    b = het.batch([graph.chain().inputs], "C")
    layer = het.HetNet(b).road
    with cpu.no_grad():
        for p in layer.parameters():
            p.zero_()
        layer.value.weight[0, 0] = 1
        h = cpu.zeros(4, graph.H, dtype=cpu.float64)
        h[1, 0] = 10
        _, _, mixed = layer.messages(h, b.road, b.attrs)
        assert mixed[:, 0].tolist() == [10, 0, 5, 0]
        # Reader 1 uses capacities of 1->0 and 1->2, not their reverses.
        layer.modifier[0].weight[0, 1] = 1
        layer.modifier[2].weight[0, 0] = 1
        h[0, 0], h[2, 0] = 3, 7
        _, _, directed = layer.messages(h, b.road, b.attrs)
        weights = np.exp(np.tanh([.9, 1.]))
        expected = np.dot(weights, [3, 7])/weights.sum()
        assert directed[1, 0].item() == pytest.approx(expected, abs=1e-12)


def test_quadratic_basis_and_endpoint_extension(cpu, het):
    kan = het.SplineDecoder(1).double()
    x = cpu.tensor([-7., -4., -3.5, -3., 0., 3., 3.5, 4., 7.],
                   dtype=cpu.float64, requires_grad=True)
    b = kan.basis(x)
    assert b.shape == (9, 10)
    expected = cpu.zeros_like(b)
    expected[:2, 0] = 1
    expected[2, :3] = cpu.tensor([.25, .625, .125])
    expected[3, 1:3] = .5
    expected[4, 4:6] = .5
    expected[5:] = expected[:4].flip(0, 1)
    cpu.testing.assert_close(b, expected, rtol=0, atol=1e-14)
    dense = kan.basis(cpu.linspace(-8, 8, 1001, dtype=cpu.float64))
    assert (dense >= 0).all() and cpu.isfinite(dense).all()
    cpu.testing.assert_close(dense.sum(-1), cpu.ones_like(dense[:, 0]), rtol=0, atol=1e-14)
    with cpu.no_grad():
        kan.coefficients.zero_()
        kan.coefficients[0, 0] = 1
    y = kan(x[:, None])[:, 0]
    cpu.testing.assert_close(y, cpu.nn.functional.softplus(expected[:, 0]))
    y.sum().backward()
    assert cpu.isfinite(x.grad).all() and x.grad[0] == x.grad[-1] == 0
    assert x.grad[2].item() == pytest.approx(-cpu.sigmoid(cpu.tensor(.25)).item())


@pytest.mark.parametrize("variant", list("ABC"))
@pytest.mark.parametrize("kan", [False, True])
def test_training_replay_and_isolation(graph, cpu, het, variant, kan):
    a = graph.chain()
    b = graph.chain(3) if variant == "C" else graph.chain(transit=900)

    def pack(inputs):
        return het.batch(inputs, variant)

    batch = pack([a.inputs, b.inputs])
    model = het.HetNet(batch, kan=kan)
    if kan:
        model.decode.grid.add_(.125)  # make omitted grid restoration observable
    stats = graph.step(model, batch, [a.target, b.target])
    assert_step(stats)
    assert set(stats["gradients"]) == set(dict(model.named_parameters()))
    assert min(stats["gradients"].values()) > 0 and min(stats["changes"].values()) > 0
    check_eval(graph, cpu, model, pack, a, b)
    fresh = het.restored(model, batch)
    if kan:
        assert cpu.equal(fresh.decode.grid, model.decode.grid)
        assert cpu.equal(fresh.decode.coefficients, model.decode.coefficients)
    with cpu.no_grad():
        assert cpu.equal(fresh(batch), model(batch))


def test_swap_only_decoder_and_relabel_c(graph, cpu, het):
    x = graph.chain().inputs
    b = het.batch([x], "C")
    cpu.manual_seed(42)
    model = het.HetNet(b).eval()
    cpu.manual_seed(42)
    kan = het.HetNet(b, kan=True).eval()
    captured = []
    order = np.array([3, 1, 0, 2])
    arcs = np.argsort(order)[x.arcs]
    relabeled = replace(x, nodes=tuple(order), xy=x.xy[order], q=x.q[np.ix_(order, order)],
                        arcs=arcs, bpr=replace(x.bpr, arcs=arcs))
    with cpu.no_grad():
        for net in (model, kan):
            hook = net.decode.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
            flow = net(b)
            hook.remove()
            cpu.testing.assert_close(flow, net(het.batch([relabeled], "C")), rtol=1e-12, atol=1e-10)
    assert cpu.equal(*captured)
