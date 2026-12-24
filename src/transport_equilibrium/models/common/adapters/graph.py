"""One checked disjoint union. No target, diagnostics or PyTorch in the adapter."""

from dataclasses import dataclass
from typing import ClassVar

from ....core.hashing import content_hash
from ....dataloading.contracts import DataRequirements, DataSpec, PhysicalBatch


@dataclass(frozen=True, slots=True)
class GraphRequirements(DataRequirements):
    variant: str
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GraphDataSpec(DataSpec):
    variant: str = "road"
    node_fields: tuple = ()
    relations: tuple = ()
    node_scale: tuple = ()
    road_scale: tuple = ()
    od_scale: float | None = None
    transforms: ClassVar = ("identity",)


def validate_network(x):
    import numpy as np
    from ....equilibrium.model import check_inputs
    from ....generation.demand import demand_from_matrix
    from ....generation.hashes import geometry_hash

    g = x.graph
    n = len(g.node_id)
    q = np.asarray(x.demand)
    if q.dtype.kind not in "iuf" or q.shape != (n, n):
        raise ValueError("Invalid OD axes or dtype")
    demand = demand_from_matrix(g, q)
    check_inputs(g, x.profile, demand)
    if any(v.shape != (n,) or v.dtype != np.dtype("<f8") for v in (g.x, g.y)):
        raise ValueError("Invalid coordinate axes")
    geometry = geometry_hash(g.node_id, g.x, g.y)
    if g.geometry_hash != geometry or g.graph_hash != content_hash(
            "graph", {"topology": g.topology_hash, "geometry": geometry}):
        raise ValueError("Geometry or graph mismatch")
    return demand.matrix


class GraphAdapter:
    name = "graph-v1"
    __slots__ = ()

    @staticmethod
    def describe(row, req, output):
        fixed = req.fixed_topology
        n = row.nodes if fixed else None
        variant = req.variant
        explicit = variant in ("B", "C")
        return GraphDataSpec(
            req.adapter, req.fields, n, row.edges if fixed else None, row.topology_hash if fixed else None,
            None, n+2 if fixed else 4, output, variant=variant,
            node_fields=("Q[row]", "x", "y") if fixed else ("x", "y", "out", "in"),
            relations=("road",) if variant == "road" else ("road", "od"),
            node_scale=(1000., 1., 1.) if fixed else (1., 1., 1000., 1000.),
            road_scale=(10., 1000., 1., 4.)[:len(req.fields)], od_scale=1000. if explicit else None)

    def encode(self, x, spec):
        import numpy as np

        if spec.adapter != self.name:
            raise ValueError("Graph adapter mismatch")
        q = validate_network(x)
        g, p = x.graph, x.profile
        if spec.topology_hash is not None and (spec.topology_hash != g.topology_hash
                or spec.nodes != len(g.node_id) or spec.edges != len(g.edge_id)):
            raise ValueError("Incompatible indexed topology for full destination rows")
        departures, arrivals = q.sum(1), q.sum(0)
        if spec.variant in ("A", "B"):
            nodes = np.column_stack((q/spec.node_scale[0], g.x, g.y))
        else:
            nodes = np.column_stack((g.x, g.y, departures, arrivals))/spec.node_scale
        roads = np.column_stack((p.free_time, p.capacity, p.alpha, p.beta)[:len(spec.fields)])
        if nodes.shape[1] != spec.width or not np.isfinite(nodes).all():
            raise ValueError("Invalid node features")
        return nodes, roads/spec.road_scale, departures-arrivals, q

    def statistics_rows(self, inputs, spec):
        # Fixed scales. Validate train inputs without estimating any moments.
        yield from self.encode(inputs, spec)[0]

    def collate(self, inputs, spec, transform):
        import numpy as np

        if not inputs or transform.mode != "identity":
            raise ValueError("Expected graph inputs with fixed physical scales")
        nodes, attrs, active, balances = [], [], [], []
        tails, heads, caps, ids = [], [], [], []
        pairs, amounts = [], []
        nptr, rptr, optr = [0], [0], [0]
        for x in inputs:
            features, roads, balance, q = self.encode(x, spec)
            g = x.graph
            nodes.append(features)
            attrs.append(roads)
            balances.append(balance)
            active.append(np.full(len(g.edge_id), bool(q.any())))
            caps.append(x.profile.capacity)
            tails.append(g.tail+nptr[-1])
            heads.append(g.head+nptr[-1])
            ids.append(g.edge_id)
            if "od" in spec.relations:
                i, j = np.nonzero(q > 0)
                pairs.append(np.stack((i, j)).astype(np.int64)+nptr[-1])
                optr.append(optr[-1]+len(i))
                if spec.od_scale is not None:
                    amounts.append(q[i, j, None]/spec.od_scale)
            nptr.append(nptr[-1]+len(g.node_id))
            rptr.append(rptr[-1]+len(g.edge_id))
        join = np.concatenate
        return PhysicalBatch(join(nodes), join(caps), join(active), join(balances),
                             tuple(nptr), tuple(rptr), join(ids), join(tails), join(heads), join(attrs),
                             join(pairs, axis=1) if pairs else None, join(amounts) if amounts else None,
                             tuple(optr) if pairs else ())


class HeterogeneousGraphAdapter(GraphAdapter):
    name = "heterogeneous-v1"
    __slots__ = ()
