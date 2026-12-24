"""Fixed indexed topology. Neither solutions nor run diagnostics enter encoding."""

from ....dataloading.contracts import DataSpec


class FlatAdapter:
    name = "flat-v1"
    __slots__ = ()

    @staticmethod
    def describe(row, req, output):
        n, e = row.nodes, row.edges
        return DataSpec(req.adapter, req.fields, n, e, row.topology_hash,
                        row.network_hash if req.fixed_network else None,
                        n*n + e*(len(req.fields)-1), output)

    @staticmethod
    def encode(inputs, spec):
        import numpy as np
        from ....core.hashing import content_hash
        from ....generation.hashes import bpr_hash, topology_hash

        graph, profile = inputs.graph, inputs.profile
        n, e = spec.nodes, spec.edges
        if (not np.array_equal(graph.node_id, np.arange(n)) or not np.array_equal(graph.edge_id, np.arange(e))
                or not np.array_equal(profile.edge_id, graph.edge_id)
                or profile.edge_id.dtype != graph.edge_id.dtype
                or graph.tail.shape != (e,) or graph.head.shape != (e,)):
            raise ValueError("Invalid node or arc order")
        topology = topology_hash(graph.node_id, graph.edge_id, graph.tail, graph.head)
        if any(value != topology for value in (spec.topology_hash, graph.topology_hash, profile.topology_hash)):
            raise ValueError("Incompatible indexed topology")
        fields = (profile.free_time, profile.capacity, profile.alpha, profile.beta)
        if (any(x.shape != (e,) or x.dtype != np.dtype("<f8") or not np.isfinite(x).all() for x in fields)
                or (fields[0] <= 0).any() or (fields[1] <= 0).any()
                or (fields[2] < 0).any() or (fields[3] < 1).any()):
            raise ValueError("Invalid BPR")
        digest = bpr_hash(topology, profile.edge_id, *fields)
        network = content_hash("network", {"topology": topology, "bpr": digest})
        if (digest != profile.bpr_hash or network != profile.network_hash
                or spec.network_hash is not None and network != spec.network_hash):
            raise ValueError("Incompatible BPR or network")
        q = np.asarray(inputs.demand)
        if q.shape != (n, n) or q.dtype.kind not in "iuf":
            raise ValueError("Expected a numeric [N,N] Q")
        q = q.astype(np.float64, copy=False)
        if not np.isfinite(q).all() or (q < 0).any() or q.diagonal().any():
            raise ValueError("Expected finite nonnegative demand with zero diagonal")
        with np.errstate(over="raise", invalid="raise"):
            balance = q.sum(1)-q.sum(0)
        features = q.ravel(order="C")
        if spec.network_hash is None:
            features = np.concatenate((features, np.column_stack(fields).ravel(order="C")))
        if features.shape != (spec.width,):
            raise ValueError("Unexpected flat feature width")
        return features, balance, bool(q.any())

    def statistics_rows(self, inputs, spec):
        features, _, _ = self.encode(inputs, spec)
        yield features

    def collate(self, inputs, spec, transform):
        import numpy as np
        from ....dataloading.contracts import PhysicalBatch

        features, balances, active = zip(*(self.encode(x, spec) for x in inputs), strict=True)
        n, e, k = spec.nodes, spec.edges, len(inputs)
        node_ptr = tuple(i*n for i in range(k+1))
        road_ptr = tuple(i*e for i in range(k+1))
        return PhysicalBatch(
            transform.apply(np.stack(features)), np.concatenate([x.profile.capacity for x in inputs]),
            np.repeat(active, e), np.concatenate(balances), node_ptr, road_ptr,
            np.concatenate([x.graph.edge_id for x in inputs]),
            np.concatenate([x.graph.tail+i*n for i, x in enumerate(inputs)]),
            np.concatenate([x.graph.head+i*n for i, x in enumerate(inputs)]))
