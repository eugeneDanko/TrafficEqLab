"""Bounded dataset reads with no open registry connection during file access."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from ..generation.series import blocks, verification
from ..generation.series.recipe import restore
from ..generation.series.work import require
from ..storage import ArraySpec
from ..storage.formats.hdf5 import _row_reader
from .records import DatasetMetadata
from .access import _context, selected
from .sample import from_checked


def _schema(size, n, e):
    """Bound each selected row before allocation, even for an altered manifest."""
    specs = {"demand": ArraySpec("<f8", (size, n, n)),
             "equilibrium_flow": ArraySpec("<f8", (size, e)),
             "metadata/sample_seed": ArraySpec("<u8", (size,))}
    for group, dtype, names in (
        ("metadata", "<i8", "graph_id bpr_id network_id block_id demand_id demand_pair_id side "
                            "run_id job_id row_index sample_id demand_regime demand_pattern candidate active_od_pairs"),
        ("metadata", "<f8", "total_demand max_flow_capacity_ratio"),
        ("solver", "<i8", "solver_name solver_version solver_iterations solver_converged max_iterations"),
        ("solver", "<f8", "solver_tolerance solver_relative_gap max_balance_residual source_residual elapsed_seconds"),
    ):
        for name in names.split():
            specs[f"{group}/{name}"] = ArraySpec(dtype, (size,))
    for name in ("problem_hash", "solution_hash", "sample_hash", "computation_key", "demand_hash", "network_hash"):
        specs[f"metadata/{name}"] = ArraySpec("|u1", (size, 32))
    return specs


@dataclass(frozen=True, slots=True)
class _Request:
    slot: int
    position: int
    metadata: DatasetMetadata
    expected: str

    def context(self):
        r = self.metadata
        return (f"position {self.position}, {r.sample_id}, {r.graph_id}, {r.network_id}, "
                f"{r.block_id}, row_index={r.row_index}")


def _plan(ds, positions, records, evidence, expected):
    requests = []
    networks, blocks_by_id, occupied = {}, {}, set()
    for slot, pos in enumerate(positions):
        sid = ds.sample_ids[pos]
        require(sid in records and sid in evidence.records and sid.number in evidence.jobs,
                f"{ds.dataset_id}: missing evidence for {sid} at position {pos}")
        r = records[sid]
        req = _Request(slot, pos, r, expected[sid])
        with _context(ds.dataset_id, req.context()):
            job = evidence.jobs[sid.number]
            require(r.sample_id == sid and r.sample_hash == req.expected and r.record == evidence.records[sid]
                    and r.job_id.number == job["job_number"] and r.row_index == job["row_index"]
                    and r.block_id.number == job["bid"] and r.network_id.number == job["nid"]
                    and r.graph_id.number == job["gid"] and r.bpr_id.number == job["bpr_number"],
                    "Changed sample references")
            network = (r.graph_id, r.bpr_id, r.network_hash)
            block = (r.network_id, r.run_id, job["plan_id"], job["local_number"], job["size"])
            require(networks.setdefault(r.network_id, network) == network, "Inconsistent NET binding")
            require(blocks_by_id.setdefault(r.block_id, block) == block, "Inconsistent BLK binding")
            address = (r.block_id, r.row_index)
            require(address not in occupied, "Duplicate physical row")
            occupied.add(address)
            requests.append(req)
    requests.sort(key=lambda q: (q.metadata.graph_id.number, q.metadata.network_id.number,
                                  q.metadata.block_id.number, q.metadata.row_index))
    return requests


def _check_row(ds, net, req, evidence, recipe, read):
    r = req.metadata
    require(len(net.graph.node_id) == r.nodes and len(net.graph.edge_id) == r.edges
            and net.graph.graph_hash == r.graph_hash and net.graph.topology_hash == r.topology_hash
            and net.network_id == r.network_id and net.graph_id == r.graph_id
            and net.bpr_id == r.bpr_id and net.network_hash == r.network_hash,
            "Graph or network mismatch")
    job = evidence.jobs[r.sample_id.number]
    row = read(r.row_index)
    sample = blocks.checked_sample(job, r.sample_id, r.run_id, r.block_id, net, recipe, row)
    require(sample.sample_hash == r.sample_hash == req.expected and sample.demand_id == r.demand_id
            and sample.sample_id == r.sample_id and sample.row_index == r.row_index
            and sample.network_id == net.network_id and sample.block_id == r.block_id
            and sample.run_id == r.run_id, "Changed sample references")
    return from_checked(ds.dataset_id, net, sample)


def _read_block(ds, api, net, members, evidence, result):
    first = members[0].metadata
    op, _ = evidence.dependencies[first.block_id]
    job = evidence.jobs[first.sample_id.number]
    entry, attrs, specs = verification.block_layout(op, net, job)
    require(specs == _schema(job["size"], len(net.graph.node_id), len(net.graph.edge_id)),
            "Unexpected BLK schema")
    api.project.publications._verify(op, "quick")
    path = api._file(op)(entry.path)
    recipe = restore(evidence.runs[first.run_id]["recipe"])
    with _row_reader(path, specs=specs, required=entry.spec.required, exact=True,
                     check_attrs=lambda actual: blocks.check_attributes(actual, attrs)) as read:
        for req in members:
            with _context(ds.dataset_id, req.context()):
                require(result[req.slot] is None, "Duplicate result slot")
                result[req.slot] = _check_row(ds, net, req, evidence, recipe, read)


def read_positions(ds, positions):
    """Resolve this ordered portion only. All resources close before returning."""
    positions = tuple(positions)
    expected = {ds.sample_ids[i]: ds.sample_hashes[i] for i in positions}
    with _context(ds.dataset_id, "registry " + ", ".join(f"{i}: {ds.sample_ids[i]}" for i in positions)):
        records, evidence = selected(ds, expected)
        plan = _plan(ds, positions, records, evidence, expected)
    result = [None] * len(plan)
    api = ds._project.generation
    for gid, graphs in groupby(plan, key=lambda q: q.metadata.graph_id):
        graph = None
        for nid, networks in groupby(graphs, key=lambda q: q.metadata.network_id):
            net = None
            for _, group in groupby(networks, key=lambda q: q.metadata.block_id):
                members = list(group)
                with _context(ds.dataset_id, "group starting at " + members[0].context()):
                    if graph is None:
                        graph = verification.read_graph(api, evidence, gid)
                    if net is None:
                        net = verification.read_network(api, evidence, nid, gid, graph)
                        require(net.graph is graph and np.array_equal(graph.edge_id, net.profile.edge_id),
                                "Network or edge order mismatch")
                    _read_block(ds, api, net, members, evidence, result)
    require(all(s is not None for s in result), f"{ds.dataset_id}: incomplete batch")
    return tuple(result)


def batches(ds, size):
    for start in range(0, len(ds), size):
        yield read_positions(ds, range(start, min(start + size, len(ds))))
