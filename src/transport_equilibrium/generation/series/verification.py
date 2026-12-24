"""One physical pass over selected samples grouped by graph, network and block."""

from contextlib import contextmanager
from itertools import groupby

from ...storage import CorruptPackage, formats
from . import blocks
from .recipe import restore
from .work import require


@contextmanager
def checking(oid):
    try:
        yield
    except Exception as exc:
        raise CorruptPackage(f"{oid}: {exc}") from exc


def block_layout(op, net, first):
    bid = op.object_id
    manifest = op.manifest
    entry, = manifest.files
    attrs = blocks._attrs(net, bid, first["size"])
    specs = dict(entry.spec.arrays)
    require(manifest.schema_version == 1 and entry.spec.role == "samples"
            and entry.path == f"block_{first['local_number']:04d}.h5"
            and set(entry.spec.required) == set(attrs)
            and all(s.shape and s.shape[0] == first["size"] for s in specs.values()),
            "Invalid block layout")
    return entry, attrs, specs


def _block(api, op, net, records, jobs, recipe):
    bid = op.object_id
    entry, attrs, specs = block_layout(op, net, jobs[records[0].sample_id.number])
    api.project.publications._verify(op, "full")
    path = api._file(op)(entry.path)
    blocks._check_attrs(path, attrs)
    for r in sorted(records, key=lambda x: x.row_index):
        with checking(r.sample_id):
            j = jobs[r.sample_id.number]
            row = formats.read_hdf5_row(path, r.row_index, specs=specs, required=entry.spec.required)
            sample = blocks.checked_sample(j, r.sample_id, r.run_id, bid, net, recipe, row)
            require(sample.sample_hash == r.sample_hash and sample.demand_id == r.demand_id
                    and net.graph_id == r.graph_id and net.bpr_id == r.bpr_id
                    and net.network_hash == r.network_hash, "Changed sample references")


def read_graph(api, evidence, gid):
    op, index = evidence.dependencies[gid]
    api.project.publications._verify(op, "full")
    return api._read_graph(op, index)


def read_network(api, evidence, nid, gid, graph):
    op, index = evidence.dependencies[nid]
    require(index[0] == gid, "Network graph mismatch")
    api.project.publications._verify(op, "full")
    return api._read_network(op, index, graph)


def verify(project, evidence):
    api = project.generation
    ordered = sorted(evidence.records.values(), key=lambda r: (
        r.graph_id.number, r.network_id.number, r.block_id.number, r.row_index))
    for gid, graphs in groupby(ordered, key=lambda r: r.graph_id):
        with checking(gid):
            graph = read_graph(api, evidence, gid)
        for nid, networks in groupby(graphs, key=lambda r: r.network_id):
            with checking(nid):
                net = read_network(api, evidence, nid, gid, graph)
            for bid, members in groupby(networks, key=lambda r: r.block_id):
                with checking(bid):
                    records = list(members)
                    recipe = restore(evidence.runs[records[0].run_id]["recipe"])
                    _block(api, evidence.dependencies[bid][0], net, records, evidence.jobs, recipe)
