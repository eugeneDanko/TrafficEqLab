"""One read-only, depth-first pass over trusted Dataset positions."""

from itertools import groupby
from pathlib import PurePosixPath
from zipfile import BadZipFile
import csv

from ..core.exceptions import FileHashError, ProjectPathError, HashingError, SeedError
from ..core.hashing import file_sha256
from ..generation import files
from ..generation.series import blocks, verification
from ..generation.series.recipe import restore
from ..storage import CorruptPackage, integrity
from ..storage.formats.hdf5 import _row_reader
from .reader import _schema

BAD_DATA = (CorruptPackage, ValueError, OverflowError, EOFError, BadZipFile, csv.Error,
            ProjectPathError, HashingError, SeedError)


def _problem(report, stage, code, oid, members, path=None, **details):
    examples = sorted((p.record.sample_id for p in members), key=lambda s: s.number)[:20]
    report.add(stage, code, code.replace("_", " ").capitalize(), oid, path=path,
               affected_count=len(members), sample_examples=examples, **details)


def _row(report, net, position, job, recipe, read, relative):
    r = position.record
    detail = dict(path=relative, row_index=r.row_index)
    try:
        row = read(r.row_index)
    except OSError:
        report.add("samples", "ROW_READ_FAILED", "Cannot read selected row", r.sample_id,
                   blocked=True, **detail)
        return read.usable()
    try:
        sample = blocks.checked_sample(job, r.sample_id, r.run_id, r.block_id, net, recipe, row)
        if not (sample.sample_hash == r.sample_hash == position.sample_hash
                and sample.demand_id == r.demand_id and sample.sample_id == r.sample_id
                and sample.network_id == net.network_id == r.network_id
                and sample.row_index == r.row_index and sample.run_id == r.run_id
                and sample.block_id == r.block_id):
            raise CorruptPackage("Sample binding")
    except BAD_DATA as exc:
        code = exc.code if isinstance(exc, blocks.InvalidSample) else "SAMPLE_INVALID"
        report.add("samples", code, "Invalid selected sample", r.sample_id, **detail)
        report.cover(position.index, False)
    else:
        report.cover(position.index, True)
    return True


class _Attributes(CorruptPackage):
    pass


def _attributes(actual, expected):
    from numbers import Integral

    try:
        for k, v in expected.items():
            value = actual[k]
            if type(v) is int and (not isinstance(value, Integral) or isinstance(value, bool)):
                raise ValueError(k)
            if type(v) is str and not isinstance(value, str):
                raise ValueError(k)
        blocks.check_attributes(actual, expected)
    except (CorruptPackage, KeyError, ValueError, TypeError) as exc:
        raise _Attributes("Invalid BLK attributes") from exc


def _block(api, report, evidence, net, bid, members, watch):
    report.started["blocks"] += 1
    op, _ = evidence.dependencies[bid]
    watch.track(op, "blocks")
    first = members[0].record
    job = evidence.jobs[first.sample_id.number]
    relative = op.manifest.address
    code = "BLOCK_SCHEMA_INVALID"
    try:
        entry, attrs, specs = verification.block_layout(op, net, job)
        size = job["size"]
        if specs != _schema(size, len(net.graph.node_id), len(net.graph.edge_id)):
            raise CorruptPackage("Invalid schema")
        seen = set()
        for p in members:
            r = p.record
            j = evidence.jobs[r.sample_id.number]
            if (r.row_index in seen or not 0 <= r.row_index < size
                    or r.run_id != first.run_id or r.network_id != net.network_id
                    or j["plan_id"] != job["plan_id"] or j["size"] != size):
                raise CorruptPackage("Inconsistent block")
            seen.add(r.row_index)

        m = op.manifest
        if api.project.storage.read_manifest(m.root, m.address, expected_sha256=op.prepared.sha256) != m:
            raise CorruptPackage("Changed manifest")
        relative = str(PurePosixPath(m.address).parent / entry.path)
        path = api._file(op)(entry.path)
        actual = path.stat().st_size
        if not path.is_file():
            raise OSError("Not a file")
        if actual != entry.size:
            _problem(report, "blocks", "BLOCK_SIZE_MISMATCH", bid, members, relative,
                     expected=entry.size, actual=actual)
            return
        digest = file_sha256(path)
        if digest != entry.sha256:
            _problem(report, "blocks", "BLOCK_HASH_MISMATCH", bid, members, relative,
                     expected=entry.sha256, actual=digest)

        recipe = restore(evidence.runs[first.run_id]["recipe"])
        with _row_reader(path, specs=specs, required=entry.spec.required, exact=True,
                         check_attrs=lambda values: _attributes(values, attrs)) as read:
            for p in members:
                if not _row(report, net, p, evidence.jobs[p.record.sample_id.number], recipe, read, relative):
                    break
        return
    except FileNotFoundError:
        code = "BLOCK_FILE_MISSING"
    except (OSError, FileHashError, ProjectPathError):
        code = "BLOCK_FILE_UNAVAILABLE"
    except _Attributes:
        code = "BLOCK_ATTRIBUTES_INVALID"
    except BAD_DATA:
        pass
    _problem(report, "blocks", code, bid, members, relative)


def _source(api, report, evidence, oid, members, watch, graph=None):
    is_graph = graph is None
    stage = "graphs" if is_graph else "networks"
    prefix = "GRAPH" if is_graph else "NETWORK"
    report.started[stage] += 1
    op, _ = evidence.dependencies[oid]
    watch.track(op, stage)
    code = prefix + "_INVALID"
    try:
        expected = {"topology.npz", "nodes.csv"} if is_graph else {"bpr.npz", "edges.csv"}
        if {f.path for f in op.manifest.files} != expected | {"metadata.json"}:
            raise CorruptPackage("Unexpected bundle")
        if is_graph:
            g = verification.read_graph(api, evidence, oid)
            if any((len(g.node_id), len(g.edge_id), g.graph_hash, g.topology_hash)
                   != (p.nodes, p.edges, p.record.graph_hash, p.record.topology_hash) for p in members):
                raise CorruptPackage("Graph binding")
            return g
        gid = members[0].record.graph_id
        net = verification.read_network(api, evidence, oid, gid, graph)
        if any((net.graph_id, net.network_id, net.bpr_id, net.network_hash)
               != (gid, oid, p.record.bpr_id, p.record.network_hash) for p in members):
            raise CorruptPackage("Network binding")
        return net
    except FileNotFoundError:
        code = prefix + "_FILE_MISSING"
    except integrity.FileHashMismatch:
        code = prefix + "_HASH_MISMATCH"
    except files.EdgeOrderMismatch:
        code = "EDGE_ORDER_MISMATCH"
    except files.BprMismatch:
        code = "BPR_MISMATCH"
    except BAD_DATA + (OSError, KeyError, TypeError, IndexError):
        pass
    _problem(report, stage, code, oid, members, op.manifest.address)


def _networks(api, report, evidence, graph, members, watch):
    for nid, group in groupby(members, key=lambda p: p.record.network_id):
        rows = list(group)
        net = _source(api, report, evidence, nid, rows, watch, graph)
        if net is None:
            report.incomplete.add("blocks")
            continue
        for bid, block in groupby(rows, key=lambda p: p.record.block_id):
            _block(api, report, evidence, net, bid, list(block), watch)
        del net


def physical(project, report, plan, watch):
    report.outcomes = bytearray(report.k)
    if len(plan.positions) < report.k:
        report.incomplete.update(("graphs", "networks", "blocks"))
    api = project.generation
    plan.positions.sort(key=lambda p: (p.record.graph_id.number, p.record.network_id.number,
                                       p.record.block_id.number, p.record.row_index))
    for gid, group in groupby(plan.positions, key=lambda p: p.record.graph_id):
        members = list(group)
        graph = _source(api, report, plan.evidence, gid, members, watch)
        if graph is None:
            report.incomplete.update(("networks", "blocks"))
            continue
        _networks(api, report, plan.evidence, graph, members, watch)
        del graph
    for stage in report.started:
        if report.started[stage]:
            report.passed(stage)
    if 0 not in report.outcomes:
        report.passed("samples")
