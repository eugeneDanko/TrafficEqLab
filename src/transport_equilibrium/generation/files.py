"""On-disk schema v1 and cross-checks for graph and network bundles."""

import json
from dataclasses import asdict

import networkx as nx
import numpy as np

from ..core.randomness import child_seed
from ..storage import ArraySpec, CorruptPackage, FileSpec, formats
from .bpr import BprSpec, FIELDS, make_profile
from .hashes import frozen
from .topology import Graph, GraphSpec, make_graph


def generator(value):
    graph = isinstance(value, Graph)
    attempt = value.attempt if graph else 0
    steps = (["topology", value.spec.family, value.candidate, attempt] if graph
             else ["bpr", value.topology_hash, value.spec.scenario, value.candidate])
    seed = child_seed(value.seed, steps)
    return dict(algorithm="topology" if graph else "bpr", version="1.0.0", seed=value.seed,
                child_seed=seed, seed_path=steps, candidate=value.candidate, attempt=attempt,
                parameters=json.loads(json.dumps(asdict(value.spec))), numpy=np.__version__, networkx=nx.__version__)


def _origin(value, source):
    expected = generator(value)
    # Library releases describe the producing environment, not the current reader.
    for field in ("numpy", "networkx"):
        if type(source.get(field)) is not str or not source[field]:
            raise CorruptPackage(field)
        expected[field] = source[field]
    return expected


def _graph_meta(g, op, origin):
    return dict(schema_version=1, graph_id=str(op.object_id), generator=origin,
                created_at=op.created_at, topology_hash=g.topology_hash, geometry_hash=g.geometry_hash,
                graph_hash=g.graph_hash, coordinate_system="cartesian", coordinate_unit="synthetic",
                **asdict(g.metrics))


def _net_meta(profile, op, origin, graph_id, bpr_id):
    summary = {}
    for key in FIELDS:
        a = getattr(profile, key)
        summary[key] = dict(min=float(a.min()), median=float(np.median(a)), max=float(a.max()))
    return dict(schema_version=1, network_id=str(op.object_id), graph_id=graph_id, bpr_id=bpr_id,
                generator=origin, graph_topology_hash=profile.topology_hash, time_unit="min",
                flow_unit="veh/h", demand_period=1, period_unit="h", summary=summary,
                selected_edges=list(profile.selected_edges), created_at=op.created_at,
                bpr_hash=profile.bpr_hash, network_hash=profile.network_hash)


def _bundle(stage, meta, name, arrays, sheet, columns):
    specs = {k: ArraySpec(v.dtype.str, v.shape) for k, v in arrays.items()}
    stage.write(name, arrays, specs=specs)
    stage.write("metadata.json", json.loads(json.dumps(meta, allow_nan=False)))
    rows = (dict(zip(columns, row)) for row in zip(*columns.values(), strict=True))
    stage.write(sheet, rows, header=tuple(columns))
    return {name: FileSpec(name[:-4], arrays=specs), "metadata.json": FileSpec("metadata", tuple(meta)),
            sheet: FileSpec(sheet[:-4], tuple(columns))}


def write_graph(stage, graph, op):
    arrays = dict(schema_version=np.array("1"), num_nodes=np.array(len(graph.node_id), dtype="<i8"),
                  num_edges=np.array(len(graph.edge_id), dtype="<i8"), node_id=graph.node_id,
                  edge_id=graph.edge_id, tail=graph.tail, head=graph.head)
    return _bundle(stage, _graph_meta(graph, op, generator(graph)), "topology.npz", arrays, "nodes.csv",
                   dict(node_id=graph.node_id, x=graph.x, y=graph.y))


def write_network(stage, graph, profile, op, graph_id, bpr_id):
    fields = {k: getattr(profile, k) for k in FIELDS}
    arrays = dict(schema_version=np.array("1"), graph_id=np.array(graph_id, dtype="<U24"),
                  bpr_id=np.array(bpr_id, dtype="<U24"), edge_id=profile.edge_id, **fields)
    meta = _net_meta(profile, op, generator(profile), graph_id, bpr_id)
    return _bundle(stage, meta, "bpr.npz", arrays, "edges.csv",
                   dict(edge_id=graph.edge_id, tail=graph.tail, head=graph.head, **fields))


def _read(file, name, csv, specs, columns):
    meta = formats.read_json(file("metadata.json"), required=("generator",))
    arrays = formats.read_npz(file(name), specs=specs)
    rows = formats.read_csv(file(csv), required=columns)
    if arrays.keys() != specs.keys() or arrays["schema_version"].item() != "1":
        raise CorruptPackage(name)
    if not rows or tuple(rows[0]) != columns:
        raise CorruptPackage(csv)
    return meta, arrays, rows


def _check(meta, expected, digest, op):
    if (json.dumps(meta, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False)
            or digest != op.request.content_hash):
        raise CorruptPackage(f"Inconsistent metadata or content hash: {op.object_id}")


def read_graph(file, op):
    meta = formats.read_json(file("metadata.json"), required=("num_nodes", "num_directed_edges"))
    n, e = meta["num_nodes"], meta["num_directed_edges"]
    specs = {"schema_version": ArraySpec("<U1", ()), "num_nodes": ArraySpec("<i8", ()),
             "num_edges": ArraySpec("<i8", ()), "node_id": ArraySpec("<i8", (n,))}
    specs.update({k: ArraySpec("<i8", (e,)) for k in ("edge_id", "tail", "head")})
    meta, a, rows = _read(file, "topology.npz", "nodes.csv", specs, ("node_id", "x", "y"))
    if (a["num_nodes"].item() != n or a["num_edges"].item() != e or len(rows) != n
            or any(row["node_id"] != str(i) for i, row in enumerate(rows))):
        raise CorruptPackage("Node or edge index mismatch")
    origin = meta["generator"]
    params = dict(origin["parameters"])
    params["cluster_sizes"] = tuple(params["cluster_sizes"])
    spec = GraphSpec(**params)
    if type(origin["attempt"]) is not int or not 0 <= origin["attempt"] < spec.max_attempts:
        raise CorruptPackage("Invalid attempt")
    graph = make_graph(spec, origin["seed"], origin["candidate"], origin["attempt"],
                       *(frozen(a[k], "<i8") for k in ("node_id", "edge_id", "tail", "head")),
                       *(frozen([float(row[k]) for row in rows], "<f8") for k in ("x", "y")))
    _check(meta, _graph_meta(graph, op, _origin(graph, origin)), graph.graph_hash, op)
    return graph, meta


class EdgeOrderMismatch(CorruptPackage):
    pass


class BprMismatch(CorruptPackage):
    pass


def read_network(file, op, graph, graph_id, bpr_id):
    shape = graph.edge_id.shape
    specs = {"schema_version": ArraySpec("<U1", ()), "graph_id": ArraySpec("<U24", ()),
             "bpr_id": ArraySpec("<U24", ()), "edge_id": ArraySpec("<i8", shape)}
    specs.update({k: ArraySpec("<f8", shape) for k in FIELDS})
    meta, a, rows = _read(file, "bpr.npz", "edges.csv", specs, ("edge_id", "tail", "head", *FIELDS))
    if (len(rows) != len(graph.edge_id) or a["graph_id"].item() != graph_id or a["bpr_id"].item() != bpr_id):
        raise CorruptPackage("Invalid network references")
    if not np.array_equal(a["edge_id"], graph.edge_id):
        raise EdgeOrderMismatch("Incorrect edge order")
    for i, row in enumerate(rows):
        if (row["edge_id"] != str(i) or row["tail"] != str(graph.tail[i]) or row["head"] != str(graph.head[i])):
            raise EdgeOrderMismatch(f"Inconsistent edges.csv row {i}")
        if any(float(row[k]) != a[k][i] for k in FIELDS):
            raise BprMismatch(f"Inconsistent edges.csv row {i}")
    origin = meta["generator"]
    params = dict(origin["parameters"])
    params["classes"] = tuple(tuple(values) for values in params["classes"])
    params["bottleneck_edges"] = tuple(params["bottleneck_edges"])
    profile = make_profile(graph, BprSpec(**params), origin["seed"], origin["candidate"],
                           frozen(a["edge_id"], "<i8"), *(frozen(a[k], "<f8") for k in FIELDS))
    if meta.get("bpr_hash") != profile.bpr_hash:
        raise BprMismatch("Inconsistent metadata or content hash")
    _check(meta, _net_meta(profile, op, _origin(profile, origin), graph_id, bpr_id), profile.network_hash, op)
    return profile, meta
