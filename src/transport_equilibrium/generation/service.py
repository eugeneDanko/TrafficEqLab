"""Generate in memory and publish or recover through Project.publications."""

import hashlib
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from ..core.identifiers import ObjectId, ObjectType
from ..publication_service import PublicationHandler, PublicationRequest
from ..registry.repositories import generation as rows
from ..registry.repositories import identifiers
from ..storage import CorruptPackage, PublicationConflict
from ..storage.formats.json import encode
from . import files
from .series.engine import SeriesAPI
from .bpr import BprProfile, FIELDS, make_profile
from .topology import Graph, make_graph

if TYPE_CHECKING:
    from ..project import Project


@dataclass(frozen=True, slots=True)
class Network:
    network_id: ObjectId
    graph_id: ObjectId
    bpr_id: ObjectId
    graph: Graph
    profile: BprProfile

    @property
    def network_hash(self):
        return self.profile.network_hash


def _id(value, kind):
    return ObjectId.parse(str(value), expected_type=kind)


def _name(kind, origin, graph_id=None):
    binding = encode(dict(generator=origin, graph_id=str(graph_id) if graph_id else None))
    return f"gen-{kind}-v1:" + hashlib.sha256(binding).hexdigest()


def _check_name(op, kind, origin, graph_id=None):
    expected = "register:" + _name(kind, origin, graph_id) + ":reserve:check"
    if op.handler != expected:
        raise PublicationConflict("Different generation parameters or graph")


@dataclass(frozen=True, slots=True)
class GenerationService(SeriesAPI):
    project: "Project"

    _readonly: bool = False

    def preview(self, recipe):
        from .series.recipe import expand
        return expand(self, recipe)

    def _session(self):
        return identifiers._session(self.project.registry.path, minimum_version=5, phase="generation")

    def _file(self, op):
        item = op.prepared
        base = PurePosixPath(item.address).parent
        return lambda name: self.project.storage.resolve(item.root, str(base / name))

    def _operation(self, oid):
        service = self.project.publications
        if self._readonly:
            op = service._lookup(oid=oid)
            if op.phase != "Registered" or op.status != "available":
                raise CorruptPackage(f"Unavailable input: {oid}")
            service._verify(op, "full")
            return op
        service.get(oid, verify="full")
        return service._lookup(oid=oid)

    def _graph_handler(self, name):
        data = []

        def validate(file, op):
            graph, meta = files.read_graph(file, op)
            _check_name(op, "graph", meta["generator"])
            return rows.graph_data(graph, meta)

        def staged(stage, manifest):
            validate(stage.file, self.project.publications._lookup(oid=_id(stage.object_id, ObjectType.GRAPH)))

        def before(op):
            data.append(validate(self._file(op), op))

        def register(db, record, manifest):
            rows.insert_graph(db, record, data[-1])

        return PublicationHandler(name, staged, register, rows.reserve_graph, before)

    def publish_graph(self, graph: Graph, *, request_key: str):
        if not isinstance(graph, Graph):
            raise TypeError("Expected Graph")
        checked = make_graph(graph.spec, graph.seed, graph.candidate, graph.attempt,
                             graph.node_id, graph.edge_id, graph.tail, graph.head, graph.x, graph.y)
        if ((checked.graph_hash, checked.metrics, checked.topology_hash, checked.geometry_hash)
                != (graph.graph_hash, graph.metrics, graph.topology_hash, graph.geometry_hash)):
            raise ValueError("Graph data changed")
        handler = self._graph_handler(_name("graph", files.generator(graph)))
        with self._session() as (_, _, info):
            req = PublicationRequest(info.project_id, request_key, ObjectType.GRAPH, graph.graph_hash)
        service = self.project.publications
        return service.publish(req, writer=lambda stage: files.write_graph(stage, graph, service.status(request_key)),
                               validator=handler)

    def recover_graph(self, request_key: str):
        op = self.project.publications.status(request_key)
        if not op.handler or not op.handler.startswith("register:gen-graph-v1:"):
            raise PublicationConflict("Expected generated graph operation")
        name = op.handler.removeprefix("register:").removesuffix(":reserve:check")
        result = self.project.publications.recover(request_key, validator=self._graph_handler(name))
        self.load_graph(result.object_id)
        return result

    def load_graph(self, graph_id) -> Graph:
        oid = _id(graph_id, ObjectType.GRAPH)
        op = self._operation(oid)
        with self._session() as (db, _, info):
            row = rows.graph_row(db, oid)
        if info.project_id != op.request.project_id:
            raise CorruptPackage(f"Foreign graph: {oid}")
        return self._read_graph(op, row)

    def _read_graph(self, op, row):
        oid = op.object_id
        graph, meta = files.read_graph(self._file(op), op)
        _check_name(op, "graph", meta["generator"])
        if (row[1:-1] != rows.graph_data(graph, meta)
                or row[-1] != "available"):
            raise CorruptPackage(f"Inconsistent graph index: {oid}")
        return graph

    def _profile_row(self, oid):
        with self._session() as (db, _, _):
            return rows.profile_row(db, oid)

    def _network_handler(self, graph_id, origin, digest, topology):
        verified = []

        def reserve(db, op):
            rows.reserve_profile(db, op, graph_id, topology, digest, origin)

        def validate(file, op):
            row = self._profile_row(op.object_id)
            if row[0] != graph_id or row[2] != digest or row[3] != origin:
                raise CorruptPackage("Profile reservation mismatch")
            graph = self.load_graph(graph_id)
            profile, meta = files.read_network(file, op, graph, str(graph_id), str(row[1]))
            _check_name(op, "network", meta["generator"], graph_id)
            if profile.bpr_hash != digest:
                raise CorruptPackage("Invalid BPR hash")
            return row

        def staged(stage, manifest):
            validate(stage.file, self.project.publications._lookup(oid=_id(stage.object_id, ObjectType.NETWORK)))

        def before(op):
            verified.append(validate(self._file(op), op))

        def register(db, record, manifest):
            rows.insert_network(db, record, verified[-1])

        return PublicationHandler(_name("network", origin, graph_id), staged, register, reserve, before)

    def publish_network(self, graph_id, profile: BprProfile, *, request_key: str):
        gid = _id(graph_id, ObjectType.GRAPH)
        graph = self.load_graph(gid)
        if not isinstance(profile, BprProfile) or profile.topology_hash != graph.topology_hash:
            raise ValueError("Profile belongs to a different topology")
        checked = make_profile(graph, profile.spec, profile.seed, profile.candidate, profile.edge_id,
                               *(getattr(profile, k) for k in FIELDS))
        if (checked.bpr_hash, checked.network_hash, checked.selected_edges) != (
                profile.bpr_hash, profile.network_hash, profile.selected_edges):
            raise ValueError("Profile data changed")
        handler = self._network_handler(gid, files.generator(profile), profile.bpr_hash, graph.topology_hash)
        service = self.project.publications
        request = PublicationRequest(self.project.project_id, request_key, ObjectType.NETWORK, profile.network_hash)

        def writer(stage):
            op = service.status(request_key)
            bpr_id = self._profile_row(op.object_id)[1]
            return files.write_network(stage, graph, profile, op, str(gid), str(bpr_id))

        return service.publish(request, writer=writer, validator=handler)

    def recover_network(self, request_key: str):
        op = self.project.publications.status(request_key)
        if not op.handler or not op.handler.startswith("register:gen-network-v1:"):
            raise PublicationConflict("Expected generated network operation")
        gid, _, digest, origin, _, _ = self._profile_row(op.object_id)
        graph = self.load_graph(gid)
        handler = self._network_handler(gid, origin, digest, graph.topology_hash)
        result = self.project.publications.recover(request_key, validator=handler)
        self.load_network(result.object_id)
        return result

    def load_network(self, network_id) -> Network:
        oid = _id(network_id, ObjectType.NETWORK)
        op = self._operation(oid)
        row = self._profile_row(oid)
        return self._read_network(op, row, self.load_graph(row[0]))

    def _read_network(self, op, row, graph):
        oid = op.object_id
        gid, bid, digest, origin, _, _ = row
        profile, meta = files.read_network(self._file(op), op, graph, str(gid), str(bid))
        _check_name(op, "network", meta["generator"], gid)
        if meta["generator"] != origin or profile.bpr_hash != digest:
            raise CorruptPackage("Profile index mismatch")
        return Network(oid, gid, bid, graph, profile)
