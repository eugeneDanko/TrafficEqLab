"""Bounded deterministic expansion. Only addresses and hashes survive preview."""

import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256

from ...core.identifiers import ObjectId, ObjectType
from ...equilibrium.model import SolverSettings, METHOD, VERSION
from .. import BprSpec, GraphSpec, generate_bpr, generate_graph
from ..demand import DemandSpec, generate_demand, generate_pair


def dump(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return sha256(dump(value).encode()).hexdigest()


def limit(value, ceiling):
    if type(value) is not int or not 1 <= value <= ceiling:
        raise ValueError(f"Expected integer within 1..{ceiling}")


def sequence(values, kind):
    if type(values) is not tuple or any(not isinstance(x, kind) for x in values):
        raise TypeError(f"Expected tuple of {kind.__name__}")


@dataclass(frozen=True, slots=True)
class GraphGroup:
    spec: GraphSpec | str
    count: int = 1
    networks: tuple[str, ...] = ()
    profiles: tuple[BprSpec, ...] | None = None

    def __post_init__(self):
        limit(self.count, 100000)
        sequence(self.networks, str)
        if self.profiles is not None:
            sequence(self.profiles, BprSpec)
        if isinstance(self.spec, GraphSpec):
            s = self.spec
            n = s.n or sum(s.cluster_sizes) or ((s.rows or 0) * (s.cols or 0)) or 1 + s.rings * s.spokes
            limit(n, 4096)
            limit(s.max_attempts, 1000)
            if s.n and n * 2 * s.target() > 32000000:
                raise ValueError("Source witness too large")
        elif self.count != 1 or ObjectId.parse(self.spec).object_type not in (
            ObjectType.GRAPH,
            ObjectType.NETWORK,
        ):
            raise ValueError("Expected one G or NET")


@dataclass(frozen=True, slots=True)
class DemandGroup:
    spec: DemandSpec
    count: int = 1
    evening_q: float | None = None
    regime: str = "medium"

    def __post_init__(self):
        limit(self.count, 100000)
        if not isinstance(self.spec, DemandSpec) or self.regime not in ("low", "medium", "high", "stress"):
            raise ValueError("Invalid demand group")


@dataclass(frozen=True, slots=True)
class GenerationRecipe:
    graphs: tuple[GraphGroup, ...]
    profiles: tuple[BprSpec, ...]
    demands: tuple[DemandGroup, ...]
    seed: int
    settings: SolverSettings = SolverSettings()
    block_size: int = 64
    max_attempts: int = 2
    max_jobs: int = 100000

    def __post_init__(self):
        sequence(self.graphs, GraphGroup)
        sequence(self.profiles, BprSpec)
        sequence(self.demands, DemandGroup)
        if (
            type(self.seed) is not int
            or not 0 <= self.seed < 2**64
            or not isinstance(self.settings, SolverSettings)
        ):
            raise ValueError("Invalid seed or settings")
        limit(self.block_size, 4096)
        limit(self.max_attempts, 100)
        limit(self.max_jobs, 100000)
        limit(self.requested, self.max_jobs)

    @property
    def requested(self):
        count = 0
        for g in self.graphs:
            ids, roads = inputs(self, g)
            limit(len(ids) + len(roads), self.max_jobs)
            count += g.count * (len(ids) + len(roads))
        return count * sum(x.count * (1 + (x.evening_q is not None)) for x in self.demands)


def inputs(recipe, group):
    ids = group.networks
    if isinstance(group.spec, str) and group.spec.startswith("NET-"):
        ids = (group.spec, *ids)
    return ids, recipe.profiles if group.profiles is None else group.profiles


def restore(raw):
    def tuples(value):
        if isinstance(value, list):
            return tuple(map(tuples, value))
        if isinstance(value, dict):
            return {k: tuples(v) for k, v in value.items()}
        return value

    x = tuples(json.loads(raw))
    for g in x["graphs"]:
        if isinstance(g["spec"], dict):
            g["spec"] = GraphSpec(**g["spec"])
        if g["profiles"] is not None:
            g["profiles"] = tuple(BprSpec(**p) for p in g["profiles"])
    for d in x["demands"]:
        d["spec"] = DemandSpec(**d["spec"])
    x.update(
        graphs=tuple(GraphGroup(**g) for g in x["graphs"]),
        profiles=tuple(BprSpec(**p) for p in x["profiles"]),
        demands=tuple(DemandGroup(**d) for d in x["demands"]),
        settings=SolverSettings(**x["settings"]),
    )
    return GenerationRecipe(**x)


@dataclass(frozen=True, slots=True)
class Preview:
    requested: int
    jobs: int
    duplicates: int
    estimated_bytes: int
    plan: dict

    @property
    def deficit(self):
        return self.requested - self.jobs


def matrices(graph, group, seed, candidate):
    if group.evening_q is None:
        return (generate_demand(graph, group.spec, seed=seed, candidate=candidate),)
    pair = generate_pair(graph, group.spec, evening_q=group.evening_q, seed=seed, candidate=candidate)
    return pair.morning, pair.evening


def expand(api, recipe):
    if not isinstance(recipe, GenerationRecipe):
        raise TypeError("Expected GenerationRecipe")
    reader = replace(api, _readonly=True)
    total = duplicates = 0
    groups = {}
    size = 0
    used = set()
    for i, group in enumerate(recipe.graphs):
        ids, roads = inputs(recipe, group)
        topologies = set()
        for candidate in range(group.count):
            spec = group.spec
            if isinstance(spec, str):
                graph = (
                    reader.load_network(spec).graph if spec.startswith("NET-") else reader.load_graph(spec)
                )
            else:
                for attempt in range(spec.max_attempts):
                    graph = generate_graph(spec, seed=recipe.seed, candidate=candidate, attempt=attempt)
                    if graph.topology_hash not in topologies:
                        break
                    duplicates += 1
                else:
                    continue
            topologies.add(graph.topology_hash)
            n, e = len(graph.node_id), len(graph.edge_id)
            if n * e > 32000000 or 8 * (n * n + e) * min(recipe.block_size, recipe.requested) > 512 * 1024**2:
                raise ValueError("Witness or block too large")
            nets = []
            for source in (*ids, *range(len(roads))):
                if isinstance(source, str):
                    network = reader.load_network(source)
                    if graph.graph_hash != network.graph.graph_hash:
                        raise ValueError("NET belongs to another graph")
                    profile = network.profile
                else:
                    profile = generate_bpr(graph, roads[source], seed=recipe.seed)
                identity = graph.graph_hash, profile.network_hash
                if identity in used:
                    duplicates += 1
                    continue
                used.add(identity)
                nets.append(
                    dict(
                        source=source,
                        group=i,
                        network_hash=profile.network_hash,
                        bpr_hash=profile.bpr_hash,
                        scenario=profile.spec.scenario,
                    )
                )
            if not nets:
                continue
            if graph.graph_hash in groups:
                previous = groups[graph.graph_hash]
                previous["nets"].extend(nets)
                total += len(nets) * len(previous["demands"])
                size += 8 * len(previous["demands"]) * len(nets) * (n * n + 2 * e + n * e)
                continue
            demands = []
            seen = set()
            for j, d in enumerate(recipe.demands):
                for k in range(d.count):
                    values = matrices(graph, d, recipe.seed, k)
                    keys = [v.demand_hash for v in values]
                    if any(key in seen for key in keys):
                        duplicates += 1
                        continue
                    seen.update(keys)
                    for side, v in enumerate(values):
                        demands.append(
                            dict(
                                group=j,
                                candidate=k,
                                side=side,
                                demand_hash=v.demand_hash,
                                q=v.q,
                                pattern=d.spec.pattern,
                                regime=d.regime,
                                paired=len(values) == 2,
                            )
                        )
            if nets:
                total += len(nets) * len(demands)
                size += 8 * len(demands) * (n * n + len(nets) * (n * n + 2 * e + n * e))
                groups[graph.graph_hash] = dict(
                    group=i,
                    candidate=candidate,
                    attempt=graph.attempt,
                    graph_hash=graph.graph_hash,
                    family=graph.spec.family,
                    nets=nets,
                    demands=demands,
                )
    plan = dict(
        schema=1,
        solver=[METHOD, VERSION],
        recipe_hash=digest(asdict(recipe)),
        groups=list(groups.values()),
        jobs=total,
        duplicates=duplicates,
        estimated_bytes=size,
    )
    return Preview(recipe.requested, total, duplicates, size, plan)
