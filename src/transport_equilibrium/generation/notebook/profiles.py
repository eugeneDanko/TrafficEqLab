"""Небольшие воспроизводимые наборы. Параметры передаются в API GEN-003."""

from ...core.identifiers import ObjectId, ObjectType
from .. import GraphSpec, BprSpec, generate_graph, generate_bpr
from ..demand import DemandSpec
from ..series import GenerationRecipe, GraphGroup, DemandGroup
from ..series.recipe import inputs, matrices
from ...equilibrium import SolverSettings


def request_key(profile, experiment):
    if type(experiment) is not int or experiment < 1:
        raise ValueError("Номер опыта должен быть положительным целым")
    return f"notebook/{profile}/{experiment:03d}"


def build_recipe(
    profile="quick",
    *,
    seed=42,
    rows=3,
    cols=4,
    graph_count=1,
    demand_count=1,
    q_values=None,
    active_fraction=0.25,
    block_size=8,
    max_iterations=1000,
    max_attempts=2,
    graph_id=None,
    network_id=None,
):
    if profile not in ("quick", "control24", "diverse"):
        raise ValueError("Выберите quick, control24 или diverse")
    if graph_id is not None and network_id is not None:
        raise ValueError("Выберите либо G, либо NET")
    if (graph_id is not None or network_id is not None) and profile != "quick":
        raise ValueError("Для входов по ID выберите quick")
    if type(graph_count) is not int or graph_count < 1:
        raise ValueError("Квота графов должна быть положительным целым")
    if graph_count != 1 and profile != "diverse":
        raise ValueError("Квота случайных графов применяется только к diverse")
    grid = GraphGroup(GraphSpec("grid", rows=rows, cols=cols))
    graphs = (grid,)
    roads = (BprSpec(), BprSpec("bottleneck", bottleneck_edges=(0,)))
    patterns = ("to_center",)
    if profile == "control24":
        graphs += (
            GraphGroup(GraphSpec("radial", rings=2, spokes=5)),
            GraphGroup(GraphSpec("clustered", cluster_sizes=(4, 5, 4))),
        )
        patterns = ("uniform", "to_center")
    elif profile == "diverse":
        graphs += (
            GraphGroup(GraphSpec("random", n=10, planar=True, range_fraction=0.35), count=graph_count),
            GraphGroup(GraphSpec("clustered", cluster_sizes=(4, 4, 4))),
        )
        roads += (BprSpec("road_classes", symmetric=False),)
        patterns = ("uniform", "from_center", "distance_decay")
    elif graph_id is not None:
        if not isinstance(graph_id, str) or not graph_id.startswith("G-"):
            raise ValueError("GRAPH_ID должен быть строкой G-XXXX")
        ObjectId.parse(graph_id, expected_type=ObjectType.GRAPH)
        graphs = (GraphGroup(graph_id),)
    elif network_id is not None:
        if not isinstance(network_id, str) or not network_id.startswith("NET-"):
            raise ValueError("NETWORK_ID должен быть строкой NET-XXXX")
        ObjectId.parse(network_id, expected_type=ObjectType.NETWORK)
        graphs = (GraphGroup(network_id),)
        roads = ()
    if q_values is None:
        q_values = {"quick": (2000, 3000), "control24": (2000, 8000), "diverse": (1800,)}[profile]
    demands = tuple(
        DemandGroup(DemandSpec(p, q, active_fraction=active_fraction), count=demand_count)
        for p in patterns
        for q in q_values
    )
    return GenerationRecipe(
        graphs,
        roads,
        demands,
        seed,
        settings=SolverSettings(max_iterations=max_iterations),
        block_size=block_size,
        max_attempts=max_attempts,
    )


def example(session, recipe, plan):
    entry = plan["groups"][0]
    group = recipe.graphs[entry["group"]]
    if isinstance(group.spec, str):
        graph = (
            session.network(group.spec).graph if group.spec.startswith("NET-") else session.graph(group.spec)
        )
    else:
        graph = generate_graph(
            group.spec, seed=recipe.seed, candidate=entry["candidate"], attempt=entry["attempt"]
        )
    net = entry["nets"][0]
    source = net["source"]
    if isinstance(source, str):
        profile = session.network(source).profile
    else:
        spec = inputs(recipe, recipe.graphs[net["group"]])[1][source]
        profile = generate_bpr(graph, spec, seed=recipe.seed)
    d = entry["demands"][0]
    demand = matrices(graph, recipe.demands[d["group"]], recipe.seed, d["candidate"])[d["side"]]
    if (graph.graph_hash, profile.network_hash, demand.demand_hash) != (
        entry["graph_hash"],
        net["network_hash"],
        d["demand_hash"],
    ):
        raise ValueError("Входы не совпали с планом")
    return graph, profile, demand


def demand_examples(session, recipe, plan):
    graph, _, _ = example(session, recipe, plan)
    for group in recipe.demands[:5]:
        values = matrices(graph, group, recipe.seed, 0)
        for i, demand in enumerate(values):
            time = ("утро", "вечер")[i] if len(values) == 2 else "один период"
            yield f"{group.spec.pattern} · {time}", demand
