"""On-demand collection of existing topology profiles, without persistence."""

from dataclasses import dataclass

from . import Graph
from .metrics.centrality import CentralityProfile, centrality_profile
from .metrics.clustering import ClusteringProfile, clustering_profile
from .metrics.communities import CommunityProfile, community_profile
from .metrics.distances import DistanceProfile, distance_profile
from .partitions import GraphPartition, planted_partition
from .passport import GraphPassport, graph_passport


@dataclass(frozen=True, slots=True)
class GraphReport:
    basic: GraphPassport
    distances: DistanceProfile | None
    centrality: CentralityProfile | None
    clustering: ClusteringProfile | None
    communities: CommunityProfile | None
    communities_reason: str | None

    def to_dict(self) -> dict:
        return {
            "basic": self.basic.to_dict(),
            "distances": self.distances.to_dict() if self.distances is not None else None,
            "centrality": self.centrality.to_dict() if self.centrality is not None else None,
            "clustering": self.clustering.to_dict() if self.clustering is not None else None,
            "communities": self.communities.to_dict() if self.communities is not None else None,
            "communities_reason": self.communities_reason,
        }


def describe_graph(
    graph: Graph, *, distances: bool = False, centrality: bool = False,
    clustering: bool = False, communities: bool = False, partition: GraphPartition | None = None,
) -> GraphReport:
    """Collect basic and requested profiles for one generated or loaded graph."""
    for name, flag in (("distances", distances), ("centrality", centrality),
                       ("clustering", clustering), ("communities", communities)):
        if type(flag) is not bool:
            raise TypeError(f"{name} must be a bool")
    if partition is not None and not communities:
        raise ValueError("An explicit partition requires communities=True")

    basic = graph_passport(graph)
    areas = None
    reason = "disabled"
    if communities:
        selected = partition if partition is not None else planted_partition(graph)
        if selected is None:
            reason = "no_partition"
        else:
            areas = community_profile(graph, selected)
            reason = None
    return GraphReport(
        basic=basic,
        distances=distance_profile(graph) if distances else None,
        centrality=centrality_profile(graph) if centrality else None,
        clustering=clustering_profile(graph) if clustering else None,
        communities=areas,
        communities_reason=reason,
    )
