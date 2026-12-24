"""Count planned positions, logical runs and journal entries separately."""

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ConditionSummary:
    condition_hash: str
    planned_pairs: tuple[tuple[int, int], ...]
    represented_pairs: tuple[tuple[int, int], ...]

    @property
    def unique_model_seeds(self):
        return len({a for a, _ in self.planned_pairs})

    @property
    def unique_shuffle_seeds(self):
        return len({b for _, b in self.planned_pairs})


def summarize_conditions(rows):
    groups = {}
    for row in rows:
        planned, represented = groups.setdefault(row.condition_hash, ({}, {}))
        pair = row.model_seed, row.shuffle_seed
        planned[pair] = None
        if row.evaluation.reference:
            represented[pair] = None
    return tuple(ConditionSummary(key, tuple(planned), tuple(represented))
                 for key, (planned, represented) in groups.items())


def overview(rows, nodes, conditions):
    runs = {r.run_hash for r in rows}
    evaluated = [r for r in rows if r.evaluation.reference]
    represented = {r.run_hash for r in evaluated}

    def counts(kind):
        selected = [n for n in nodes if n.kind == kind]
        refs = [n.reference for n in selected if n.reference]
        return dict(nodes=len(selected), statuses=dict(Counter(n.status for n in selected)),
                    attempts=sum(len(n.attempts) for n in selected), outputs=len(refs),
                    unique_references=len(set(refs)))

    return dict(positions=len(rows), conditions=len(conditions), unique_runs=len(runs),
                positions_with_evl=len(evaluated), positions_without_evl=len(rows)-len(evaluated),
                model_only=sum(r.has_model_only for r in rows),
                runs_with_evl=len(represented), runs_without_evl=len(runs-represented),
                operations=len(nodes), attempts=sum(len(n.attempts) for n in nodes),
                outputs=sum(n.reference is not None for n in nodes),
                training=counts("TrainModel"), evaluation=counts("EvaluateModel"),
                unique_trainings=None)
