"""Internal bounded coordinator. No source access or publication."""

from dataclasses import dataclass

from .allocation import AllocationSnapshot, InfeasibleAnalysisError
from .construction import VERSION, construct, _construct
from .records import SplitAnalysis, SplitIssue
from .search import Attempt, Limits, refine
from .statistics import AllocationScore


@dataclass(frozen=True, slots=True)
class CandidateResult:
    status: str
    reason_code: str | None
    snapshot: AllocationSnapshot | None
    score: AllocationScore | None
    best_attempt: int | None
    attempts: tuple[Attempt, ...]
    limits: Limits
    issues: tuple[SplitIssue, ...]
    stop: str
    version: str = VERSION


def limits_for(m):
    return Limits(min(20000, max(500, 10*m)))


def find_candidate(analysis: SplitAnalysis) -> CandidateResult:
    return _find(analysis, limits_for(analysis.group_count))


def _find(analysis, limits):
    attempts = []
    remaining = rounds = limits.budget
    best = best_key = None
    stop = "ATTEMPTS_EXHAUSTED"
    for i in range(limits.attempts):
        try:
            built = construct(analysis) if not i else _construct(analysis, i, i)
        except InfeasibleAnalysisError as exc:
            return CandidateResult("infeasible", analysis.reason_code, None, None, None,
                                   (), limits, exc.issues, "PRECHECK_INFEASIBLE")
        slots = limits.attempts-i
        snapshot, stats = refine(built, limits, (remaining+slots-1)//slots, (rounds+slots-1)//slots)
        attempts.append(stats)
        remaining -= stats.exact
        rounds -= stats.rounds
        if built.equal_size_evidence:
            issue = SplitIssue("INFEASIBLE_INTERVALS", "Incompatible group intervals",
                               actual=built.equal_size_evidence)
            return CandidateResult("infeasible", "INFEASIBLE_CONSTRAINTS", None, snapshot.score,
                                   i, tuple(attempts), limits, (issue,), stats.stop)
        key = (stats.final, i)
        if best is None or key < best_key:
            best, best_key = snapshot, key
        if stats.stop in ("ZERO_OBJECTIVE", "EQUAL_OPTIMUM"):
            stop = stats.stop
            break
        if not remaining or not rounds:
            stop = "BUDGET_EXHAUSTED"
            break

    if best.score.feasible:
        return CandidateResult("candidate_found", None, best, best.score, best_key[1],
                               tuple(attempts), limits, (), stop)
    code = "NO_FEASIBLE_CANDIDATE_FOUND"
    return CandidateResult("no_candidate_found", code, None, best.score, best_key[1],
                           tuple(attempts), limits, (SplitIssue(code, "No feasible candidate found"),), stop)
