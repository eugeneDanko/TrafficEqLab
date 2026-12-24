"""Static one-hour traffic assignment without database I/O."""

from .model import Solution, SolverSettings, ValidationReport
from .solvers.frank_wolfe import solve
from .validation import validate_solution

__all__ = ["Solution", "SolverSettings", "ValidationReport", "solve", "validate_solution"]
