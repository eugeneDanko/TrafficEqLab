"""Read-only data contracts. Importing them needs no tensor runtime."""

from .contracts import Adapter, CompatibilityIssue, CompatibilityReport, DataRequirements, DataSpec, OutputSpec, SampleInputs

__all__ = ["Adapter", "CompatibilityIssue", "CompatibilityReport", "DataRequirements", "DataSpec", "OutputSpec", "SampleInputs"]
