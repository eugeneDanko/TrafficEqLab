"""A read-only, pass-local view of the compatibility of an experiment design."""

from collections.abc import Iterator
from dataclasses import asdict

from ..core.exceptions import ProjectError
from ..core.hashing import canonical_bytes
from ..pipelines import model_pipeline
from ..registry.repositories import splits as split_registry
from .configuration import _ARCHITECTURES, _configure, _record
from .identity import bound_condition, condition_hash
from .records import ConditionCheck, DesignError, ValidationReport, _rows_digest
from .resolver import _inputs, _selected
from .result import CombinationResult


def _check(origin, status, *, errors=(), warnings=(), unverified=(), **details):
    issues = [dict(issue, case_index=origin["case_index"], group_path=origin["group_path"],
                   result_ref=origin["result_ref"]) for issue in errors]
    return ConditionCheck(canonical_bytes(dict(
        origin=origin, status=status, errors=issues, warnings=list(warnings),
        unverified=list(unverified), **details)))


def _problem(exc, field):
    return dict(stage="bind", field=field, reason=type(exc).__name__, detail=str(exc))


class _Pass:
    """One project and one lifetime. Never cache acceptance of a row's expectations."""

    def __init__(self, project):
        self.project = project
        self.splits = {}
        self.inspections = {}

    def load(self, split_id):
        if split_id not in self.splits:
            try:
                split = self.project.splits.load(split_id)
                registration = split.registration.to_dict()
                registration.pop("reused")
                # Confirm the passport independently of the SPL registration.
                with split_registry.session(self.project) as (_, _, info):
                    uid = str(info.project_id)
            except (ProjectError, OSError) as exc:
                value = None, None, _problem(exc, "data.split_id")
            else:
                if registration["project_id"] != uid:
                    value = None, None, dict(stage="bind", field="data.project_id", reason="foreign_project",
                                             expected=uid, actual=registration["project_id"])
                elif registration["split_id"] != split_id:
                    value = None, None, dict(stage="bind", field="data.split_id", reason="wrong_split",
                                             expected=split_id, actual=registration["split_id"])
                else:
                    value = split, registration, None
            self.splits[split_id] = value
        return self.splits[split_id]

    def inspect(self, split, model):
        architecture = _ARCHITECTURES[model["architecture"]]()
        options = model["scheme"].copy()
        if "hidden_dims" in options:
            options["hidden_dims"] = tuple(options["hidden_dims"])
        scheme = architecture.create_scheme(**options)
        key = (split.registration, architecture.name, scheme, model["adapter"])
        if key not in self.inspections:
            adapter = architecture.get_default_adapter(scheme)
            self.inspections[key] = model_pipeline.inspect_model(
                split=split, architecture=architecture, scheme=scheme, adapter=adapter)
        return self.inspections[key]

    def bind(self, configured):
        origin, settings = configured["origin"], configured["condition"]
        expected = settings["data"]
        info = dict(expectations=expected,
                    requires_test_approval=settings["evaluation"]["requires_test_approval"])
        split, registration, problem = self.load(expected["split_id"])
        if problem:
            return _check(origin, "UNAVAILABLE", errors=[problem], **info)
        mismatches = [dict(stage="bind", reason="source_mismatch", field="data." + key,
                           expected=value, actual=registration[key])
                      for key, value in expected.items() if registration[key] != value]
        if mismatches:
            return _check(origin, "MISMATCH", errors=mismatches, **info)

        model = settings["model"]
        try:
            report = self.inspect(split, model)
        except (ProjectError, OSError) as exc:
            return _check(origin, "UNAVAILABLE", errors=[_problem(exc, "data.split_id")], **info)
        info.update(warnings=report.warnings, unverified=report.unverified)
        if not report.ok:
            issues = [dict(stage="inspect", field="model.scheme", **asdict(issue))
                      for issue in report.issues]
            if not issues:
                issues.append(dict(stage="inspect", field="representation.data_spec", reason="missing_data_spec"))
            return _check(origin, "INCOMPATIBLE", errors=issues, **info)

        spec = report.data_spec
        actual = _record(spec)
        checks = (
            ("model.adapter", model["adapter"], spec.adapter),
            ("model.output", model["output"], actual["output"]),
            ("model.requirements.fields", model["requirements"]["fields"], actual["fields"]),
        )
        issues = [dict(stage="inspect", reason="representation_mismatch", field=field,
                       expected=wanted, actual=found)
                  for field, wanted, found in checks if wanted != found]
        try:
            model_pipeline._preprocessing_mode(spec, settings["preprocessing"])
        except ValueError as exc:
            issues.append(dict(stage="inspect", field="preprocessing", reason="invalid_preprocessing",
                               detail=str(exc)))
        if issues:
            return _check(origin, "INCOMPATIBLE", errors=issues, **info)
        condition = bound_condition(settings, registration, actual)
        return _check(origin, report.status, condition=condition,
                      condition_hash=condition_hash(condition), **info)


def _iterate(result, project, cases):
    current = _Pass(project)
    for condition, case, origin in _inputs(result, cases):
        try:
            selected = _selected(condition, case, origin)
            configured = _configure(selected).to_dict()
        except DesignError as exc:
            if exc.stage not in ("resolve", "configure"):
                raise
            yield _check(origin, "INVALID", errors=[exc.to_dict()])
            continue
        yield current.bind(configured)


def iter_condition_checks(result: CombinationResult, *, project, limit: int | None = None) -> Iterator[ConditionCheck]:
    """Stream per-case outcomes. A structural DesignError terminates traversal."""
    if type(result) is not CombinationResult:
        raise TypeError("Expected a CombinationResult from compile_design")
    cases = result.iter_cases(limit=limit)
    return iter(()) if limit == 0 else _iterate(result, project, cases)


def _summary(rows, interruption, limit):
    groups, sources, schemes, adapters = {}, set(), set(), set()
    errors, warnings, deferred = [], [], []
    needs_test = False
    successful = 0
    for row in rows:
        item = row.to_dict()
        index = item["origin"]["case_index"]
        errors.extend(item["errors"])
        needs_test |= item.get("requires_test_approval", False)
        for key, target in (("warnings", warnings), ("unverified", deferred)):
            target.extend(dict(case_index=index, message=message) for message in item[key])
        if "condition_hash" not in item:
            continue
        successful += 1
        groups.setdefault(item["condition_hash"], []).append(index)
        c = item["condition"]
        source = c["data"]["split_id"]
        sources.add(source)
        schemes.add((source, canonical_bytes(c["model"])))
        adapters.add(c["representation"]["adapter"])
    if interruption is not None:
        errors.append(interruption)
    return canonical_bytes(dict(
        _rows_digest=_rows_digest(rows),
        scope="metadata", interrupted=interruption is not None, successful=successful,
        complete=limit is None and interruption is None, preview=limit is not None,
        processed=len(rows), failed=len(rows) - successful,
        unique_conditions=len(groups), sources=len(sources), source_schemes=len(schemes),
        adapters=len(adapters), split_ids=sorted(sources), adapter_names=sorted(adapters),
        equivalence_groups=groups, errors=errors, warnings=warnings, unverified=deferred,
        requires_test_approval=needs_test, test_authorized=False,
    ))


def validate_conditions(result: CombinationResult, *, project, limit: int | None = None) -> ValidationReport:
    """Collect checks in design order. Any explicit limit denotes a preview."""
    checks = iter_condition_checks(result, project=project, limit=limit)
    rows = []
    interruption = None
    try:
        rows.extend(checks)
    except DesignError as exc:
        if exc.stage != "validate":
            raise
        # The base details preserve the location without expanding lazy zip differences.
        interruption = DesignError.to_dict(exc)
        interruption["case_index"] = len(rows)
    return ValidationReport(tuple(rows), limit, _summary(rows, interruption, limit))
