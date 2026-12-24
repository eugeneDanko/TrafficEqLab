"""Accumulate counts independently of the bounded detail budget."""

from dataclasses import fields
from datetime import UTC, datetime
from heapq import heappush, heapreplace
from time import monotonic

from .audit_records import AuditChecks, AuditCounts, AuditIssue, DatasetAudit

STAGES = tuple(f.name for f in fields(AuditChecks))


class _Entry:
    def __init__(self, key, issue):
        self.key = key
        self.issue = issue

    def __lt__(self, other):
        # The least desirable entry must be evicted first.
        return self.key > other.key


class Report:
    def __init__(self, oid, level, limit):
        self.start = monotonic()
        self.oid, self.level, self.limit = oid, level, limit
        self.required = STAGES[:{"quick": 3, "standard": 7, "full": 11}[level]]
        self.status = {k: "blocked" if k in self.required else "skipped" for k in STAGES}
        self.k = self.dataset_hash = self.publication_hash = None
        self.errors = self.warnings = 0
        self.entries = []
        self.started = dict.fromkeys(("graphs", "networks", "blocks"), 0)
        self.outcomes = bytearray()  # 0 blocked, 1 passed, 2 failed
        self.incomplete = set()

    def cover(self, position, passed):
        if self.outcomes[position]:
            raise AssertionError("Multiple outcomes for one Dataset position")
        self.outcomes[position] = 1 if passed else 2

    def physical_counts(self):
        passed, failed = self.outcomes.count(1), self.outcomes.count(2)
        checked = passed + failed
        blocked = self.k - checked if self.level == "full" and self.k is not None else 0
        return AuditCounts(self.k, checked, passed, failed, blocked,
                           self.started["graphs"], self.started["networks"], self.started["blocks"],
                           self.errors, self.warnings)

    def passed(self, stage):
        if self.status[stage] == "blocked" and stage not in self.incomplete:
            self.status[stage] = "passed"

    def add(self, stage, code, message, oid=None, *, warning=False, blocked=False, **detail):
        if warning:
            self.warnings += 1
        else:
            self.errors += 1
            if blocked:
                self.incomplete.add(stage)
                if self.status[stage] != "failed":
                    self.status[stage] = "blocked"
            else:
                self.status[stage] = "failed"
        oid = oid or self.oid
        key = (warning, STAGES.index(stage), oid.object_type.prefix, oid.number,
               detail.get("path") or "", detail.get("row_index", -1), code, self.errors + self.warnings)
        if len(self.entries) == self.limit and key >= self.entries[0].key:
            return
        issue = AuditIssue(code, "warning" if warning else "error", stage, oid, message, **detail)
        put = heappush if len(self.entries) < self.limit else heapreplace
        put(self.entries, _Entry(key, issue))

    def finish(self, uid):
        ordered = sorted(self.entries, key=lambda x: x.key)
        counts = self.physical_counts()
        ok = not self.errors and all(self.status[k] == "passed" for k in self.required)
        if self.level == "full":
            ok = bool(ok and self.k and self.dataset_hash and self.publication_hash
                      and counts.passed_samples == counts.checked_samples == self.k)
        omitted = self.errors + self.warnings - len(ordered)
        return DatasetAudit(self.oid, uid, self.level, ok,
                            datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), monotonic()-self.start,
                            self.dataset_hash, self.publication_hash, counts, AuditChecks(**self.status),
                            tuple(e.issue for e in ordered if e.issue.severity == "error"),
                            tuple(e.issue for e in ordered if e.issue.severity == "warning"),
                            omitted > 0, omitted)
