CREATE TABLE selection_decisions (
    decision_id TEXT PRIMARY KEY NOT NULL CHECK(length(decision_id)=36),
    execution_id TEXT NOT NULL REFERENCES experiment_executions(execution_id),
    split_pk INTEGER NOT NULL REFERENCES splits(object_pk),
    specification TEXT NOT NULL CHECK(json_valid(specification)),
    decision_hash TEXT NOT NULL CHECK(length(decision_hash)=64),
    created_at TEXT NOT NULL,
    format_version INTEGER NOT NULL CHECK(format_version=1)
) STRICT;

CREATE TABLE test_approvals (
    decision_id TEXT PRIMARY KEY NOT NULL REFERENCES selection_decisions(decision_id),
    decision_hash TEXT NOT NULL CHECK(length(decision_hash)=64),
    approved_at TEXT NOT NULL
) STRICT;

CREATE TABLE test_disclosures (
    decision_id TEXT PRIMARY KEY NOT NULL REFERENCES test_approvals(decision_id),
    decision_hash TEXT NOT NULL CHECK(length(decision_hash)=64),
    opened_at TEXT NOT NULL
) STRICT;

CREATE TABLE test_guard_keys (
    guard_hash TEXT PRIMARY KEY NOT NULL CHECK(length(guard_hash)=64),
    decision_id TEXT NOT NULL REFERENCES test_disclosures(decision_id)
) STRICT;

CREATE INDEX test_keys_by_decision ON test_guard_keys(decision_id);

CREATE TABLE test_accesses (
    decision_id TEXT NOT NULL REFERENCES test_disclosures(decision_id),
    model_pk INTEGER NOT NULL REFERENCES models(object_pk),
    request_key TEXT NOT NULL UNIQUE,
    accessed_at TEXT NOT NULL,
    PRIMARY KEY(decision_id,model_pk)
) STRICT;

CREATE TABLE test_results (
    decision_id TEXT NOT NULL,
    model_pk INTEGER NOT NULL,
    evaluation_pk INTEGER NOT NULL UNIQUE REFERENCES evaluations(object_pk),
    reference TEXT NOT NULL CHECK(json_valid(reference)),
    PRIMARY KEY(decision_id,model_pk),
    FOREIGN KEY(decision_id,model_pk) REFERENCES test_accesses(decision_id,model_pk)
) STRICT;
