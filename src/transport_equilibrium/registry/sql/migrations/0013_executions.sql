CREATE TABLE experiment_executions (
    execution_id TEXT PRIMARY KEY NOT NULL CHECK(length(execution_id)=36),
    experiment_pk INTEGER NOT NULL REFERENCES experiments(object_pk),
    experiment_ref TEXT NOT NULL CHECK(json_valid(experiment_ref)),
    plan_hash TEXT NOT NULL CHECK(length(plan_hash)=64),
    policy TEXT NOT NULL CHECK(policy IN ('force_new','reuse_if_available','reuse_only')),
    started_at TEXT NOT NULL,
    format_version INTEGER NOT NULL CHECK(format_version=1)
) STRICT;

CREATE TABLE execution_nodes (
    execution_id TEXT NOT NULL REFERENCES experiment_executions(execution_id),
    node_id TEXT NOT NULL,
    planning_key TEXT NOT NULL CHECK(length(planning_key)=64),
    status TEXT NOT NULL CHECK(status IN ('PENDING','READY','RUNNING','FAILED','INTERRUPTED',
        'BLOCKED','WAITING_APPROVAL','CANCELLED','SUCCEEDED','REUSED')),
    error TEXT,
    PRIMARY KEY(execution_id,node_id)
) STRICT;

CREATE TABLE execution_attempts (
    execution_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL UNIQUE CHECK(length(attempt_id)=36),
    attempt_number INTEGER NOT NULL CHECK(attempt_number>0),
    owner TEXT NOT NULL CHECK(length(owner)=36),
    request_key TEXT NOT NULL UNIQUE,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL CHECK(status IN ('RUNNING','FAILED','INTERRUPTED','SUCCEEDED','REUSED')),
    error TEXT,
    work TEXT CHECK(work IS NULL OR json_valid(work)),
    PRIMARY KEY(execution_id,node_id,attempt_id),
    FOREIGN KEY(execution_id,node_id) REFERENCES execution_nodes(execution_id,node_id),
    UNIQUE(execution_id,node_id,attempt_number),
    CHECK((status='RUNNING')=(ended_at IS NULL))
) STRICT;

CREATE TABLE execution_outputs (
    execution_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('MDL','EVL')),
    object_pk INTEGER NOT NULL REFERENCES objects(object_pk),
    reference TEXT NOT NULL CHECK(json_valid(reference)),
    result_hash TEXT NOT NULL CHECK(length(result_hash)=64),
    PRIMARY KEY(execution_id,node_id),
    FOREIGN KEY(execution_id,node_id,attempt_id) REFERENCES execution_attempts(execution_id,node_id,attempt_id)
) STRICT;

CREATE INDEX executions_by_experiment ON experiment_executions(experiment_pk);
