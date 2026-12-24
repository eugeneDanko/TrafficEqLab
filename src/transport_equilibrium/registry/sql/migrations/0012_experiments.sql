CREATE TABLE experiments (
    object_pk INTEGER PRIMARY KEY CHECK (object_pk>0) REFERENCES objects(object_pk) ON DELETE RESTRICT,
    parent_pk INTEGER REFERENCES experiments(object_pk) ON DELETE RESTRICT CHECK(parent_pk<>object_pk),
    study TEXT CHECK(study IS NULL OR (length(study)>0 AND instr(study,char(0))=0)),
    question TEXT NOT NULL CHECK(length(trim(question))>0 AND instr(question,char(0))=0),
    specification_hash TEXT NOT NULL CHECK(length(specification_hash)=64 AND instr(specification_hash,char(0))=0
        AND specification_hash NOT GLOB '*[^0-9a-f]*'),
    configuration_hash TEXT NOT NULL CHECK(length(configuration_hash)=64 AND instr(configuration_hash,char(0))=0
        AND configuration_hash NOT GLOB '*[^0-9a-f]*'),
    plan_hash TEXT NOT NULL CHECK(length(plan_hash)=64 AND instr(plan_hash,char(0))=0
        AND plan_hash NOT GLOB '*[^0-9a-f]*'),
    format_version INTEGER NOT NULL CHECK(format_version=1)
) STRICT;

CREATE TABLE experiment_runs (
    experiment_pk INTEGER NOT NULL REFERENCES experiments(object_pk) ON DELETE RESTRICT,
    run_hash TEXT NOT NULL CHECK(length(run_hash)=64 AND instr(run_hash,char(0))=0 AND run_hash NOT GLOB '*[^0-9a-f]*'),
    condition_hash TEXT NOT NULL CHECK(length(condition_hash)=64 AND instr(condition_hash,char(0))=0
        AND condition_hash NOT GLOB '*[^0-9a-f]*'),
    split_pk INTEGER NOT NULL REFERENCES splits(object_pk) ON DELETE RESTRICT,
    scheme_pk INTEGER NOT NULL REFERENCES schemes(object_pk) ON DELETE RESTRICT,
    model_seed TEXT NOT NULL CHECK(length(model_seed) BETWEEN 1 AND 20 AND instr(model_seed,char(0))=0
        AND model_seed NOT GLOB '*[^0-9]*' AND (model_seed='0' OR substr(model_seed,1,1)<>'0')
        AND (length(model_seed)<20 OR model_seed<='18446744073709551615')),
    shuffle_seed TEXT NOT NULL CHECK(length(shuffle_seed) BETWEEN 1 AND 20 AND instr(shuffle_seed,char(0))=0
        AND shuffle_seed NOT GLOB '*[^0-9]*' AND (shuffle_seed='0' OR substr(shuffle_seed,1,1)<>'0')
        AND (length(shuffle_seed)<20 OR shuffle_seed<='18446744073709551615')),
    PRIMARY KEY (experiment_pk,run_hash)
) STRICT;

CREATE TABLE experiment_bindings (
    experiment_pk INTEGER NOT NULL,
    case_index INTEGER NOT NULL CHECK(case_index>=0),
    repetition_index INTEGER NOT NULL CHECK(repetition_index>=0),
    run_hash TEXT NOT NULL,
    group_path_json TEXT NOT NULL CHECK(json_valid(group_path_json) AND json_type(group_path_json)='array'),
    load_id TEXT NOT NULL,
    inspect_id TEXT NOT NULL,
    prepare_id TEXT NOT NULL,
    train_id TEXT NOT NULL,
    evaluate_id TEXT NOT NULL,
    model_pk INTEGER REFERENCES models(object_pk) ON DELETE RESTRICT,
    evaluation_pk INTEGER REFERENCES evaluations(object_pk) ON DELETE RESTRICT,
    PRIMARY KEY (experiment_pk,case_index,repetition_index),
    FOREIGN KEY (experiment_pk,run_hash) REFERENCES experiment_runs(experiment_pk,run_hash) ON DELETE RESTRICT
) STRICT;

CREATE INDEX experiments_by_plan ON experiments(plan_hash);
