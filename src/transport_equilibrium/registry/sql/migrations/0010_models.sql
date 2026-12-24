CREATE TABLE trainings (
    training_id TEXT PRIMARY KEY NOT NULL CHECK (length(training_id)=36 AND instr(training_id,char(0))=0),
    scheme_pk INTEGER NOT NULL REFERENCES schemes(object_pk) ON DELETE RESTRICT,
    split_pk INTEGER NOT NULL REFERENCES splits(object_pk) ON DELETE RESTRICT,
    train_fingerprint TEXT NOT NULL CHECK (length(train_fingerprint)=64 AND train_fingerprint NOT GLOB '*[^0-9a-f]*'),
    val_fingerprint TEXT NOT NULL CHECK (length(val_fingerprint)=64 AND val_fingerprint NOT GLOB '*[^0-9a-f]*'),
    representation_hash TEXT NOT NULL CHECK (length(representation_hash)=64 AND representation_hash NOT GLOB '*[^0-9a-f]*'),
    computation_key TEXT NOT NULL CHECK (length(computation_key)=64 AND computation_key NOT GLOB '*[^0-9a-f]*'),
    model_seed TEXT NOT NULL CHECK (length(model_seed) BETWEEN 1 AND 20 AND instr(model_seed,char(0))=0
        AND model_seed NOT GLOB '*[^0-9]*' AND (model_seed='0' OR substr(model_seed,1,1)<>'0')
        AND (length(model_seed)<20 OR model_seed<='18446744073709551615')),
    shuffle_seed TEXT NOT NULL CHECK (length(shuffle_seed) BETWEEN 1 AND 20 AND instr(shuffle_seed,char(0))=0
        AND shuffle_seed NOT GLOB '*[^0-9]*' AND (shuffle_seed='0' OR substr(shuffle_seed,1,1)<>'0')
        AND (length(shuffle_seed)<20 OR shuffle_seed<='18446744073709551615')),
    parameters_json TEXT NOT NULL CHECK (json_valid(parameters_json) AND json_type(parameters_json)='object'),
    epochs INTEGER NOT NULL CHECK (epochs>0),
    best_epoch INTEGER NOT NULL CHECK (best_epoch>=0 AND best_epoch<epochs),
    best_val_mae_smp REAL NOT NULL CHECK (best_val_mae_smp>=0),
    completed_at TEXT NOT NULL CHECK (length(completed_at)=20 AND substr(completed_at,-1)='Z'),
    seconds REAL NOT NULL CHECK (seconds>=0),
    environment_json TEXT NOT NULL CHECK (json_valid(environment_json) AND json_type(environment_json)='object'),
    origin TEXT NOT NULL CHECK (origin IN ('manual','experiment')),
    provenance_json TEXT NOT NULL CHECK (json_valid(provenance_json) AND json_type(provenance_json)='object')
) STRICT;

CREATE INDEX trainings_by_source ON trainings(split_pk, computation_key);

CREATE TABLE models (
    object_pk INTEGER PRIMARY KEY REFERENCES objects(object_pk) ON DELETE RESTRICT CHECK (object_pk>0),
    training_id TEXT NOT NULL REFERENCES trainings(training_id) ON DELETE RESTRICT,
    model_hash TEXT NOT NULL CHECK (length(model_hash)=64 AND model_hash NOT GLOB '*[^0-9a-f]*'),
    weights_sha256 TEXT NOT NULL CHECK (length(weights_sha256)=64 AND weights_sha256 NOT GLOB '*[^0-9a-f]*'),
    role TEXT NOT NULL CHECK (role='best'),
    epoch INTEGER NOT NULL CHECK (epoch>=0),
    bundle_version INTEGER NOT NULL CHECK (bundle_version=1),
    UNIQUE(training_id, role)
) STRICT;
