CREATE TABLE publications (
    publication_id INTEGER PRIMARY KEY CHECK (publication_id > 0),
    request_key TEXT NOT NULL UNIQUE CHECK (length(trim(request_key)) > 0 AND instr(request_key, char(0)) = 0),
    project_id TEXT NOT NULL REFERENCES project_info(project_id),
    reservation_id INTEGER NOT NULL UNIQUE REFERENCES id_reservations(reservation_id),
    object_pk INTEGER UNIQUE REFERENCES objects(object_pk),
    object_type TEXT NOT NULL CHECK (object_type IN ('G','NET','BLK','DS','SPL','SCH','MDL','EVL','EXP')),
    object_number INTEGER NOT NULL CHECK (object_number > 0),
    root TEXT NOT NULL CHECK (root IN ('data','artifacts')),
    address TEXT NOT NULL CHECK (length(address) > 0 AND substr(address,1,1) <> '/'
        AND instr(address, ':') = 0 AND instr(address, char(92)) = 0
        AND instr('/' || address || '/', '/../') = 0 AND instr(address, char(0)) = 0),
    run_id TEXT,
    job_id TEXT,
    schema_version INTEGER NOT NULL CHECK (schema_version > 0),
    content_hash TEXT NOT NULL CHECK (length(content_hash) = 64 AND content_hash NOT GLOB '*[^0-9a-f]*'
        AND instr(content_hash, char(0)) = 0),
    hash_protocol_version INTEGER NOT NULL CHECK (hash_protocol_version > 0),
    content_version INTEGER NOT NULL CHECK (content_version > 0),
    handler TEXT,
    phase TEXT NOT NULL CHECK (phase IN ('Reserved','Writing','Prepared','Published','Registered')),
    staging TEXT CHECK (staging IS NULL OR length(staging) > 0),
    manifest_sha256 TEXT CHECK (manifest_sha256 IS NULL OR (length(manifest_sha256) = 64
        AND manifest_sha256 NOT GLOB '*[^0-9a-f]*' AND instr(manifest_sha256, char(0)) = 0)),
    manifest_json TEXT CHECK (manifest_json IS NULL OR json_valid(manifest_json)),
    created_at TEXT NOT NULL CHECK (length(created_at) = 20 AND substr(created_at,-1) = 'Z'),
    updated_at TEXT NOT NULL CHECK (length(updated_at) = 20 AND substr(updated_at,-1) = 'Z'),
    error TEXT,
    UNIQUE (object_type, object_number),
    UNIQUE (root, address COLLATE NOCASE),
    UNIQUE (publication_id, object_pk),
    CHECK ((phase = 'Registered') = (object_pk IS NOT NULL)),
    CHECK ((phase IN ('Prepared','Published','Registered')) = (manifest_sha256 IS NOT NULL)),
    CHECK ((staging IS NULL) = (manifest_sha256 IS NULL)),
    CHECK ((manifest_json IS NULL) = (manifest_sha256 IS NULL))
) STRICT;

CREATE INDEX publications_by_phase ON publications(phase, updated_at);
CREATE INDEX publications_by_run ON publications(run_id, job_id);

CREATE TABLE files (
    file_id INTEGER PRIMARY KEY CHECK (file_id > 0),
    publication_id INTEGER NOT NULL REFERENCES publications(publication_id),
    object_pk INTEGER NOT NULL REFERENCES objects(object_pk),
    path TEXT NOT NULL CHECK (length(path) > 0 AND substr(path,1,1) <> '/'
        AND instr(path, ':') = 0 AND instr(path, char(92)) = 0
        AND instr('/' || path || '/', '/../') = 0 AND instr(path, char(0)) = 0),
    role TEXT NOT NULL CHECK (length(trim(role)) > 0 AND instr(role, char(0)) = 0),
    size INTEGER NOT NULL CHECK (size >= 0),
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64 AND sha256 NOT GLOB '*[^0-9a-f]*'
        AND instr(sha256, char(0)) = 0),
    FOREIGN KEY (publication_id, object_pk) REFERENCES publications(publication_id, object_pk),
    UNIQUE (publication_id, path COLLATE NOCASE)
) STRICT;

CREATE INDEX files_by_object ON files(object_pk, role);
CREATE INDEX files_by_hash ON files(sha256);
