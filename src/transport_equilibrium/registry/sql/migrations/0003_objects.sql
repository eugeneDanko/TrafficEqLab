CREATE TABLE objects (
    object_pk INTEGER PRIMARY KEY CHECK (object_pk > 0),
    object_type TEXT NOT NULL CHECK (
        object_type IN ('G', 'NET', 'BLK', 'DS', 'SPL', 'SCH', 'MDL', 'EVL', 'EXP')
    ),
    object_number INTEGER NOT NULL CHECK (object_number > 0),
    reservation_id INTEGER NOT NULL REFERENCES id_reservations(reservation_id)
        CHECK (reservation_id > 0),
    schema_version INTEGER NOT NULL CHECK (schema_version > 0),
    content_hash TEXT NOT NULL CHECK (
        length(content_hash) = 64 AND content_hash NOT GLOB '*[^0-9a-f]*'
        AND instr(content_hash, char(0)) = 0
    ),
    hash_protocol_version INTEGER NOT NULL CHECK (hash_protocol_version > 0),
    content_version INTEGER NOT NULL CHECK (content_version > 0),
    created_at TEXT NOT NULL CHECK (
        created_at GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]Z'
        AND instr(created_at, char(0)) = 0
    ),
    registered_at TEXT NOT NULL CHECK (
        registered_at GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]Z'
        AND instr(registered_at, char(0)) = 0
    ),
    status TEXT NOT NULL CHECK (status IN ('available', 'invalid', 'missing', 'archived')),
    status_updated_at TEXT NOT NULL CHECK (
        status_updated_at GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]Z'
        AND instr(status_updated_at, char(0)) = 0
    ),
    status_reason TEXT,
    UNIQUE (object_type, object_number),
    CHECK (
        (status = 'available' AND status_reason IS NULL)
        OR (status <> 'available' AND status_reason IS NOT NULL
            AND length(trim(status_reason)) > 0 AND instr(status_reason, char(0)) = 0)
    )
) STRICT;

CREATE INDEX objects_by_reservation ON objects(reservation_id, object_number);
CREATE INDEX objects_by_status ON objects(object_type, status, object_pk);
CREATE INDEX objects_by_hash
    ON objects(object_type, content_hash, hash_protocol_version, content_version, object_pk);
