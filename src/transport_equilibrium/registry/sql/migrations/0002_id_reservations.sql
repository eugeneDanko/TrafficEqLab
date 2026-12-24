CREATE TABLE id_counters (
    object_type TEXT PRIMARY KEY NOT NULL,
    last_number INTEGER NOT NULL DEFAULT 0 CHECK (last_number >= 0)
) STRICT;

INSERT INTO id_counters (object_type) VALUES
    ('G'), ('BPR'), ('NET'), ('DEM'), ('PAIR'), ('SMP'), ('BLK'), ('DS'),
    ('SPL'), ('SCH'), ('MDL'), ('EVL'), ('TASK'), ('EXP'), ('RUN'), ('JOB');

CREATE TABLE id_reservations (
    reservation_id INTEGER PRIMARY KEY CHECK (reservation_id > 0),
    object_type TEXT NOT NULL REFERENCES id_counters(object_type),
    first_number INTEGER NOT NULL CHECK (first_number > 0),
    last_number INTEGER NOT NULL CHECK (last_number >= first_number),
    request_key TEXT NOT NULL UNIQUE CHECK (length(trim(request_key)) > 0),
    status TEXT NOT NULL CHECK (status IN ('reserved', 'committed', 'cancelled')),
    reserved_at TEXT NOT NULL CHECK (substr(reserved_at, -1) = 'Z'),
    updated_at TEXT NOT NULL CHECK (substr(updated_at, -1) = 'Z')
) STRICT;

CREATE UNIQUE INDEX id_reservations_by_start
    ON id_reservations(object_type, first_number);
