CREATE TABLE project_info (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    project_id TEXT NOT NULL UNIQUE CHECK (length(project_id) = 36),
    project_name TEXT NOT NULL CHECK (length(trim(project_name)) > 0),
    created_at TEXT NOT NULL CHECK (substr(created_at, -1) = 'Z'),
    created_with_version TEXT NOT NULL CHECK (length(trim(created_with_version)) > 0)
) STRICT;

CREATE TABLE schema_migrations (
    version INTEGER PRIMARY KEY CHECK (version > 0),
    name TEXT NOT NULL UNIQUE CHECK (length(trim(name)) > 0),
    checksum TEXT NOT NULL CHECK (
        length(checksum) = 64 AND checksum NOT GLOB '*[^0-9a-f]*'
    ),
    applied_at TEXT NOT NULL CHECK (substr(applied_at, -1) = 'Z')
) STRICT;
