CREATE TABLE schemes (
    object_pk INTEGER PRIMARY KEY CHECK (object_pk > 0) REFERENCES objects(object_pk) ON DELETE RESTRICT,
    architecture TEXT NOT NULL CHECK (length(architecture)>0 AND instr(architecture,char(0))=0
        AND architecture=trim(architecture, ' '||char(9)||char(10)||char(11)||char(12)||char(13))),
    scheme_version INTEGER NOT NULL CHECK (scheme_version = 1),
    parameters_json TEXT NOT NULL CHECK (
        instr(parameters_json,char(0)) = 0 AND json_valid(parameters_json)
        AND json_type(parameters_json) = 'object'
        AND json_type(parameters_json,'$.version') IS 'integer'
        AND json_extract(parameters_json,'$.version') = scheme_version
    ),
    scheme_hash TEXT NOT NULL UNIQUE CHECK (
        length(scheme_hash) = 64 AND instr(scheme_hash,char(0)) = 0 AND scheme_hash NOT GLOB '*[^0-9a-f]*'
    )
) STRICT;
