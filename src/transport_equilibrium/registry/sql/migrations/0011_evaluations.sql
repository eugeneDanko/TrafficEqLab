CREATE TABLE evaluations (
    object_pk INTEGER PRIMARY KEY REFERENCES objects(object_pk) ON DELETE RESTRICT CHECK (object_pk>0),
    model_pk INTEGER NOT NULL REFERENCES models(object_pk) ON DELETE RESTRICT,
    split_pk INTEGER NOT NULL REFERENCES splits(object_pk) ON DELETE RESTRICT,
    partition TEXT NOT NULL CHECK (partition IN ('train','val','test')),
    evaluation_key TEXT NOT NULL CHECK (length(evaluation_key)=64 AND instr(evaluation_key,char(0))=0
        AND evaluation_key NOT GLOB '*[^0-9a-f]*'),
    result_hash TEXT NOT NULL CHECK (length(result_hash)=64 AND instr(result_hash,char(0))=0
        AND result_hash NOT GLOB '*[^0-9a-f]*'),
    procedure_version INTEGER NOT NULL CHECK (procedure_version=1),
    has_predictions INTEGER NOT NULL CHECK (has_predictions=0)
) STRICT;

CREATE INDEX evaluations_by_model ON evaluations(model_pk,split_pk,evaluation_key);
CREATE INDEX evaluations_by_result ON evaluations(result_hash);
