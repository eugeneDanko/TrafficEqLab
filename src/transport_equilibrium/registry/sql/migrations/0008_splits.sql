CREATE TABLE splits (
    object_pk INTEGER PRIMARY KEY REFERENCES objects(object_pk) ON DELETE RESTRICT CHECK (object_pk>0),
    dataset_pk INTEGER NOT NULL REFERENCES datasets(object_pk) ON DELETE RESTRICT CHECK (dataset_pk>0),
    strategy TEXT NOT NULL CHECK (strategy IN ('random_problem','unseen_demand','unseen_network','unseen_topology')),
    seed TEXT NOT NULL CHECK (length(seed) BETWEEN 1 AND 20 AND instr(seed,char(0))=0
        AND seed NOT GLOB '*[^0-9]*' AND (seed='0' OR substr(seed,1,1)<>'0')
        AND (length(seed)<20 OR seed<='18446744073709551615')),
    algorithm_version TEXT NOT NULL CHECK (length(algorithm_version)>0 AND instr(algorithm_version,char(0))=0),
    source_hash TEXT NOT NULL CHECK (length(source_hash)=64 AND instr(source_hash,char(0))=0 AND source_hash NOT GLOB '*[^0-9a-f]*'),
    specification_hash TEXT NOT NULL CHECK (length(specification_hash)=64 AND instr(specification_hash,char(0))=0 AND specification_hash NOT GLOB '*[^0-9a-f]*'),
    assignment_hash TEXT NOT NULL CHECK (length(assignment_hash)=64 AND instr(assignment_hash,char(0))=0 AND assignment_hash NOT GLOB '*[^0-9a-f]*'),
    preview_hash TEXT NOT NULL CHECK (length(preview_hash)=64 AND instr(preview_hash,char(0))=0 AND preview_hash NOT GLOB '*[^0-9a-f]*'),
    audit_hash TEXT NOT NULL CHECK (length(audit_hash)=64 AND instr(audit_hash,char(0))=0 AND audit_hash NOT GLOB '*[^0-9a-f]*'),
    split_hash TEXT NOT NULL CHECK (length(split_hash)=64 AND instr(split_hash,char(0))=0 AND split_hash NOT GLOB '*[^0-9a-f]*'),
    publication_hash TEXT NOT NULL CHECK (length(publication_hash)=64 AND instr(publication_hash,char(0))=0 AND publication_hash NOT GLOB '*[^0-9a-f]*'),
    sample_count INTEGER NOT NULL CHECK (sample_count>=3),
    group_count INTEGER NOT NULL CHECK (group_count BETWEEN 3 AND sample_count),
    train_count INTEGER NOT NULL CHECK (train_count>0),
    val_count INTEGER NOT NULL CHECK (val_count>0),
    test_count INTEGER NOT NULL CHECK (test_count>0),
    CHECK (train_count+val_count+test_count=sample_count),
    UNIQUE(object_pk,dataset_pk)
) STRICT;

CREATE INDEX splits_by_dataset ON splits(dataset_pk,split_hash);

CREATE TABLE split_members (
    split_pk INTEGER NOT NULL,
    dataset_pk INTEGER NOT NULL,
    sample_number INTEGER NOT NULL CHECK (sample_number>0),
    source_position INTEGER NOT NULL CHECK (source_position>=0),
    group_number INTEGER NOT NULL CHECK (group_number BETWEEN 1 AND sample_number),
    partition TEXT NOT NULL CHECK (partition IN ('train','val','test')),
    position INTEGER NOT NULL CHECK (position>=0),
    PRIMARY KEY (split_pk,sample_number),
    UNIQUE (split_pk,source_position),
    UNIQUE (split_pk,partition,position),
    FOREIGN KEY (split_pk,dataset_pk) REFERENCES splits(object_pk,dataset_pk) ON DELETE RESTRICT,
    FOREIGN KEY (dataset_pk,sample_number) REFERENCES dataset_members(dataset_pk,sample_number) ON DELETE RESTRICT,
    FOREIGN KEY (dataset_pk,group_number) REFERENCES dataset_members(dataset_pk,sample_number) ON DELETE RESTRICT
) STRICT;

CREATE INDEX splits_by_sample ON split_members(dataset_pk,sample_number);

CREATE TABLE split_publication_plans (
    publication_id INTEGER PRIMARY KEY REFERENCES publications(publication_id) ON DELETE RESTRICT CHECK (publication_id>0),
    plan_version INTEGER NOT NULL CHECK (plan_version=1),
    sample_count INTEGER NOT NULL CHECK (sample_count>=3),
    specification_json TEXT NOT NULL CHECK (instr(specification_json,char(0))=0 AND json_valid(specification_json)
        AND json_type(specification_json)='object'),
    audit_json TEXT NOT NULL CHECK (instr(audit_json,char(0))=0 AND json_valid(audit_json) AND json_type(audit_json)='object'),
    sample_ids BLOB NOT NULL CHECK (length(sample_ids)=8*sample_count),
    plan_hash TEXT NOT NULL CHECK (length(plan_hash)=64 AND instr(plan_hash,char(0))=0 AND plan_hash NOT GLOB '*[^0-9a-f]*')
) STRICT;

CREATE TRIGGER splits_insert_spl
BEFORE INSERT ON splits
WHEN NOT EXISTS (SELECT 1 FROM objects WHERE object_pk=NEW.object_pk AND object_type='SPL')
BEGIN
    SELECT RAISE(ABORT, 'Expected SPL in objects');
END;

CREATE TRIGGER splits_update_spl
BEFORE UPDATE ON splits
WHEN NOT EXISTS (SELECT 1 FROM objects WHERE object_pk=NEW.object_pk AND object_type='SPL')
BEGIN
    SELECT RAISE(ABORT, 'Expected SPL in objects');
END;

CREATE TRIGGER splits_keep_spl
BEFORE UPDATE OF object_type ON objects
WHEN NEW.object_type<>'SPL' AND EXISTS (SELECT 1 FROM splits WHERE object_pk=OLD.object_pk)
BEGIN
    SELECT RAISE(ABORT, 'Referenced SPL in objects');
END;

CREATE TRIGGER split_publication_plans_insert_spl
BEFORE INSERT ON split_publication_plans
WHEN NOT EXISTS (SELECT 1 FROM publications WHERE publication_id=NEW.publication_id AND object_type='SPL')
BEGIN
    SELECT RAISE(ABORT, 'Expected SPL in publications');
END;

CREATE TRIGGER split_publication_plans_update_spl
BEFORE UPDATE ON split_publication_plans
WHEN NOT EXISTS (SELECT 1 FROM publications WHERE publication_id=NEW.publication_id AND object_type='SPL')
BEGIN
    SELECT RAISE(ABORT, 'Expected SPL in publications');
END;

CREATE TRIGGER split_publication_plans_keep_spl
BEFORE UPDATE OF object_type ON publications
WHEN NEW.object_type<>'SPL' AND EXISTS (SELECT 1 FROM split_publication_plans WHERE publication_id=OLD.publication_id)
BEGIN
    SELECT RAISE(ABORT, 'Referenced SPL in publications');
END;
