CREATE TABLE datasets (
    object_pk INTEGER PRIMARY KEY REFERENCES objects(object_pk) ON DELETE RESTRICT CHECK (object_pk>0),
    name TEXT NOT NULL CHECK (length(trim(name))>0 AND instr(name,char(0))=0),
    description TEXT NOT NULL,
    specification_hash TEXT NOT NULL CHECK (length(specification_hash)=64 AND instr(specification_hash,char(0))=0
        AND specification_hash NOT GLOB '*[^0-9a-f]*'),
    membership_hash TEXT NOT NULL CHECK (length(membership_hash)=64 AND instr(membership_hash,char(0))=0
        AND membership_hash NOT GLOB '*[^0-9a-f]*'),
    dataset_hash TEXT NOT NULL CHECK (length(dataset_hash)=64 AND instr(dataset_hash,char(0))=0
        AND dataset_hash NOT GLOB '*[^0-9a-f]*'),
    selection_version INTEGER NOT NULL CHECK (selection_version>0),
    sample_count INTEGER NOT NULL CHECK (sample_count>0),
    unique_graphs INTEGER NOT NULL CHECK (unique_graphs BETWEEN 1 AND sample_count),
    unique_topologies INTEGER NOT NULL CHECK (unique_topologies BETWEEN 1 AND sample_count),
    unique_networks INTEGER NOT NULL CHECK (unique_networks BETWEEN 1 AND sample_count),
    unique_demands INTEGER NOT NULL CHECK (unique_demands BETWEEN 1 AND sample_count),
    unique_problems INTEGER NOT NULL CHECK (unique_problems BETWEEN 1 AND sample_count),
    unique_samples INTEGER NOT NULL CHECK (unique_samples BETWEEN 1 AND sample_count)
) STRICT;

CREATE INDEX datasets_by_specification ON datasets(specification_hash);
CREATE INDEX datasets_by_membership ON datasets(membership_hash);
CREATE INDEX datasets_by_content ON datasets(dataset_hash);

CREATE TABLE dataset_members (
    dataset_pk INTEGER NOT NULL REFERENCES datasets(object_pk) ON DELETE RESTRICT CHECK (dataset_pk>0),
    sample_number INTEGER NOT NULL REFERENCES samples(sample_number) ON DELETE RESTRICT CHECK (sample_number>0),
    PRIMARY KEY (dataset_pk, sample_number)
) STRICT;

CREATE INDEX datasets_by_sample ON dataset_members(sample_number, dataset_pk);

CREATE TABLE dataset_publication_plans (
    publication_id INTEGER PRIMARY KEY REFERENCES publications(publication_id) ON DELETE RESTRICT
        CHECK (publication_id>0),
    plan_version INTEGER NOT NULL CHECK (plan_version>0),
    sample_count INTEGER NOT NULL CHECK (sample_count>0),
    specification_json TEXT NOT NULL CHECK (instr(specification_json,char(0))=0 AND json_valid(specification_json)
        AND json_type(specification_json)='object'),
    statistics_json TEXT NOT NULL CHECK (instr(statistics_json,char(0))=0 AND json_valid(statistics_json)
        AND json_type(statistics_json)='object'),
    sample_ids BLOB NOT NULL CHECK (length(sample_ids)=8*sample_count),
    sample_hashes BLOB NOT NULL CHECK (length(sample_hashes)=32*sample_count),
    plan_hash TEXT NOT NULL CHECK (length(plan_hash)=64 AND instr(plan_hash,char(0))=0
        AND plan_hash NOT GLOB '*[^0-9a-f]*')
) STRICT;

CREATE TRIGGER datasets_insert_ds
BEFORE INSERT ON datasets
WHEN NOT EXISTS (SELECT 1 FROM objects WHERE object_pk=NEW.object_pk AND object_type='DS')
BEGIN
    SELECT RAISE(ABORT, 'Expected DS in objects');
END;

CREATE TRIGGER datasets_update_ds
BEFORE UPDATE ON datasets
WHEN NOT EXISTS (SELECT 1 FROM objects WHERE object_pk=NEW.object_pk AND object_type='DS')
BEGIN
    SELECT RAISE(ABORT, 'Expected DS in objects');
END;

CREATE TRIGGER datasets_keep_ds
BEFORE UPDATE OF object_type ON objects
WHEN NEW.object_type<>'DS' AND EXISTS (SELECT 1 FROM datasets WHERE object_pk=OLD.object_pk)
BEGIN
    SELECT RAISE(ABORT, 'Referenced DS in objects');
END;

CREATE TRIGGER dataset_publication_plans_insert_ds
BEFORE INSERT ON dataset_publication_plans
WHEN NOT EXISTS (SELECT 1 FROM publications WHERE publication_id=NEW.publication_id AND object_type='DS')
BEGIN
    SELECT RAISE(ABORT, 'Expected DS in publications');
END;

CREATE TRIGGER dataset_publication_plans_update_ds
BEFORE UPDATE ON dataset_publication_plans
WHEN NOT EXISTS (SELECT 1 FROM publications WHERE publication_id=NEW.publication_id AND object_type='DS')
BEGIN
    SELECT RAISE(ABORT, 'Expected DS in publications');
END;

CREATE TRIGGER dataset_publication_plans_keep_ds
BEFORE UPDATE OF object_type ON publications
WHEN NEW.object_type<>'DS' AND EXISTS (SELECT 1 FROM dataset_publication_plans WHERE publication_id=OLD.publication_id)
BEGIN
    SELECT RAISE(ABORT, 'Referenced DS in publications');
END;
