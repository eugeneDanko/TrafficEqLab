CREATE TABLE generation_runs (
    run_number INTEGER PRIMARY KEY CHECK(run_number>0),
    project_id TEXT NOT NULL REFERENCES project_info(project_id),
    reservation_id INTEGER NOT NULL UNIQUE REFERENCES id_reservations,
    request_key TEXT NOT NULL UNIQUE,
    recipe TEXT NOT NULL CHECK(json_valid(recipe)),
    plan TEXT NOT NULL CHECK(json_valid(plan)),
    plan_hash TEXT NOT NULL CHECK(length(plan_hash)=64),
    ready INTEGER NOT NULL DEFAULT 0 CHECK(ready IN (0,1))
) STRICT;

CREATE TABLE demand_pairs (
    pair_number INTEGER PRIMARY KEY CHECK(pair_number>0),
    run_number INTEGER NOT NULL REFERENCES generation_runs,
    graph_pk INTEGER NOT NULL REFERENCES graphs,
    reservation_id INTEGER NOT NULL REFERENCES id_reservations,
    UNIQUE(pair_number, run_number, graph_pk)
) STRICT;

CREATE TABLE demands (
    dem_number INTEGER PRIMARY KEY CHECK(dem_number>0),
    run_number INTEGER NOT NULL REFERENCES generation_runs,
    graph_pk INTEGER NOT NULL REFERENCES graphs,
    reservation_id INTEGER NOT NULL REFERENCES id_reservations,
    pair_number INTEGER,
    side INTEGER NOT NULL CHECK(side=0 OR (side=1 AND pair_number IS NOT NULL)),
    demand_hash TEXT NOT NULL CHECK(length(demand_hash)=64),
    address TEXT NOT NULL,
    factors TEXT NOT NULL CHECK(json_valid(factors)),
    UNIQUE(pair_number,side),
    UNIQUE(dem_number,run_number,graph_pk),
    FOREIGN KEY(pair_number,run_number,graph_pk) REFERENCES demand_pairs(pair_number,run_number,graph_pk)
) STRICT;
CREATE INDEX demands_by_run ON demands(run_number,graph_pk,demand_hash);

CREATE TABLE block_plans (
    plan_id INTEGER PRIMARY KEY,
    run_number INTEGER NOT NULL REFERENCES generation_runs,
    net_pk INTEGER NOT NULL REFERENCES networks,
    local_number INTEGER NOT NULL CHECK(local_number>0),
    size INTEGER NOT NULL CHECK(size>0),
    reservation_id INTEGER UNIQUE REFERENCES id_reservations,
    publication_id INTEGER UNIQUE REFERENCES publications,
    UNIQUE(net_pk,local_number),
    UNIQUE(plan_id,run_number,net_pk)
) STRICT;
CREATE INDEX blocks_by_run ON block_plans(run_number,plan_id);

CREATE TABLE solver_jobs (
    job_number INTEGER PRIMARY KEY CHECK(job_number>0),
    run_number INTEGER NOT NULL REFERENCES generation_runs,
    reservation_id INTEGER NOT NULL REFERENCES id_reservations,
    graph_pk INTEGER NOT NULL REFERENCES graphs,
    net_pk INTEGER NOT NULL REFERENCES networks,
    dem_number INTEGER NOT NULL REFERENCES demands,
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','running','solved','validated','failed','published')),
    max_iterations INTEGER NOT NULL CHECK(max_iterations>=0),
    attempt INTEGER NOT NULL DEFAULT 0 CHECK(attempt>=0),
    plan_id INTEGER,
    row_index INTEGER,
    CHECK((plan_id IS NULL)=(row_index IS NULL) AND (row_index IS NULL OR row_index>=0)),
    UNIQUE(net_pk,dem_number),
    UNIQUE(plan_id,row_index),
    UNIQUE(job_number,plan_id,row_index),
    FOREIGN KEY(dem_number,run_number,graph_pk) REFERENCES demands(dem_number,run_number,graph_pk),
    FOREIGN KEY(plan_id,run_number,net_pk) REFERENCES block_plans(plan_id,run_number,net_pk)
) STRICT;
CREATE INDEX jobs_by_run ON solver_jobs(run_number,status,job_number);
CREATE INDEX jobs_by_network ON solver_jobs(run_number,net_pk,status,plan_id,job_number);

CREATE TABLE solver_attempts (
    job_number INTEGER NOT NULL REFERENCES solver_jobs,
    attempt INTEGER NOT NULL CHECK(attempt>0),
    settings TEXT NOT NULL CHECK(json_valid(settings)),
    state TEXT NOT NULL CHECK(state IN ('running','solved','failed','validated')),
    diagnostics TEXT CHECK(json_valid(diagnostics)),
    address TEXT,
    sha256 TEXT CHECK(length(sha256)=64),
    PRIMARY KEY(job_number,attempt)
) STRICT;

CREATE TABLE sample_blocks (
    block_pk INTEGER PRIMARY KEY REFERENCES objects,
    plan_id INTEGER NOT NULL UNIQUE REFERENCES block_plans,
    schema_version INTEGER NOT NULL CHECK(schema_version=1),
    UNIQUE(block_pk,plan_id)
) STRICT;

CREATE TABLE samples (
    sample_number INTEGER PRIMARY KEY CHECK(sample_number>0),
    block_pk INTEGER NOT NULL REFERENCES sample_blocks,
    plan_id INTEGER NOT NULL REFERENCES block_plans,
    row_index INTEGER NOT NULL CHECK(row_index>=0),
    job_number INTEGER NOT NULL UNIQUE REFERENCES solver_jobs,
    sample_hash TEXT NOT NULL CHECK(length(sample_hash)=64),
    row_hash TEXT NOT NULL CHECK(length(row_hash)=64),
    UNIQUE(block_pk,row_index),
    FOREIGN KEY(block_pk,plan_id) REFERENCES sample_blocks(block_pk,plan_id),
    FOREIGN KEY(job_number,plan_id,row_index) REFERENCES solver_jobs(job_number,plan_id,row_index)
) STRICT;
CREATE INDEX samples_by_hash ON samples(sample_hash);
