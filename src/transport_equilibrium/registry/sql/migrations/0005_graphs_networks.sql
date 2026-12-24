CREATE TABLE graphs (
    object_pk INTEGER PRIMARY KEY REFERENCES objects(object_pk),
    graph_hash TEXT NOT NULL UNIQUE CHECK (length(graph_hash)=64 AND graph_hash NOT GLOB '*[^0-9a-f]*'),
    topology_hash TEXT NOT NULL CHECK (length(topology_hash)=64 AND topology_hash NOT GLOB '*[^0-9a-f]*'),
    geometry_hash TEXT NOT NULL CHECK (length(geometry_hash)=64 AND geometry_hash NOT GLOB '*[^0-9a-f]*'),
    num_nodes INTEGER NOT NULL CHECK (num_nodes >= 2),
    num_edges INTEGER NOT NULL CHECK (num_edges >= 2*(num_nodes-1) AND num_edges % 2 = 0),
    metrics_json TEXT NOT NULL CHECK (json_valid(metrics_json)),
    generator_json TEXT NOT NULL CHECK (json_valid(generator_json))
) STRICT;

CREATE INDEX graphs_by_topology ON graphs(topology_hash);

CREATE TABLE bpr_profiles (
    bpr_number INTEGER PRIMARY KEY CHECK (bpr_number > 0),
    reservation_id INTEGER NOT NULL UNIQUE REFERENCES id_reservations(reservation_id),
    publication_id INTEGER NOT NULL UNIQUE REFERENCES publications(publication_id),
    graph_pk INTEGER NOT NULL REFERENCES graphs(object_pk),
    bpr_hash TEXT NOT NULL CHECK (length(bpr_hash)=64 AND bpr_hash NOT GLOB '*[^0-9a-f]*'),
    generator_json TEXT NOT NULL CHECK (json_valid(generator_json)),
    UNIQUE (graph_pk, bpr_hash),
    UNIQUE (graph_pk, bpr_number)
) STRICT;

CREATE INDEX bpr_by_hash ON bpr_profiles(bpr_hash);

CREATE TABLE networks (
    object_pk INTEGER PRIMARY KEY REFERENCES objects(object_pk),
    graph_pk INTEGER NOT NULL REFERENCES graphs(object_pk),
    bpr_number INTEGER NOT NULL UNIQUE REFERENCES bpr_profiles(bpr_number),
    network_hash TEXT NOT NULL CHECK (length(network_hash)=64 AND network_hash NOT GLOB '*[^0-9a-f]*'),
    FOREIGN KEY (graph_pk, bpr_number) REFERENCES bpr_profiles(graph_pk, bpr_number)
) STRICT;

CREATE INDEX networks_by_graph ON networks(graph_pk);
CREATE INDEX networks_by_hash ON networks(network_hash);
