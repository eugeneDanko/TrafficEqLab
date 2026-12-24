"""Array fingerprints for the v1 generation contract."""

import hashlib

import numpy as np

from ..core.hashing import canonical_bytes, content_hash


def frozen(values, dtype):
    a = np.asarray(values, dtype=dtype)
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


def fingerprint(name, array, unit):
    a = np.asarray(array)
    if a.dtype.kind not in "if" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite numeric data: {name}")
    dtype = a.dtype.newbyteorder("<")
    header = canonical_bytes(dict(name=name, dtype=dtype.str, shape=list(a.shape), unit=unit))
    h = hashlib.sha256(len(header).to_bytes(8, "big") + header)
    for chunk in np.nditer(a, flags=["external_loop", "buffered", "zerosize_ok"],
                           op_dtypes=[dtype], order="C", buffersize=65536):
        h.update(chunk.tobytes())
    return h.hexdigest()


def topology_hash(node_id, edge_id, tail, head):
    arrays = dict(node_id=node_id, edge_id=edge_id, tail=tail, head=head)
    return content_hash("topology", dict(N=len(node_id), E=len(edge_id),
                        arrays={k: fingerprint(k, v, "index") for k, v in arrays.items()}))


def geometry_hash(node_id, x, y):
    return content_hash("geometry", dict(system="cartesian", unit="synthetic",
                        node_id=fingerprint("node_id", node_id, "index"),
                        x=fingerprint("x", x, "synthetic"), y=fingerprint("y", y, "synthetic")))


def bpr_hash(topology, edge_id, free_time, capacity, alpha, beta):
    return content_hash("bpr", dict(topology=topology, period_hours=1,
                        edge_id=fingerprint("edge_id", edge_id, "index"),
                        free_time=fingerprint("free_time", free_time, "min"),
                        capacity=fingerprint("capacity", capacity, "veh/h"),
                        alpha=fingerprint("alpha", alpha, "1"), beta=fingerprint("beta", beta, "1")))
