"""SPL v1 deterministic little-endian arrays and content identities."""

import struct
from hashlib import sha256

from ..core.hashing import content_hash
from .specification import PARTS


def header(count):
    # NPY v1, fixed 128-byte preamble, aligned to 64 bytes.
    body = ("{'descr': '<i8', 'fortran_order': False, 'shape': (%d,), }" % count).encode("ascii")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", 118) + body.ljust(117) + b"\n"


def array_bytes(ids):
    import numpy as np
    return np.fromiter((i.number for i in ids), dtype="<i8", count=len(ids)).tobytes()


def fingerprints(v, audit_hash, arrays):
    sizes = {p: len(v.partitions[p]) for p in PARTS}
    hashes = {p: sha256(header(sizes[p])+data).hexdigest() for p, data in zip(PARTS, arrays, strict=True)}
    split = content_hash("split", dict(source=v.source_hash, specification=v.specification_hash,
                         assignment=v.assignment_hash, algorithm=v.version, sizes=sizes, arrays=hashes))
    published = content_hash("split-publication", dict(split=split, preview=v.preview_hash,
                             audit=audit_hash, project_id=str(v.project_id),
                             dataset_id=str(v.dataset_id), package_version=1))
    return sizes, hashes, split, published
