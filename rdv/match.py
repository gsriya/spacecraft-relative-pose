"""Descriptor matching: C++ kernel (rdv_hamming) with a pure-NumPy reference used for testing and speed comparison."""
import numpy as np
try:
    from .rdv_hamming import knn2 as _knn2_cpp
except ImportError:  # module not built: fall back to NumPy
    _knn2_cpp = None

_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)

def knn2_numpy(q, db, block=256):
    """Reference implementation: byte-wise XOR + popcount lookup table, in blocks to bound memory."""
    idx, d1, d2 = [], [], []
    for s in range(0, len(q), block):
        d = _POP[q[s:s + block, None, :] ^ db[None, :, :]].sum(-1, dtype=np.int32)
        part = np.argpartition(d, 1, axis=1)[:, :2]
        dd = np.take_along_axis(d, part, 1)
        o = np.argsort(dd, 1)
        part, dd = np.take_along_axis(part, o, 1), np.take_along_axis(dd, o, 1)
        idx.append(part[:, 0]); d1.append(dd[:, 0]); d2.append(dd[:, 1])
    return np.concatenate(idx).astype(np.int32), np.concatenate(d1), np.concatenate(d2)

def knn2(q, db, threads=2):
    if _knn2_cpp is not None:
        return _knn2_cpp(np.ascontiguousarray(q), np.ascontiguousarray(db), threads)
    return knn2_numpy(q, db)

def ratio_matches(q, db, ratio=0.8, max_dist=64):
    """Lowe ratio test: keep query i -> db j when best < ratio * second-best."""
    j, d1, d2 = knn2(q, db)
    keep = (d1 < ratio * d2) & (d1 <= max_dist)
    return np.nonzero(keep)[0], j[keep]
