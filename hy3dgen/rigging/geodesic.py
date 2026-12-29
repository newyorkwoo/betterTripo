"""Exact multi-source shortest paths through solid voxels, one independent problem per bone."""
import heapq

import numpy as np
from numba import njit, prange

# 18-neighbourhood with the chamfer costs used by skinning._relax
_OFFSETS = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if 0 < abs(a) + abs(b) + abs(c) < 3]
_COSTS = np.array([1.0 if sum(map(abs, o)) == 1 else 1.4142 for o in _OFFSETS], np.float32)


@njit(parallel=True, cache=True)
def _dijkstra(nbr, cost, seeds):
    out = seeds.copy()
    for j in prange(seeds.shape[0]):
        d = out[j]
        heap = [(np.float32(0), np.int64(0))]
        heap.pop()
        for i in range(d.shape[0]):
            if d[i] < np.inf:
                heapq.heappush(heap, (d[i], np.int64(i)))
        while len(heap):
            x, i = heapq.heappop(heap)
            if x > d[i]:
                continue
            for k in range(nbr.shape[1]):
                m = nbr[i, k]
                if m >= 0:
                    y = np.float32(x + cost[k])
                    if y < d[m]:
                        d[m] = y
                        heapq.heappush(heap, (y, np.int64(m)))
    return out


def solve(occ: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """``occ``: bool grid; ``seeds``: (B, n_solid) start distances in ``np.nonzero(occ)`` order (inf = none)."""
    ii = np.argwhere(occ)
    ids = np.full(np.array(occ.shape) + 2, -1, np.int64)  # padded, so neighbours never wrap around
    ids[tuple((ii + 1).T)] = np.arange(len(ii))
    nbr = np.stack([ids[tuple((ii + 1 + np.array(o)).T)] for o in _OFFSETS], 1)
    return _dijkstra(nbr, _COSTS, np.ascontiguousarray(seeds, dtype=np.float32))
