"""Give the face of a character more polygons and texture than its small surface would get.

Decimation, quad remeshing and UV packing all share detail out by area. Enlarging the face smoothly
before such a step and shrinking it back afterwards makes them spend more on it, without seams.
"""
import numpy as np

UP = 1


def face_region(vertices, faces=None):
    """(centre, radius) of a standing character's face in a Y-up mesh, or None for anything else."""
    from .rigging.skeleton import build_humanoid_skeleton
    V = np.asarray(vertices, float)
    try:
        sk = build_humanoid_skeleton(V, include_fingers=False, faces=faces)
    except Exception:
        return None
    lat, dep = sk.meta['lateral_axis'], sk.meta['depth_axis']
    H = float(np.ptp(V[:, UP]))
    if not sk.meta.get('legs_split') or H < 1.2 * np.ptp(V[:, lat]):
        return None
    head, top = sk.positions[sk.index('Head')], sk.positions[sk.index('Head_end')]
    size = top[UP] - head[UP]
    c = head.copy()
    c[UP] += 0.27 * size
    fwd = float(sk.meta.get('forward_sign', 1.0))
    near = (np.abs(V[:, lat] - c[lat]) < 0.02 * H) & (np.abs(V[:, UP] - c[UP]) < 0.02 * H)
    if near.sum() < 3 or not 0.05 * H < size < 0.4 * H:
        return None
    c[dep] = fwd * (fwd * V[near, dep]).max()
    return c, 0.6 * size


def _swell(r, gain):
    return r * (1 + gain * np.exp(-r * r))


def focus(points, region, gain=1.0):
    """Enlarge the surroundings of the face centre up to (1 + gain) times. Invertible for gain < 2.2."""
    c, radius = region
    d = np.asarray(points, float) - c
    r = np.linalg.norm(d, axis=1) / radius
    return c + d * (1 + gain * np.exp(-r * r))[:, None]


def unfocus(points, region, gain=1.0):
    c, radius = region
    d = np.asarray(points, float) - c
    r = np.linalg.norm(d, axis=1) / radius
    lo, hi = np.zeros_like(r), r.copy()
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        big = _swell(mid, gain) > r
        hi, lo = np.where(big, mid, hi), np.where(big, lo, mid)
    return c + d * (0.5 * (lo + hi) / np.maximum(r, 1e-12))[:, None]
