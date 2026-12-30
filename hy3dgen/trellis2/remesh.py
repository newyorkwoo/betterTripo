"""From the raw surface of TRELLIS.2 to a closed mesh the rest of the project can use.

The decoder gives quads with random winding, thousands of pinholes and some inner walls. ``close`` rebuilds one
closed, consistently oriented surface; ``reduce`` brings it to a face count without opening it again.
Run as ``python -m hy3dgen.trellis2.remesh raw.glb out.glb --faces 100000`` so that its memory is given back.
"""
import argparse
import time

import numpy as np
import trimesh
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


def fan_holes(v, f, most=12):
    e = np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1)
    u, c = np.unique(e, axis=0, return_counts=True); b = u[c == 1]
    lab = connected_components(coo_matrix((np.ones(len(b)), b.T), (len(v),) * 2), directed=False)[1]
    ids, at = np.unique(lab[b[:, 0]], return_inverse=True); size = np.bincount(at)
    mid = np.stack([np.bincount(at, v[b].mean(1)[:, k]) / size for k in range(3)], 1)
    ok = (size[at] <= most) & (np.bincount(b.ravel(), minlength=len(v))[b] == 2).all(1)
    return np.r_[v, mid], np.r_[f, np.c_[b, len(v) + at][ok]]


def blocked(wall):
    """In how many of the 26 directions a voxel sees a wall. Unlike a flood fill this survives a hole in the skin."""
    n = np.zeros(wall.shape, np.uint8)
    for d in np.ndindex(3, 3, 3):
        d = np.array(d) - 1
        if not d.any(): continue
        ax = int(np.nonzero(d)[0][0]); w = np.moveaxis(wall, ax, 0); c = np.moveaxis(n, ax, 0)
        side = np.delete(d, ax); order = range(len(w)) if d[ax] > 0 else range(len(w) - 1, -1, -1)
        seen = np.zeros(w.shape[1:], bool)
        for i in order:
            for k in (0, 1):
                if side[k]:
                    seen = np.roll(seen, side[k], k); np.moveaxis(seen, k, 0)[0 if side[k] > 0 else -1] = False
            seen |= w[i]; c[i] += seen
    return n


def tri_dist(p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a
    dot = lambda x, y: (x * y).sum(-1)
    n = np.cross(ab, ac); nn = np.maximum(dot(n, n), 1e-30)
    w = dot(np.cross(ab, ap), n) / nn; u = dot(np.cross(ap, ac), n) / nn
    d = np.where((u >= 0) & (w >= 0) & (u + w <= 1), dot(ap, n) ** 2 / nn, np.inf)
    for s, t in ((a, b), (b, c), (c, a)):
        k = np.clip(dot(p - s, t - s) / np.maximum(dot(t - s, t - s), 1e-30), 0, 1)[:, None]
        q = p - s - k * (t - s); d = np.minimum(d, dot(q, q))
    return np.sqrt(d)


def close(v, f, res, eps=0.9):
    """``res``: voxels per unit. The surface ends up ``eps`` voxels further out, which bridges what is left of the
    holes; at 1024 that is less than a thousandth of the height."""
    v, f = fan_holes(v, f)
    pad = 6; lo = v.min(0) - pad / res; shape = np.ceil((v.max(0) - lo) * res).astype(int) + pad
    q = (v - lo) * res; T = q[f]
    s = [T.mean(1), T.min(1) * 0 + (T[:, 0] + T[:, 1]) / 2, (T[:, 1] + T[:, 2]) / 2, (T[:, 2] + T[:, 0]) / 2, T[:, 0], T[:, 1], T[:, 2]]
    pts, face = np.concatenate(s), np.tile(np.arange(len(f)), len(s))
    near = np.zeros(shape, bool); near[tuple(np.round(pts).astype(int).T)] = True
    near = nd.binary_dilation(near, iterations=4)
    idx = np.argwhere(near); tree = cKDTree(pts); best = np.full(len(idx), np.inf, np.float32)
    for i in range(0, len(idx), 1 << 20):
        p = idx[i:i + (1 << 20)].astype(float); _, k = tree.query(p, k=6, workers=6)
        for j in range(6): t = T[face[k[:, j]]]; best[i:i + (1 << 20)] = np.minimum(best[i:i + (1 << 20)], tri_dist(p, t[:, 0], t[:, 1], t[:, 2]))
    field = np.full(shape, 4., np.float32); field[near] = np.minimum(best, 4)
    free = field > eps; cube = nd.generate_binary_structure(3, 1)
    # only where it is deep: a narrow crease between two parts is hidden too, but it is outside
    n = blocked(~free)
    hidden = nd.binary_dilation(((n >= 25) & (field > 2.8)) | ((n == 26) & (field > 1.7)), cube, iterations=5, mask=free)
    lab, _ = nd.label(free & ~hidden); outside = lab == lab[0, 0, 0]
    # stray specks: solid that vanishes when opened by a voxel and is no thin strand
    solid = ~outside; core = nd.binary_opening(solid, nd.generate_binary_structure(3, 1), iterations=1)
    lab, n = nd.label(solid & ~nd.binary_dilation(core, iterations=1)); size = np.bincount(lab.ravel()); size[0] = 1 << 30
    outside |= size[lab] < 40
    field = np.where(outside, np.maximum(field - eps, .05), -np.minimum(np.abs(field - eps) + .2, 2) * 1)
    field[~outside & (field > -.0)] = -.2
    # just inside the shell the true value is small; keep it so that the surface stays smooth
    inner = ~outside & near; val = np.empty(shape, np.float32); val[near] = best
    field[inner] = np.where(val[inner] <= eps, val[inner] - eps, -eps)
    x, g, _, _ = marching_cubes(field, 0, gradient_direction='ascent')
    m = trimesh.Trimesh(x, g[:, ::-1], process=False)
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces)); c = np.bincount(lab)
    m.update_faces(np.isin(lab, np.nonzero(c > 0.0005 * len(g))[0])); m.remove_unreferenced_vertices()
    return trimesh.Trimesh(m.vertices / res + lo, m.faces, process=False)


def reduce(mesh, faces):
    """Largest part only, two units high and centred, with ``faces`` triangles and still closed."""
    import pymeshlab
    lab = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    f = mesh.faces[lab == np.bincount(lab).argmax()]
    used, f = np.unique(f, return_inverse=True)
    v = mesh.vertices[used]
    v = v * 2 / max(np.ptp(v, axis=0).max(), 1e-9)
    v = v - (v.min(0) + v.max(0)) / 2
    s = pymeshlab.MeshSet()
    s.add_mesh(pymeshlab.Mesh(v, f.reshape(-1, 3)))
    s.meshing_decimation_quadric_edge_collapse(targetfacenum=int(faces), preservetopology=True, preservenormal=True,
                                               qualitythr=0.3, optimalplacement=True)
    q = s.current_mesh()
    return trimesh.Trimesh(q.vertex_matrix(), q.face_matrix(), process=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source')
    ap.add_argument('out')
    ap.add_argument('--faces', type=int, default=100000)
    ap.add_argument('--resolution', type=int, default=1024)
    a = ap.parse_args()
    t = time.time()
    m = trimesh.load(a.source, force='mesh', process=False)
    m = close(np.asarray(m.vertices, float), np.asarray(m.faces), a.resolution)
    m = reduce(m, a.faces)
    m.export(a.out)
    print(f'{len(m.faces)} faces, closed {m.is_watertight}, {time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()
