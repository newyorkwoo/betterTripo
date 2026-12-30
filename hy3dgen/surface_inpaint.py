"""Fill the parts of a baked texture that no camera saw, along the mesh surface.

Neighbouring texels in a UV atlas often belong to unrelated parts of the model, so
inpainting in UV space drops specks of hair colour on legs and feet. Here the missing
colour is diffused over the welded mesh instead, which also crosses UV seams correctly.
"""
import cv2
import numba as nb
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@nb.njit(cache=True)
def _raster(uv, h, w):
    """Face id (-1 outside every chart) and two barycentrics for each texel centre."""
    fid = np.full((h, w), -1, np.int32)
    bary = np.zeros((h, w, 2), np.float32)
    for f in range(len(uv)):
        x0, y0 = uv[f, 0]
        x1, y1 = uv[f, 1]
        x2, y2 = uv[f, 2]
        d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(d) < 1e-12:
            continue
        for y in range(max(0, int(np.ceil(min(y0, y1, y2)))), min(h - 1, int(np.floor(max(y0, y1, y2)))) + 1):
            for x in range(max(0, int(np.ceil(min(x0, x1, x2)))), min(w - 1, int(np.floor(max(x0, x1, x2)))) + 1):
                a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / d
                b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / d
                if a >= -1e-6 and b >= -1e-6 and a + b <= 1 + 1e-6:
                    fid[y, x] = f
                    bary[y, x, 0] = a
                    bary[y, x, 1] = b
    return fid, bary


@nb.njit(cache=True)
def _gather(fid, bary, faces, tex, trust, n):
    """Average the trusted texels around every vertex."""
    col = np.zeros((n, 3))
    good = np.zeros(n)
    conf = np.zeros(n)
    total = np.zeros(n)
    corner = np.zeros(3)
    for y in range(fid.shape[0]):
        for x in range(fid.shape[1]):
            f = fid[y, x]
            if f < 0:
                continue
            corner[0], corner[1] = bary[y, x]
            corner[2] = 1 - corner[0] - corner[1]
            for k in range(3):
                v = faces[f, k]
                w = max(corner[k], 0.0) ** 2
                total[v] += w
                if trust[y, x] > 0:
                    good[v] += w
                    conf[v] += w * trust[y, x]
                    for c in range(3):
                        col[v, c] += w * tex[y, x, c]
    return col, good, total, conf


@nb.njit(cache=True)
def _compose(fid, bary, faces, tex, ok, fill, conf, keep):
    out = tex.copy()
    for y in range(fid.shape[0]):
        for x in range(fid.shape[1]):
            f = fid[y, x]
            if f < 0:
                continue
            a, b = bary[y, x, 0], bary[y, x, 1]
            c = 1 - a - b
            i, j, k = faces[f]
            t = 0.0
            if ok[y, x] and keep:
                t = 1.0
            elif ok[y, x]:
                t = min(max(a * conf[i] + b * conf[j] + c * conf[k], 0.0), 1.0)
                t = t * t * (3 - 2 * t)
            for ch in range(3):
                s = a * fill[i, ch] + b * fill[j, ch] + c * fill[k, ch]
                out[y, x, ch] = t * tex[y, x, ch] + (1 - t) * s
    return out


def _edges(faces):
    e = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    e = np.unique(e, axis=0)
    return e[e[:, 0] != e[:, 1]]


def _vertex_normals(pos, faces):
    t = pos[faces]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n = np.zeros_like(pos)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20), np.linalg.norm(fn, axis=1) / 2


def _clean(known, edges, area, n, min_area, erode):
    """Forget trusted islands too small to be real detail, and the rim next to unseen surface."""
    def drop_small(mask):
        e = edges[mask[edges].all(1)]
        g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n))
        lab = connected_components(g, directed=False)[1]
        size = np.bincount(lab, area * mask, lab.max() + 1)
        return mask & (size[lab] >= min_area), lab

    known, lab = drop_small(known)
    core = known.copy()
    for _ in range(erode):
        rim = edges[core[edges[:, 0]] != core[edges[:, 1]]]
        core = core.copy()
        core[rim.ravel()] = False
    # A thin strand is all rim: keep the whole island when erosion would remove most of it.
    before = np.bincount(lab, area * known, lab.max() + 1)
    after = np.bincount(lab, area * core, lab.max() + 1)
    return core | (known & (after < 0.4 * before)[lab])


def _drop_stains(known, edges, area, n, col, conf, max_area, step=0.06, max_conf=0.35, min_contact=0.25):
    """Forget small patches of a foreign colour on the border of the seen region.

    Next to an occluder (a lock of hair, the other leg) a view leaves slivers of the wrong
    surface. They matter because the fill would spread them. Patches a view saw well are real
    details (an eye under the fringe) and stay.
    """
    near = known[edges[:, 0]] != known[edges[:, 1]]
    rim = np.zeros(n, bool)
    rim[edges[near].ravel()] = True
    e = edges[known[edges].all(1)]
    e = e[np.abs(col[e[:, 0]] - col[e[:, 1]]).max(1) < step]
    lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False)[1]
    size = np.bincount(lab, area * known, lab.max() + 1)
    touches = np.bincount(lab, rim & known, lab.max() + 1) > 0
    sure = np.bincount(lab, area * known * conf, lab.max() + 1) / np.maximum(size, 1e-20)
    # A patch with nothing trusted around it (the tip of an antenna) is the only evidence there is.
    i, j = edges.T
    border = lab[i] != lab[j]
    pair = known[i] & known[j]
    rim_all = np.bincount(np.r_[lab[i], lab[j]], np.r_[border, border], lab.max() + 1)
    rim_seen = np.bincount(np.r_[lab[i], lab[j]], np.r_[border & pair, border & pair], lab.max() + 1)
    contact = rim_seen / np.maximum(rim_all, 1)
    stain = known & ((size < max_area) & touches & (sure < max_conf) & (contact > min_contact))[lab]
    ring = edges[stain[edges[:, 0]] != stain[edges[:, 1]]]  # its neighbours are half stained
    stain[ring.ravel()] = True
    return known & ~stain


def _palette(col, known, colours):
    """Label every known vertex with one of a few main colours (k-means in Lab)."""
    lab = cv2.cvtColor(col[known].astype(np.float32).clip(0, 1)[None], cv2.COLOR_RGB2LAB)[0]
    k = min(colours, len(lab))
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    return cv2.kmeans(lab, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)[1].ravel(), k


def _diffuse_regions(pos, normals, edges, known, col, colours):
    """Fill with whole regions of colour. Plain diffusion between white armour, a dark suit and a pink
    stripe gives a muddy mix that is none of them; here every vertex goes to the colour group with the
    strongest influence and takes that group's local shade."""
    label, k = _palette(col, known, colours)
    member = np.zeros((len(pos), k))
    member[np.where(known)[0], label] = 1
    values = np.concatenate([member] + [member * col[:, c:c + 1] for c in range(3)], axis=1)
    out = _diffuse(pos, normals, edges, known, values)
    share = np.maximum(out[:, :k], 0)
    shade = np.stack([out[:, k * (c + 1):k * (c + 2)] for c in range(3)], 2) / np.maximum(share, 1e-9)[..., None]
    pick = (share / np.maximum(share.max(1, keepdims=True), 1e-9)) ** 12  # a narrow edge, not a grey ramp
    pick /= np.maximum(pick.sum(1, keepdims=True), 1e-30)
    return np.where(known[:, None], col, np.clip((pick[..., None] * shade).sum(1), 0, 1))


def _diffuse(pos, normals, edges, known, col):
    """Harmonic fill of the unknown vertices; concave creases (hair on back) barely conduct."""
    n = len(pos)
    fill = np.where(known[:, None], col, 0.0)
    i, j = edges.T
    d = pos[j] - pos[i]
    length = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    concave = np.maximum(((normals[i] - normals[j]) * d).sum(1) / length, 0)
    w = np.exp(-4 * concave) / length
    w /= w.mean()
    A = sp.coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr()
    lab = connected_components(A, directed=False)[1]
    reach = np.bincount(lab, known, lab.max() + 1)[lab] > 0
    u = np.where(~known & reach)[0]
    if len(u):
        k = np.where(known)[0]
        L = sp.diags(np.asarray(A[u].sum(1)).ravel() + 1e-9) - A[u][:, u]
        fill[u] = spl.splu(L.tocsc()).solve(A[u][:, k] @ fill[k])
    lost = np.where(~reach)[0]
    if len(lost):
        done = np.where(reach)[0]
        fill[lost] = fill[done[cKDTree(pos[done]).query(pos[lost])[1]]]
    return fill


def _fill_pockets(pos, normals, edges, area, known, col, radius, max_area=2e-4):
    """Colour what a lock of hair or a strap just hid from the same surface beside it: close by, in the same
    plane and facing the same way. Diffusion would bring in the colour of the lock where the two touch."""
    e = edges[~known[edges].any(1)]
    lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(pos),) * 2), directed=False)[1]
    small = np.bincount(lab, area * ~known, lab.max() + 1)[lab] < max_area * area.sum()
    src, dst = np.where(known)[0], np.where(~known & small)[0]
    if not len(src) or not len(dst):
        return known, col
    dist, near = cKDTree(pos[src]).query(pos[dst], k=min(64, len(src)), distance_upper_bound=radius)
    dist, near = dist.reshape(len(dst), -1), near.reshape(len(dst), -1)
    ok = np.isfinite(dist)
    near = src[np.where(ok, near, 0)]
    step = pos[near] - pos[dst][:, None]
    lift = np.abs((step * normals[dst][:, None]).sum(2)) + np.abs((step * normals[near]).sum(2))
    ok &= ((normals[near] * normals[dst][:, None]).sum(2) > 0.75) & (lift < 0.5 * dist + 1e-4)
    cost = np.where(ok, dist + 2 * lift, np.inf)
    best = cost.argmin(1)
    hit = np.isfinite(cost.min(1))
    known, col = known.copy(), col.copy()
    col[dst[hit]] = col[near[np.arange(len(dst)), best][hit]]
    known[dst[hit]] = True
    return known, col


def surface_inpaint(texture, trust, vtx_pos, pos_idx, vtx_uv, uv_idx,
                    min_island=1e-4, erode=0, max_stain=6e-4, min_contact=0.25, keep_seen=False, skip_rim=0, colours=0, pockets=0,
                    return_known=False):
    """texture: HxWx3 float in [0, 1]; trust: HxW, 0 where no view saw the texel,
    up to 1 where one saw it head on; vtx_uv: glTF/OpenGL style, v pointing up.

    min_island is the smallest trusted patch worth keeping, as a fraction of the total area.
    keep_seen leaves every trusted texel exactly as it is and only fills the rest.
    skip_rim takes the fill colours from that many vertices inside the seen region, past an ink outline.
    pockets > 0 first closes small hidden places from the same plane within that distance (share of the size).
    colours > 0 fills with whole regions of that many main colours instead of blending them (flat artwork).
    """
    tex = np.ascontiguousarray(texture, dtype=np.float32)
    h, w = tex.shape[:2]
    trust = np.ascontiguousarray(trust, dtype=np.float32)
    ok = trust > 0
    if not ok.any():
        return (tex, np.zeros(len(vtx_pos), bool)) if return_known else tex
    scale = np.ptp(vtx_pos, axis=0).max()
    _, first, inv = np.unique(np.round(vtx_pos / scale * 1e6).astype(np.int64), axis=0,
                              return_index=True, return_inverse=True)
    pos = vtx_pos[first].astype(np.float64) / scale
    faces = inv.reshape(-1)[pos_idx].astype(np.int64)
    n = len(pos)

    uv = (np.c_[vtx_uv[:, 0], 1 - vtx_uv[:, 1]] * [w - 1, h - 1])[uv_idx].astype(np.float64)
    fid, bary = _raster(uv, h, w)
    col, good, total, conf = _gather(fid, bary, faces, tex, trust, n)
    normals, farea = _vertex_normals(pos, faces)
    area = np.bincount(faces.ravel(), np.repeat(farea / 3, 3), n)
    edges = _edges(faces)
    known = (good > (0.1 if keep_seen else 0.6) * total) & (total > 0)
    cleaned = _clean(known, edges, area, n, min_island * area.sum(), erode)
    if cleaned.any():
        known = cleaned
    elif not known.any():
        known = good > 0
    col = col / np.maximum(good, 1e-12)[:, None]
    conf = conf / np.maximum(good, 1e-12)
    for _ in range(3):  # removing a stain can uncover the next ring of it
        kept = _drop_stains(known, edges, area, n, col, conf, max_stain * area.sum(),
                            min_contact=min_contact)
        if not kept.any() or (kept == known).all():
            break
        known = kept
    source = _clean(known, edges, area, n, 0, skip_rim) if skip_rim else known
    if pockets:
        closed, col = _fill_pockets(pos, normals, edges, area, known, col, pockets)
        source = source | (closed & ~known)
    fill = _diffuse_regions(pos, normals, edges, source, col, colours) if colours else \
        _diffuse(pos, normals, edges, source, col)
    out = _compose(fid, bary, faces, tex, ok, fill.astype(np.float32), known.astype(np.float32), keep_seen)

    # Gutters copy the nearest chart texel so that mipmaps and filtering stay clean.
    empty = (fid < 0)
    if empty.any() and not empty.all():
        lab = cv2.distanceTransformWithLabels(empty.astype(np.uint8), cv2.DIST_L2, 5,
                                              labelType=cv2.DIST_LABEL_PIXEL)[1]
        colour = np.zeros((lab.max() + 1, 3), np.float32)
        colour[lab[~empty]] = out[~empty]
        out[empty] = colour[lab[empty]]
    out = np.clip(out, 0, 1)
    return (out, known[inv.reshape(-1)]) if return_known else out
