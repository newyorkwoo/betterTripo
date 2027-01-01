# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

"""GPU skin weights, forward kinematics, linear blend skinning and winding numbers (PyTorch)."""

import math
from typing import Optional

import numpy as np
import torch

from .skeleton import Skeleton


def get_device(device: Optional[str] = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def weld_vertices(vertices: np.ndarray, faces: np.ndarray, tol: float = 1e-6):
    """Merge coincident vertices (UV seams). Returns welded verts, faces and the original->welded map.

    Skin weights are computed on the welded mesh so both sides of a UV seam get identical
    weights and the seam cannot crack open when posed.
    """
    q = np.round(np.asarray(vertices, dtype=np.float64) / tol).astype(np.int64)
    _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    welded = np.asarray(vertices)[first]
    wf = inverse[np.asarray(faces)]
    return welded, wf, inverse


def unique_edges(faces: np.ndarray) -> np.ndarray:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)
    e = np.sort(e, axis=1)
    e = e[e[:, 0] != e[:, 1]]
    return np.unique(e, axis=0)


def vertex_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)  # area weighted
    n = torch.zeros_like(verts)
    for k in range(3):
        n.index_add_(0, faces[:, k], fn)
    return torch.nn.functional.normalize(n, dim=-1)


def signed_volume(verts: torch.Tensor, faces: torch.Tensor) -> float:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float((v0 * torch.cross(v1, v2, dim=-1)).sum() / 6.0)


def point_segment_distance(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    """p (N,3), a/b (S,3) -> distance (N,S) and closest points (N,S,3)."""
    ab = b - a
    denom = (ab * ab).sum(-1).clamp_min(1e-12)
    t = (((p[:, None, :] - a[None]) * ab[None]).sum(-1) / denom[None]).clamp(0, 1)
    c = a[None] + t[..., None] * ab[None]
    return (p[:, None, :] - c).norm(dim=-1), c


@torch.no_grad()
def voxel_occupancy(verts: torch.Tensor, faces: torch.Tensor, res: int = 256):
    """Solid inside/outside voxel grid of a triangle mesh, on the GPU.

    Scanline parity: rays along each axis through every voxel-column centre are intersected with
    all triangles, and voxels between the 1st/2nd, 3rd/4th... hits are inside. Done along x, y and z
    and combined by majority vote, so a few holes in a not-quite-watertight mesh do not flood a column.
    Returns (occ bool (nx,ny,nz), origin (3,), pitch float).
    """
    device = verts.device
    vmin, vmax = verts.min(0).values, verts.max(0).values
    pitch = float((vmax - vmin).max()) / (res - 4)
    origin = vmin - 2 * pitch
    dims = torch.ceil((vmax - origin) / pitch).long() + 2
    tri = verts[faces]  # (F,3,3)
    votes = torch.zeros(tuple(dims.tolist()), dtype=torch.int8, device=device)
    jitter = torch.tensor([0.1372, 0.2871], device=device)  # keep ray centres off exact edges/vertices
    for ax in range(3):
        u_ax, v_ax = [a for a in range(3) if a != ax]
        nu, nv, nw = int(dims[u_ax]), int(dims[v_ax]), int(dims[ax])
        toggles = torch.zeros((nu, nv, nw + 1), dtype=torch.int32, device=device)
        for s in range(0, tri.shape[0], 1 << 20):
            t = tri[s:s + (1 << 20)]
            uv = (t[..., [u_ax, v_ax]] - origin[[u_ax, v_ax]]) / pitch - 0.5 - jitter  # column index space
            w = (t[..., ax] - origin[ax]) / pitch - 0.5
            lo = torch.ceil(uv.min(1).values).long()
            hi = torch.floor(uv.max(1).values).long()
            cnt = ((hi - lo + 1).clamp_min(0)).prod(1)
            keep = cnt > 0
            if not keep.any():
                continue
            uv, w, lo, hi, cnt = uv[keep], w[keep], lo[keep], hi[keep], cnt[keep]
            span_u = (hi[:, 0] - lo[:, 0] + 1)
            tid = torch.repeat_interleave(torch.arange(len(cnt), device=device), cnt)
            off = torch.arange(int(cnt.sum()), device=device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
            iu = lo[tid, 0] + off % span_u[tid]
            iv = lo[tid, 1] + off // span_u[tid]
            q = torch.stack([iu, iv], 1).float()
            a, b, c = uv[tid, 0], uv[tid, 1], uv[tid, 2]
            v0, v1, v2 = b - a, c - a, q - a
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok = den.abs() > 1e-12
            l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / torch.where(ok, den, torch.ones_like(den))
            l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / torch.where(ok, den, torch.ones_like(den))
            l0 = 1 - l1 - l2
            hit = ok & (l0 >= 0) & (l1 >= 0) & (l2 >= 0) & (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
            if not hit.any():
                continue
            wz = l0 * w[tid, 0] + l1 * w[tid, 1] + l2 * w[tid, 2]
            k = torch.ceil(wz[hit]).long().clamp(0, nw)
            lin = (iu[hit] * nv + iv[hit]) * (nw + 1) + k
            toggles.view(-1).index_add_(0, lin, torch.ones_like(lin, dtype=torch.int32))
        inside = (torch.cumsum(toggles, 2)[..., :nw] % 2).to(torch.int8)  # (nu,nv,nw) in (u,v,ax) order
        perm = [0, 0, 0]
        perm[u_ax], perm[v_ax], perm[ax] = 0, 1, 2
        votes += inside.permute(*perm)
    return votes >= 2, origin, pitch


def occupancy_lookup(occ, origin, pitch, pts):
    idx = torch.floor((pts - origin) / pitch).long()
    dims = torch.tensor(occ.shape, device=pts.device)
    valid = ((idx >= 0) & (idx < dims)).all(-1)
    idx = torch.minimum(idx.clamp_min(0), dims - 1)
    return occ[idx[..., 0], idx[..., 1], idx[..., 2]] & valid


def _relax(D, mask, iters, check_every=16):
    """Chamfer distance propagation over 6 neighbours (and the 12 in-plane diagonals), all channels at once."""
    steps = [((1, 0, 0), 1.0), ((0, 1, 0), 1.0), ((0, 0, 1), 1.0),
             ((1, 1, 0), 1.4142), ((1, -1, 0), 1.4142), ((1, 0, 1), 1.4142),
             ((1, 0, -1), 1.4142), ((0, 1, 1), 1.4142), ((0, 1, -1), 1.4142)]
    X, Y, Z = D.shape[1:]

    def sl(o, n):
        return (slice(o, n), slice(0, n - o)) if o >= 0 else (slice(0, n + o), slice(-o, n))

    for it in range(iters):
        prev = D.clone() if it % check_every == 0 else None
        for (dx, dy, dz), c in steps:
            for sgn in (1, -1):
                (ax, bx), (ay, by), (az, bz) = sl(sgn * dx, X), sl(sgn * dy, Y), sl(sgn * dz, Z)
                D[:, ax, ay, az] = torch.minimum(D[:, ax, ay, az], D[:, bx, by, bz] + c)
        if mask is not None:
            D[:, ~mask] = float('inf')
        if prev is not None and torch.equal(prev, D):
            break
    return D


def _inside_geodesic(D, occ):
    """Distance from each bone's seeds through the solid voxels."""
    try:
        from .geodesic import solve
    except ImportError:  # numba missing: iterative relaxation, same metric but far slower
        return _relax(D, occ, iters=4 * max(occ.shape))
    out = torch.full_like(D, float('inf'))
    out[:, occ] = torch.as_tensor(solve(occ.cpu().numpy(), D[:, occ].cpu().numpy()), device=D.device)
    return out


def _dilate(x):
    return torch.nn.functional.max_pool3d(x[None, None].float(), 3, stride=1, padding=1)[0, 0] > 0.5


def _erode(x):
    return ~_dilate(~x)


def _arm_voxels(occ, thick, idx, ctr, skeleton, skin):
    """The arms with their surface layer. A strand that touches a sleeve would otherwise spread over that thin
    layer, down the forearm and into the hand, and the arm would follow the head. On the shoulder, where hair
    really does lie, only the skin of the thick part itself is taken."""
    out = torch.zeros_like(occ)
    pos = skeleton.positions
    height = float(np.ptp(pos[:, 1]))
    top, upper, lower = [], [], []
    for j, end in skeleton.segments:
        name = skeleton.names[j]
        a, b = np.asarray(pos[j], np.float32), np.asarray(pos[end], np.float32)
        if 'UpperArm' in name:
            top.append((a, a + 0.35 * (b - a)))
            upper.append((a + 0.35 * (b - a), b))
        elif any(k in name for k in ('LowerArm', 'Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Pinky')):
            lower.append((a, b))
    if not upper or not lower:
        return out

    def within(segments, reach):
        a, b = (torch.as_tensor(np.stack(q), device=ctr.device) for q in zip(*segments))
        near = torch.zeros_like(occ)
        for s in range(0, len(ctr), 1 << 19):
            i = idx[s:s + (1 << 19)][point_segment_distance(ctr[s:s + (1 << 19)], a, b)[0].min(1).values < reach * height]
            near[i[:, 0], i[:, 1], i[:, 2]] = True
        return near

    core = within(upper + lower, 0.045) & thick
    for _ in range(skin):
        core = _dilate(core)
    return (core | within(lower, 0.03) | _dilate(within(top, 0.06) & thick)) & occ


@torch.no_grad()
def hair_voxels(occ, origin, pitch, skeleton, thin_depth: int = 3, head_scale: float = 0.6, max_iters: int = 600):
    """Voxels of hair (and other thin pieces hanging off the head).

    Hair is thin: every hair voxel is within ``thin_depth`` erosions of the outside, while torso, shoulders
    and arms are much thicker. Starting from the head, grow only through thin voxels: strands are reached
    along themselves; a strand that marching cubes fused onto a shoulder plate stops at the thick plate,
    and fingers (thin, but hanging off the thick hand) are never reached.
    """
    names = skeleton.names
    if 'Head' not in names:
        return torch.zeros_like(occ)
    h = names.index('Head')
    kids = skeleton.children(h)
    a = torch.as_tensor(skeleton.positions[h], dtype=torch.float32, device=occ.device)
    b = torch.as_tensor(skeleton.positions[kids[0]], dtype=torch.float32, device=occ.device) if kids else a
    core = occ.clone()
    for _ in range(thin_depth):
        core = _erode(core)
    opened = core  # morphological opening: what survives belongs to something thicker than ~2*thin_depth voxels
    for _ in range(thin_depth):
        opened = _dilate(opened)
    thin = occ & ~opened
    idx = torch.nonzero(occ)
    ctr = origin + (idx.float() + 0.5) * pitch
    d = point_segment_distance(ctr, a[None], b[None])[0][:, 0]
    near = torch.zeros_like(occ)
    r = head_scale * float((b - a).norm())
    sel = d < r
    near[idx[sel, 0], idx[sel, 1], idx[sel, 2]] = True
    allowed = (thin & ~_arm_voxels(occ, opened, idx, ctr, skeleton, thin_depth + 1)) | near
    H = near.clone()
    for it in range(max_iters):
        nxt = _dilate(H) & allowed
        if it % 8 == 0 and torch.equal(nxt, H):
            break
        H = nxt
    return H


@torch.no_grad()
def compute_skin_weights(
    verts: np.ndarray,
    faces: np.ndarray,
    skeleton: Skeleton,
    device: torch.device,
    max_influences: int = 4,
    sigma_rel: float = 0.02,
    smooth_iters: int = 10,
    voxel_res: int = 256,
    chunk: int = 131072,
    return_info: bool = False,
    carve_points: np.ndarray = None,
    carve_radius_vox: float = 2.5,
    forbid=None,
    smooth_radius_rel: float = 0.01,
    blend_mask: np.ndarray = None,
    blend_radius_rel: float = 0.015,
    detect_hair: bool = True,
    antitear_jump: float = 0.15,
    antitear_rings: int = 25,
    antitear_rounds: int = 3,
    antitear_ref_edge: float = 0.0033,
    antitear_jump_cap: float = 0.3,
):
    """Geodesic voxel skinning on the GPU.

    ``carve_points``: points along cuts made by :func:`separate_fused_limbs`; solid voxels within
    ``carve_radius_vox`` voxels of them are emptied so distance cannot flow across the contact.

    1. voxelise the mesh into a solid inside/outside grid;
    2. from every bone, propagate distance *through the inside voxels only* (chamfer metric), so the
       distance from a hand to the thigh it hangs next to goes up the arm and down the body instead of
       across the air gap;
    3. each vertex reads the distances at the first solid voxel under it (stepping inwards along the
       normal), so loose armour plates, hair and spikes follow the body part beneath them;
    4. w_j = exp(-(g_j - g_min) / sigma), diffusion along mesh edges over ``smooth_radius_rel`` of the
       bounding diagonal (iterations scale with mesh density, at least ``smooth_iters``), keep the top
       ``max_influences``.

    ``forbid``: list of (vertex mask (N,), joint ids): those joints get zero weight on those vertices
    (an arm cut free from the body must not pull the body, and the other way round).
    Returns joint indices (N,K) int64 and weights (N,K) float32 (and an info dict if requested).
    """
    V = torch.as_tensor(np.asarray(verts), dtype=torch.float32, device=device)
    Fc = torch.as_tensor(np.asarray(faces, dtype=np.int64), device=device)
    N, J = V.shape[0], skeleton.num_joints
    diag = float((V.max(0).values - V.min(0).values).norm())
    sigma = sigma_rel * diag
    P = torch.as_tensor(skeleton.positions, dtype=torch.float32, device=device)
    normals = vertex_normals(V, Fc)
    if signed_volume(V, Fc) < 0:  # inward-facing winding -> make normals point outwards
        normals = -normals
    bone_joints = sorted(set(int(s[0]) for s in skeleton.segments))
    Jb = len(bone_joints)

    occ, origin, pitch = voxel_occupancy(V, Fc, voxel_res)
    carved = 0
    if carve_points is not None and len(carve_points):
        cp = torch.as_tensor(np.asarray(carve_points), dtype=torch.float32, device=device)
        rad = int(np.ceil(carve_radius_vox))
        base = torch.floor((cp - origin) / pitch).long()
        dims_c = torch.tensor(occ.shape, device=device)
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                for dz in range(-rad, rad + 1):
                    off = torch.tensor([dx, dy, dz], device=device)
                    vi = base + off
                    ctr = origin + (vi.float() + 0.5) * pitch
                    near = ((ctr - cp).norm(dim=1) <= carve_radius_vox * pitch) & ((vi >= 0) & (vi < dims_c)).all(1)
                    vi = vi[near]
                    carved += int(occ[vi[:, 0], vi[:, 1], vi[:, 2]].sum())
                    occ[vi[:, 0], vi[:, 1], vi[:, 2]] = False
    inside_idx = torch.nonzero(occ)
    centers = origin + (inside_idx.float() + 0.5) * pitch

    # seeds: inside voxels touched by each bone (widen the radius if a bone runs through a thin part)
    D = torch.full((Jb,) + tuple(occ.shape), float('inf'), device=device)
    seeded = []
    for b, j in enumerate(bone_joints):
        segs = [sg for sg in skeleton.segments if sg[0] == j]
        a = P[[sg[0] for sg in segs]]
        e = P[[sg[1] for sg in segs]]
        dseg = torch.full((centers.shape[0],), float('inf'), device=device)
        for s0 in range(0, centers.shape[0], 1 << 20):
            dseg[s0:s0 + (1 << 20)] = point_segment_distance(centers[s0:s0 + (1 << 20)], a, e)[0].min(1).values
        thr = 0.9 * pitch
        sel = dseg < thr
        while not bool(sel.any()) and thr < 8 * pitch:
            thr *= 1.5
            sel = dseg < thr
        if bool(sel.any()):
            ii = inside_idx[sel]
            D[b, ii[:, 0], ii[:, 1], ii[:, 2]] = dseg[sel] / pitch
        seeded.append(int(sel.sum()))

    D = _inside_geodesic(D, occ)
    # let distances leak a few voxels into the air so surface vertices just outside a thin part still read them
    D_out = _relax(D.clone(), None, iters=4)

    # vertex lookup: first solid voxel stepping inwards along the normal, else the leaked field
    dims = torch.tensor(occ.shape, device=device)
    G = torch.full((N, Jb), float('inf'), device=device)
    inward = torch.zeros(N, dtype=torch.bool, device=device)
    vox = torch.zeros((N, 3), dtype=torch.long, device=device)
    for s0 in range(0, N, chunk):
        p, n = V[s0:s0 + chunk], normals[s0:s0 + chunk]
        g = torch.full((p.shape[0], Jb), float('inf'), device=device)
        found = torch.zeros(p.shape[0], dtype=torch.bool, device=device)
        for k in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            q = p - n * (k * pitch)
            vi = torch.floor((q - origin) / pitch).long()
            ok = ((vi >= 0) & (vi < dims)).all(1)
            vi = torch.minimum(vi.clamp_min(0), dims - 1)
            hit = ok & occ[vi[:, 0], vi[:, 1], vi[:, 2]] & ~found
            if bool(hit.any()):
                vv = vi[hit]
                g[hit] = D[:, vv[:, 0], vv[:, 1], vv[:, 2]].T + k
                vox[s0:s0 + chunk][hit] = vv
                found |= hit
        rest = ~found
        if bool(rest.any()):
            vi = torch.minimum(torch.floor((p[rest] - origin) / pitch).long().clamp_min(0), dims - 1)
            g[rest] = D_out[:, vi[:, 0], vi[:, 1], vi[:, 2]].T
            vox[s0:s0 + chunk][rest] = vi
        G[s0:s0 + chunk] = g
        inward[s0:s0 + chunk] = found
    del D, D_out
    hair = torch.zeros(N, dtype=torch.bool, device=device)
    n_hair_vox = 0
    if detect_hair and skeleton.rig_type == 'humanoid':
        Hv = hair_voxels(occ, origin, pitch, skeleton)
        n_hair_vox = int(Hv.sum())
        Hd = _dilate(Hv)  # vertices just outside a strand read the voxel next to it
        hair = Hd[vox[:, 0], vox[:, 1], vox[:, 2]]
        # never call the head itself or the neck "hair" for restriction purposes - they carry no arm weight anyway
        arm_ids = [i for i, n in enumerate(skeleton.names) if any(k in n for k in ('UpperArm', 'LowerArm', 'Hand'))]
        head_ids = [skeleton.names.index(n) for n in ('Head', 'Neck') if n in skeleton.names]
        forbid = list(forbid or []) + [(hair.cpu().numpy(), arm_ids, head_ids)]

    gs = G * pitch
    gmin = gs.min(1, keepdim=True).values
    w = torch.exp(-(gs - gmin) / sigma)
    w[~torch.isfinite(w)] = 0
    w[(gs - gmin) > 6 * sigma] = 0
    unreached = ~torch.isfinite(gmin[:, 0])
    n_fallback = int(unreached.sum())
    W = torch.zeros((N, J), dtype=torch.float32, device=device)
    W[:, bone_joints] = w / w.sum(1, keepdim=True).clamp_min(1e-12)
    if n_fallback:  # pieces far from any solid voxel: nearest bone in space
        A = P[[sg[0] for sg in skeleton.segments]]
        B = P[[sg[1] for sg in skeleton.segments]]
        d = point_segment_distance(V[unreached], A, B)[0]
        jj = torch.as_tensor([sg[0] for sg in skeleton.segments], device=device)[d.argmin(1)]
        W[unreached] = 0
        W[unreached, jj] = 1.0

    segA = P[[sg[0] for sg in skeleton.segments]]
    segB = P[[sg[1] for sg in skeleton.segments]]
    seg_j = [sg[0] for sg in skeleton.segments]

    def _restrict(W, entries=None):
        entries = forbid if entries is None else entries
        if not entries:
            return W
        for entry in entries:
            mask, ids = entry[0], entry[1]
            fallback = entry[2] if len(entry) > 2 else None
            m = torch.as_tensor(np.asarray(mask), device=device)
            if not bool(m.any()) or not len(ids):
                continue
            sub = W[m]
            cut = sub.clone()
            cut[:, list(ids)] = 0
            tot = cut.sum(1, keepdim=True)
            keep = tot[:, 0] > 1e-6
            sub[keep] = cut[keep] / tot[keep]
            lost = ~keep
            if fallback and bool(lost.any()):  # nearest allowed bone in space
                cols = [k for k, j in enumerate(seg_j) if j in set(fallback)]
                d = point_segment_distance(V[m][lost], segA[cols], segB[cols])[0]
                jj = torch.as_tensor([seg_j[k] for k in cols], device=device)[d.argmin(1)]
                rows = torch.zeros_like(sub[lost])
                rows[torch.arange(rows.shape[0], device=device), jj] = 1.0
                sub[lost] = rows
            W[m] = sub
        return W

    W = _restrict(W)
    E_np = unique_edges(np.asarray(faces))
    el = np.linalg.norm(np.asarray(verts)[E_np[:, 0]] - np.asarray(verts)[E_np[:, 1]], axis=1)
    e_med = float(np.median(el)) if len(el) else diag
    n_smooth = int(min(1500, max(smooth_iters, np.ceil(2.0 * (smooth_radius_rel * diag / max(e_med, 1e-9)) ** 2))))
    if n_smooth > 0:
        smooth_iters = n_smooth
        E = torch.as_tensor(E_np, device=device)
        deg = torch.zeros(N, device=device)
        ones = torch.ones(E.shape[0], device=device)
        deg.index_add_(0, E[:, 0], ones)
        deg.index_add_(0, E[:, 1], ones)
        deg = deg.clamp_min(1)[:, None]
        for _ in range(smooth_iters):
            acc = torch.zeros_like(W)
            acc.index_add_(0, E[:, 0], W[E[:, 1]])
            acc.index_add_(0, E[:, 1], W[E[:, 0]])
            W = 0.5 * W + 0.5 * acc / deg
        W = _restrict(W)
        n_blend = 0
        if blend_mask is not None and bool(np.asarray(blend_mask).any()):
            # where an arm stays fused to the body (armpit band) spread the arm/body transition wide so the
            # band stretches evenly instead of tearing; done last so the zone edge blends into the
            # restricted weights around it
            bm = (torch.as_tensor(np.asarray(blend_mask), device=device) & ~hair)[:, None]
            n_blend = int(min(4000, np.ceil(2.0 * (blend_radius_rel * diag / max(e_med, 1e-9)) ** 2)))
            for _ in range(n_blend):
                acc = torch.zeros_like(W)
                acc.index_add_(0, E[:, 0], W[E[:, 1]])
                acc.index_add_(0, E[:, 1], W[E[:, 0]])
                W = torch.where(bm, 0.5 * W + 0.5 * acc / deg, W)

    # anti-tear: where weights still jump across a single edge (surfaces fused by marching cubes: hair lying
    # on a shoulder plate, an armour rim on skin) widen the transition locally so the fused sheet bends
    n_tear_v, tear_rounds = 0, 0
    # jump and rings were tuned on ~100k-face meshes. A coarser mesh changes weight faster per edge and covers
    # more surface per ring, so rescale both; otherwise a low-poly body is blurred from end to end.
    coarse = max(1.0, e_med / (antitear_ref_edge * diag))
    antitear_jump = min(antitear_jump * coarse, antitear_jump_cap)
    antitear_rings = max(3, int(round(antitear_rings / coarse)))
    if n_smooth > 0 and antitear_rounds > 0:
        for _ in range(antitear_rounds):
            jump = (W[E[:, 0]] - W[E[:, 1]]).abs().sum(1) > antitear_jump
            if not bool(jump.any()):
                break
            zone = torch.zeros(N, dtype=torch.bool, device=device)
            zone[E[jump, 0]] = True
            zone[E[jump, 1]] = True
            for _ in range(antitear_rings):  # dilate over the mesh graph
                z = zone.clone()
                z[E[:, 0]] |= zone[E[:, 1]]
                z[E[:, 1]] |= zone[E[:, 0]]
                zone = z
            n_tear_v = max(n_tear_v, int(zone.sum()))
            zm = (zone & ~hair)[:, None]  # hair keeps its head weights; the plate it lies on adapts
            for _ in range(2 * antitear_rings * antitear_rings // 2):
                acc = torch.zeros_like(W)
                acc.index_add_(0, E[:, 0], W[E[:, 1]])
                acc.index_add_(0, E[:, 1], W[E[:, 0]])
                W = torch.where(zm, 0.5 * W + 0.5 * acc / deg, W)
            tear_rounds += 1
    if bool(hair.any()):
        W = _restrict(W, forbid[-1:])  # only the hair entry (appended last)
    dead = W.sum(1) < 1e-6  # e.g. vertices left without faces by a cut: nearest bone in space
    if bool(dead.any()):
        A = P[[sg[0] for sg in skeleton.segments]]
        B = P[[sg[1] for sg in skeleton.segments]]
        jj = torch.as_tensor([sg[0] for sg in skeleton.segments], device=device)[
            point_segment_distance(V[dead], A, B)[0].argmin(1)]
        W[dead] = 0
        W[dead, jj] = 1.0
    K = min(max_influences, J)
    if K < J:
        # continuous truncation: subtract the first dropped weight. A hard top-K jumps wherever the K-th and
        # (K+1)-th bones swap between neighbouring vertices (a visible crease when the dropped bone moves);
        # here the weight a bone loses at that point is already ~0
        w, idx = W.topk(K + 1, dim=1)
        soft = (w[:, :K] - w[:, K:]).clamp_min(0)
        ok = soft.sum(1, keepdim=True) > 1e-6
        w = torch.where(ok, soft, w[:, :K])
        idx = idx[:, :K]
    else:
        w, idx = W.topk(K, dim=1)
    w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
    idx_np, w_np = idx.cpu().numpy().astype(np.int64), w.cpu().numpy().astype(np.float32)
    if not return_info:
        return idx_np, w_np
    info = {
        'method': 'geodesic_voxel', 'voxel_res': list(occ.shape), 'voxel_pitch': pitch, 'voxels_carved': carved,
        'voxel_inside_fraction': float(occ.float().mean()),
        'seed_voxels_per_bone': {skeleton.names[j]: c for j, c in zip(bone_joints, seeded)},
        'vertices_mapped_inward': int(inward.sum()), 'vertices_outside_lookup': int(N - inward.sum()),
        'vertices_nearest_bone_fallback': n_fallback, 'smooth_iterations': n_smooth, 'blend_iterations': n_blend if n_smooth > 0 else 0,
        'blend_vertices': int(np.asarray(blend_mask).sum()) if blend_mask is not None else 0,
        'antitear_vertices': n_tear_v, 'antitear_rounds': tear_rounds,
        'hair_voxels': n_hair_vox, 'hair_vertices': int(hair.sum()),
        'restricted_vertices': int(sum(int(np.asarray(e[0]).sum()) for e in (forbid or []))),
    }
    return idx_np, w_np, info


# ----------------------------------------------------------------------------- kinematics

def axis_angle_to_matrix(axis: torch.Tensor, angle: float) -> torch.Tensor:
    axis = torch.nn.functional.normalize(axis, dim=-1)
    x, y, z = axis.tolist()
    c, s = math.cos(angle), math.sin(angle)
    C = 1 - c
    return torch.tensor([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                         [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                         [z * x * C - y * s, z * y * C + x * s, c + z * z * C]], dtype=torch.float32)


def forward_kinematics(skeleton: Skeleton, local_rot: torch.Tensor) -> torch.Tensor:
    """local_rot (J,3,3) rotations about each joint -> skinning matrices (J,4,4) = G_j * B_j^-1."""
    device = local_rot.device
    J = skeleton.num_joints
    rest = torch.as_tensor(skeleton.positions, dtype=torch.float32, device=device)
    offs = torch.as_tensor(skeleton.local_offsets(), dtype=torch.float32, device=device)
    G = [None] * J
    for j in range(J):
        L = torch.eye(4, device=device)
        L[:3, :3] = local_rot[j]
        L[:3, 3] = offs[j]
        p = skeleton.parents[j]
        G[j] = L if p < 0 else G[p] @ L
    G = torch.stack(G)
    inv_bind = torch.eye(4, device=device).repeat(J, 1, 1)
    inv_bind[:, :3, 3] = -rest
    return G @ inv_bind


def linear_blend_skinning(verts: torch.Tensor, joint_idx: torch.Tensor, weights: torch.Tensor,
                          skin_mats: torch.Tensor, chunk: int = 524288) -> torch.Tensor:
    out = torch.empty_like(verts)
    R, t = skin_mats[:, :3, :3], skin_mats[:, :3, 3]
    for s in range(0, verts.shape[0], chunk):
        v, ji, w = verts[s:s + chunk], joint_idx[s:s + chunk], weights[s:s + chunk]
        Rv = torch.einsum('nkij,nj->nki', R[ji], v) + t[ji]  # (n,K,3)
        out[s:s + chunk] = (w[..., None] * Rv).sum(1)
    return out


@torch.no_grad()
def winding_number(points: torch.Tensor, verts: torch.Tensor, faces: torch.Tensor,
                   face_chunk: int = 1 << 18) -> torch.Tensor:
    """Generalised winding number (Jacobson et al. 2013): ~1 inside a closed mesh, ~0 outside."""
    batch = max(1, (1 << 24) // max(1, min(face_chunk, faces.shape[0])))  # points x faces per step: bounds the memory
    if points.shape[0] > batch:
        return torch.cat([winding_number(p, verts, faces, face_chunk) for p in points.split(batch)])
    total = torch.zeros(points.shape[0], dtype=torch.float32, device=points.device)
    for s in range(0, faces.shape[0], face_chunk):
        f = faces[s:s + face_chunk]
        a = verts[f[:, 0]][None] - points[:, None]
        b = verts[f[:, 1]][None] - points[:, None]
        c = verts[f[:, 2]][None] - points[:, None]
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        det = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        total += 2.0 * torch.atan2(det, den).sum(1)
    return total / (4.0 * math.pi)


# (joint, half the width of the bend as a share of the height)
HINGES = (('LowerArm', 0.022), ('Hand', 0.014), ('LowerLeg', 0.03))


def tighten_hinges(vertices, skeleton, idx, w):
    """Let elbows, wrists and knees bend at the joint only.

    The smooth weights spread a bend over half the limb, so it curves like a hose. Here the share between the bone
    above a hinge and everything below it depends on nothing but the distance from the hinge. Weights of other bones
    stay as they are. Returns new ``(idx, w)`` with the same number of influences.
    """
    V, w = np.asarray(vertices, float), np.asarray(w, float)
    names, pos = list(skeleton.names), np.asarray(skeleton.positions, float)
    H, k = float(np.ptp(V[:, 1])), idx.shape[1]
    full = np.zeros((len(V), len(names)))
    np.add.at(full, (np.arange(len(V))[:, None], idx), w)
    for side in 'LR':
        for name, half in HINGES:
            if f'{side}_{name}' not in names:
                continue
            j = names.index(f'{side}_{name}')
            up, below = skeleton.parents[j], list(skeleton.subtree(j))
            kids = skeleton.children(j)
            if up < 0 or not kids:
                continue
            a, b = pos[j] - pos[up], pos[kids].mean(0) - pos[j]
            across = a / max(np.linalg.norm(a), 1e-9) + b / max(np.linalg.norm(b), 1e-9)
            across /= max(np.linalg.norm(across), 1e-9)
            t = np.clip(((V - pos[j]) @ across / (half * H) + 1) / 2, 0, 1)
            t = t * t * (3 - 2 * t)
            lower, total = full[:, below].sum(1), full[:, below].sum(1) + full[:, up]
            on = total > 1e-6
            scale = np.where(lower > 1e-6, t * total / np.maximum(lower, 1e-6), 0)
            full[:, below] = np.where(on[:, None], full[:, below] * scale[:, None], full[:, below])
            full[:, j] += np.where(on & (lower <= 1e-6), t * total, 0)
            full[:, up] = np.where(on, (1 - t) * total, full[:, up])
    new = np.argsort(-full, 1, kind='stable')[:, :k]
    top = np.take_along_axis(full, new, 1)
    return new.astype(idx.dtype), (top / np.maximum(top.sum(1, keepdims=True), 1e-9)).astype(np.float32)


FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')


def tighten_fingers(vertices, skeleton, idx, w):
    """Give every finger to its own chain, or a closing hand drags the neighbours and half the palm along.

    Only what already follows the hand is shared out anew, and only on hands with five modelled fingers.
    """
    V, w = np.asarray(vertices, float), np.asarray(w, float)
    names, pos = list(skeleton.names), np.asarray(skeleton.positions, float)
    H, k = float(np.ptp(V[:, 1])), idx.shape[1]
    full = np.zeros((len(V), len(names)))
    np.add.at(full, (np.arange(len(V))[:, None], idx), w)

    def step(x):
        x = np.clip(x, 0, 1)
        return x * x * (3 - 2 * x)

    for side in 'LR':
        if not all(f'{side}_{f}_{e}' in names for f in FINGERS for e in ('1', '2', 'end')):
            continue
        hand = names.index(f'{side}_Hand')
        group = list(skeleton.subtree(hand))
        total = full[:, group].sum(1)
        on = np.nonzero(total > 1e-6)[0]
        dist, first, second, along = [], [], [], []
        for f in FINGERS:
            a, m, b = (pos[names.index(f'{side}_{f}_{e}')] for e in ('1', '2', 'end'))
            u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            t = (V[on] - a) @ u
            dist.append(np.linalg.norm(V[on] - a - np.clip(t, 0, np.linalg.norm(b - a))[:, None] * u, axis=1) / H)
            along.append(t / H)
            half = 0.008 if f == 'Thumb' else 0.005
            first.append(step((t / H / half + 1) / 2))
            second.append(step(((V[on] - m) @ u / H / half + 1) / 2))
        dist, first, second, along = map(np.array, (dist, first, second, along))
        near, row = dist.argmin(0), np.arange(len(on))
        reach = np.where(near == 0, 0.02, 0.016)
        s1 = first[near, row] * step((reach - dist[near, row]) / 0.005 + 1)
        s2 = second[near, row]
        full[np.ix_(on, group)] = 0
        full[on, hand] = total[on] * (1 - s1)
        for j, f in enumerate(FINGERS):
            q = near == j
            full[on[q], names.index(f'{side}_{f}_1')] = (total[on] * s1 * (1 - s2))[q]
            full[on[q], names.index(f'{side}_{f}_2')] = (total[on] * s1 * s2)[q]
        # the web between two fingers follows both, or it tears when only one of them bends
        other = dist.copy()
        other[0], other[near, row] = np.inf, np.inf
        mate = other.argmin(0)
        web = 0.5 * step(1 - (other[mate, row] - dist[near, row]) / 0.004) * (1 - step((along[near, row] - 0.015) / 0.006))
        for q in np.nonzero((near > 0) & (web > 1e-3))[0]:
            for e in '12':
                a, b = (names.index(f'{side}_{FINGERS[x]}_{e}') for x in (near[q], mate[q]))
                full[on[q], b] = full[on[q], a] * web[q]
                full[on[q], a] *= 1 - web[q]
    new = np.argsort(-full, 1, kind='stable')[:, :k]
    top = np.take_along_axis(full, new, 1)
    return new.astype(idx.dtype), (top / np.maximum(top.sum(1, keepdims=True), 1e-9)).astype(np.float32)
