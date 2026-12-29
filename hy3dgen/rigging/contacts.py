# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

"""Cut limbs that marching cubes fused to the body (a hand resting on a thigh, an elbow on the waist).

Generated meshes are one surface: where a hand touches the thigh the two surfaces are merged, so the
hand cannot move without tearing the thigh. This module

1. labels every vertex with a body part by *radius-normalised* bone distance (d / limb radius). Plain
   distance puts the outside of a thick thigh closer to a thin hand bone; normalising by limb thickness
   moves the boundary onto the actual contact;
2. finds the faces joining a distal limb part (forearm, hand) directly to the body/legs - at a real
   shoulder the upper arm always sits in between, so it is never cut;
3. removes those bridge faces and caps the resulting holes on each side separately;
4. returns points along the cut so the voxel skinning can carve the contact out of the solid too.
"""

import numpy as np
import torch

from .skeleton import Skeleton
from .skinning import point_segment_distance

# part groups for a humanoid: distal limb parts must never share a face with the body group
DISTAL_GROUPS = {
    'L_arm': ('L_LowerArm', 'L_Hand'),
    'R_arm': ('R_LowerArm', 'R_Hand'),
}
BODY_GROUP = ('Hips', 'Spine', 'Chest', 'L_UpperLeg', 'L_LowerLeg', 'L_Foot', 'R_UpperLeg', 'R_LowerLeg', 'R_Foot')
ARM_ROOTS = {'L_arm': ('L_Shoulder', 'L_UpperArm'), 'R_arm': ('R_Shoulder', 'R_UpperArm')}
UPPER_ARM = {'L_arm': 'L_UpperArm', 'R_arm': 'R_UpperArm'}
# everything within this fraction of the upper-arm length from the shoulder (upper-arm) joint is the arm
# root: the armpit stays connected; below it an upper arm fused to the side of the torso is cut like a
# hand resting on a thigh
ARM_ROOT_FRACTION = 0.6
# kept armpit bands blend arm and body weights within this fraction of the bounding diagonal
BLEND_RADIUS = 0.02
# of a cut that runs into the armpit, the part within this many root radii of the joint is kept and blended
ARMPIT_KEEP = 1.25
# bones of each arm group that must not influence the body once the arm is cut free (and vice versa)
ARM_BONES = {'L_arm': ('L_UpperArm', 'L_LowerArm', 'L_Hand'), 'R_arm': ('R_UpperArm', 'R_LowerArm', 'R_Hand')}


@torch.no_grad()
def limb_radii(skeleton: Skeleton, verts: torch.Tensor, samples: int = 16, chunk: int = 1 << 18):
    """Median distance from each bone segment to the surface (the limb's thickness around that bone)."""
    device = verts.device
    P = torch.as_tensor(skeleton.positions, dtype=torch.float32, device=device)
    radii = {}
    t = torch.linspace(0.15, 0.85, samples, device=device)[:, None]
    for j, e in skeleton.segments:
        pts = P[j] + t * (P[e] - P[j])  # (samples,3)
        best = torch.full((samples,), float('inf'), device=device)
        for s in range(0, verts.shape[0], chunk):
            best = torch.minimum(best, torch.cdist(pts, verts[s:s + chunk]).min(1).values)
        radii[j] = float(best.median().clamp_min(1e-4))
    return radii


@torch.no_grad()
def label_parts(skeleton: Skeleton, verts: torch.Tensor, radii: dict, chunk: int = 1 << 17):
    """Per-vertex body part: argmin_b distance(vertex, bone b) / radius(b)."""
    device = verts.device
    P = torch.as_tensor(skeleton.positions, dtype=torch.float32, device=device)
    seg_j = [j for j, _ in skeleton.segments]
    A = P[[j for j, _ in skeleton.segments]]
    B = P[[e for _, e in skeleton.segments]]
    r = torch.tensor([radii[j] for j in seg_j], device=device)
    lab = torch.empty(verts.shape[0], dtype=torch.long, device=device)
    seg_j_t = torch.tensor(seg_j, device=device)
    for s in range(0, verts.shape[0], chunk):
        d = point_segment_distance(verts[s:s + chunk], A, B)[0] / r
        lab[s:s + chunk] = seg_j_t[d.argmin(1)]
    return lab


_POS = None  # position lookup for the cap being built (set by cap_holes)


def _fan_poly(poly):
    """Faces closing the polygon ``poly`` (boundary order), wound against it like a cap.

    With positions available the polygon is zipped: two chains from ``poly[0]`` to its farthest vertex are
    joined advancing by arc length, which gives no long spikes on the elongated, non-convex loops a cut
    leaves (a plain fan does).
    """
    n = len(poly)
    if _POS is None or n < 5:
        return [[poly[0], poly[k + 1], poly[k]] for k in range(1, n - 1)]
    P = np.asarray([_POS(v) for v in poly])
    t = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))
    if t < 1 or t > n - 2:
        return [[poly[0], poly[k + 1], poly[k]] for k in range(1, n - 1)]
    L = list(range(0, t + 1))
    R = [0] + list(range(n - 1, t - 1, -1))

    def arc(ch):
        d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[ch], axis=0), axis=1))]
        return d / max(d[-1], 1e-12)

    sL, sR = arc(L), arc(R)
    i = j = 0
    out = []
    while i < len(L) - 1 or j < len(R) - 1:
        if j >= len(R) - 1 or (i < len(L) - 1 and sL[i + 1] <= sR[j + 1]):
            out.append([poly[L[i]], poly[R[j]], poly[L[i + 1]]])
            i += 1
        else:
            out.append([poly[L[i]], poly[R[j]], poly[R[j + 1]]])
            j += 1
    return [f for f in out if len(set(f)) == 3]


def _smooth_loops(verts, loops, side, movable, iters=12):
    """Straighten the staircase a face-wise cut leaves: Taubin-smooth each lip loop along itself.

    Only ``movable`` vertices move; vertices where the loop changes side (ends of a slit) and vertices on
    several loops stay put.
    """
    count = {}
    for lp in loops:
        for v in lp:
            count[v] = count.get(v, 0) + 1
    for lp in loops:
        lp = np.asarray(lp)
        if len(lp) < 6:
            continue
        fix = ~movable[lp] | (np.asarray([count[v] for v in lp]) > 1)
        if side is not None:
            sd = side[lp]
            fix |= (sd != np.roll(sd, 1)) | (sd != np.roll(sd, -1))
        if fix.all():
            continue
        P = verts[lp].copy()
        for _ in range(iters):
            for lam in (0.5, -0.53):
                lap = 0.5 * (np.roll(P, 1, 0) + np.roll(P, -1, 0)) - P
                P[~fix] += lam * lap[~fix]
        verts[lp[~fix]] = P[~fix]
    return verts


class _NewVerts:
    """Vertices added while capping: positions, the existing vertex each is attached to, its side."""

    def __init__(self, verts, side):
        self.verts, self.side = verts, side
        self.pos, self.src, self.sd = [], [], []

    def p(self, i):
        return self.verts[i] if i < len(self.verts) else self.pos[i - len(self.verts)]

    def add(self, p, src, sd):
        self.pos.append(p)
        self.src.append(int(src))
        self.sd.append(bool(sd))
        return len(self.verts) + len(self.pos) - 1

    def chord(self, u, w, n, sd, nudge):
        """n new points strictly between vertices u and w."""
        pu, pw = self.verts[u], self.verts[w]
        out = []
        for k in range(1, n + 1):
            t = k / (n + 1)
            out.append(self.add(pu + t * (pw - pu) + nudge, u if t < 0.5 else w, sd))
        return out


def _fan(loop, side, nv=None, step=None):
    """Caps for one boundary loop.

    With ``side`` (bool per vertex), a loop that runs along both lips of a rip is split where the side
    changes and each run is closed on its own, so the cap never reconnects what the cut separated. An
    open slit (exactly two runs, ends joined through the kept armpit) leaves a thin gap between the two
    closing chords; with ``nv`` it is bridged by a triangle strip between sampled chords - zero area at
    rest, the armpit skin when the arm is raised.
    """
    if side is None or len(set(side[loop].tolist())) < 2:
        return _fan_poly(loop)
    sd = side[loop]
    i0 = int(np.nonzero(sd != np.roll(sd, 1))[0][0])
    loop = loop[i0:] + loop[:i0]
    sd = side[loop]
    runs, cur = [], [loop[0]]
    for v, s_ in zip(loop[1:], sd[1:]):
        if s_ == side[cur[-1]]:
            cur.append(v)
        else:
            runs.append(cur)
            cur = [v]
    runs.append(cur)
    if len(runs) != 2 or nv is None or min(len(r) for r in runs) < 2:
        out = []
        for r in runs:
            out += _fan_poly(r)
        return out
    A, B = runs  # boundary order: A[0..] then B[0..], back to A[0]
    a1, ak, b1, bm = A[0], A[-1], B[0], B[-1]
    length = max(float(np.linalg.norm(nv.verts[a1] - nv.verts[ak])), float(np.linalg.norm(nv.verts[b1] - nv.verts[bm])))
    n = int(np.clip(round(length / max(step, 1e-9)), 1, 200))
    up = np.array([0.0, 1.0, 0.0]) * (0.5 * step * 1e-3)
    pA = nv.chord(ak, a1, n, bool(side[a1]), up)   # chord of run A, from its end back to its start
    pB = nv.chord(b1, bm, n, bool(side[b1]), -up)  # chord of run B, start to end
    out = _fan_poly(A + pA) + _fan_poly(B + pB[::-1])
    row0 = [ak] + pA + [a1]
    row1 = [b1] + pB + [bm]
    for i in range(len(row0) - 1):  # strip cells, wound like the rest of the cap
        r0, r1, q0, q1 = row0[i], row0[i + 1], row1[i], row1[i + 1]
        out += [[r1, q0, r0], [r1, q1, q0]]
    return out


def cap_holes(faces: np.ndarray, touched: np.ndarray, side: np.ndarray = None, verts: np.ndarray = None,
              movable: np.ndarray = None):
    """Triangulate the boundary loops that pass through ``touched`` vertices (the cut).

    A kept face's boundary half-edge a->b gets a cap face containing b->a, so caps are wound consistently
    with the surface they close. ``side``/``verts``: see :func:`_fan`. Returns (caps, loops, new_verts)
    where new_verts = (positions (M,3), attached source vertex (M,), side (M,)) for vertices the caps add
    (indices len(verts) + i). With ``movable`` (bool per vertex) the lip loops are smoothed first,
    in place in ``verts``.
    """
    nv = _NewVerts(verts, side) if (verts is not None and side is not None) else None
    step = None
    if nv is not None:
        e = faces[:: max(1, len(faces) // 200000)]
        step = float(np.median(np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1))) * 2.0
    he = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)
    near = np.isin(he, touched).any(1)
    he = he[near]
    n = int(faces.max()) + 1
    rev = he[:, 1] * n + he[:, 0]
    all_he = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)
    all_keys = all_he[:, 0] * n + all_he[:, 1]
    boundary = he[~np.isin(rev, all_keys)]
    nxt = {}
    for a, b in boundary:
        nxt.setdefault(int(a), []).append(int(b))
    found = []  # (loop, closed-sub-loop?)
    while nxt:
        start = next(iter(nxt))
        loop, v = [start], start
        while True:
            outs = nxt.get(v)
            if not outs:
                break
            w = outs.pop()
            if not outs:
                del nxt[v]
            if w == start:
                break
            if w in loop:  # figure-eight through a non-manifold vertex: close the sub-loop here
                i = loop.index(w)
                sub = loop[i:]
                if len(sub) >= 3:
                    found.append((sub, True))
                loop = loop[:i + 1]
                v = w
                continue
            loop.append(w)
            v = w
        if len(loop) >= 3:
            found.append((loop, False))
    if nv is not None and movable is not None:
        _smooth_loops(verts, [lp for lp, _ in found], side, movable)
    global _POS
    _POS = nv.p if nv is not None else None
    caps, loops = [], 0
    try:
        for lp, sub in found:
            caps += _fan(lp, side) if sub else _fan(lp, side, nv, step)
            loops += 0 if sub else 1
    finally:
        _POS = None
    caps = np.asarray(caps, dtype=np.int64).reshape(-1, 3)
    if nv is None or not nv.pos:
        return caps, loops, (np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, bool))
    return caps, loops, (np.asarray(nv.pos), np.asarray(nv.src, np.int64), np.asarray(nv.sd, bool))


def _components(n_vertices, faces):
    """Vertex connected components (union-find over face edges)."""
    parent = np.arange(n_vertices)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]], 0)
    for a, b in e:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n_vertices)])


def _components_fast(n_vertices, faces):
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 0)
        g = coo_matrix((np.ones(len(e), dtype=np.int8), (e[:, 0], e[:, 1])), shape=(n_vertices, n_vertices))
        return connected_components(g, directed=False)[1]
    except ImportError:
        return _components(n_vertices, faces)


def _group_masks(verts, labels, skeleton, group):
    """(root, distal) vertex masks of an arm group.

    root: shoulder-labelled vertices plus every vertex inside a sphere around the upper-arm joint (the
    armpit, whatever its label); distal: upper arm / forearm / hand vertices outside that sphere.
    """
    names = skeleton.names
    ua = names.index(UPPER_ARM[group])
    child = [e for j, e in skeleton.segments if j == ua]
    a = np.asarray(skeleton.positions[ua])
    length = float(np.linalg.norm(np.asarray(skeleton.positions[child[0]]) - a)) if child else 0.0
    near = np.linalg.norm(np.asarray(verts) - a, axis=1) < ARM_ROOT_FRACTION * length
    root = np.isin(labels, [names.index(n) for n in ARM_ROOTS[group][:1]]) | near
    distal = np.isin(labels, [names.index(n) for n in ARM_BONES[group]]) & ~root
    return root, distal


def _contact_bridge(verts, faces, labels, skeleton, group):
    """Faces on the surface Voronoi boundary between the distal limb and everything else.

    With the limb root (shoulder/upper arm) taken out, the forearm+hand can only reach the rest of the
    surface through fused contacts. Grow both regions over the surface at once (multi-source Dijkstra on
    edge lengths); where they meet is the contact, and the faces straddling it are the bridge.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    root, distal = _group_masks(verts, labels, skeleton, group)
    other = ~root & ~distal
    fm = faces[~root[faces].any(1)]
    e = np.unique(np.sort(np.concatenate([fm[:, [0, 1]], fm[:, [1, 2]], fm[:, [2, 0]]], 0), 1), axis=0)
    w = np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1) + 1e-9
    n = len(verts)
    gph = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    used = np.zeros(n, dtype=bool)
    used[fm.reshape(-1)] = True
    seeds = np.nonzero((distal | other) & used)[0]
    _, _, src = dijkstra(gph, directed=False, indices=seeds, min_only=True, return_predecessors=True)
    region = np.full(n, -1)
    ok = src >= 0
    region[ok] = distal[src[ok]].astype(int)  # 1 = distal limb side, 0 = body side
    fr = region[faces]
    return (~root[faces].any(1)) & (fr == 1).any(1) & (fr == 0).any(1)


def _distal_side(verts, skeleton, faces, labels, group):
    """(root mask, vertices connected to the distal arm without passing the root, main-body mask).

    The main body is the root-free component holding the most body-labelled vertices; a fingertip that
    happens to be labelled "thigh" but hangs off the hand does not count as body.
    """
    names = skeleton.names
    root, distal = _group_masks(verts, labels, skeleton, group)
    body = np.isin(labels, [names.index(n) for n in BODY_GROUP if n in names]) & ~root & ~distal
    keep = ~root[faces].any(1)
    comp = _components_fast(len(labels), faces[keep])
    used = np.zeros(len(labels), dtype=bool)
    used[faces[keep].reshape(-1)] = True
    # the arm is the component holding most of its distal vertices; the body the one holding most body
    # vertices (copies made by a rip keep their source label, so single labels are not trusted)
    dc, bc = comp[distal & used], comp[body & used]
    arm = np.bincount(dc).argmax() if len(dc) else -2
    main = np.bincount(bc).argmax() if len(bc) else -1
    return root, (comp == arm) & used, (comp == main) & used


def check_separation(skeleton: Skeleton, faces: np.ndarray, labels: np.ndarray, group: str, verts=None):
    """True when, with the arm root removed, the rest of the arm no longer touches the body."""
    root, side, body = _distal_side(verts, skeleton, faces, labels, group)
    return not bool((side & body).any())


def _cut_sides(verts, faces, bridge, labels, skeleton, group):
    """Arm-side mask once the bridge faces are cut (arm root taken out of the graph).

    Pieces that end up neither with the arm nor with the main body (a fingertip the labels put on the
    thigh, cut off at the label boundary) join the side most of their bridge neighbours are on.
    """
    names = skeleton.names
    root, distal = _group_masks(verts, labels, skeleton, group)
    body = np.isin(labels, [names.index(n) for n in BODY_GROUP if n in names]) & ~root & ~distal
    keep = ~bridge & ~root[faces].any(1)
    comp = _components_fast(len(verts), faces[keep])
    used = np.zeros(len(verts), dtype=bool)
    used[faces[keep].reshape(-1)] = True
    dc = comp[distal & used]
    arm_main = int(np.bincount(dc).argmax()) if len(dc) else -2
    arm_c = {arm_main}
    bc = comp[body & used]
    main = int(np.bincount(bc).argmax()) if len(bc) else -1
    side = (comp == arm_main) & used
    bf = faces[bridge]
    n_islands = 0
    for c in set(np.unique(comp[used]).tolist()) - arm_c - {main}:
        in_c = comp[bf] == c
        touch = in_c.any(1)
        if not touch.any():
            continue
        nb = bf[touch][~in_c[touch]]
        if side[nb].mean() >= 0.5:
            side |= (comp == c) & used
            n_islands += 1
    side[~used & ~root] = distal[~used & ~root]
    return side, root, n_islands


def _armpit_band(verts, faces, bridge, skeleton, group, keep=ARMPIT_KEEP):
    """Bridge faces of the armpit itself: those of a cut cluster that runs up to the arm root, within
    ``keep`` x the root radius of the upper-arm joint.

    Ripping right into the armpit opens a slit that wraps around the fold, which no flat cap can close
    nicely, so that short piece stays connected and is blended. Further down (an upper arm fused to the
    side of the torso) the cut goes ahead, so the torso side does not follow a raised arm.
    """
    bidx = np.nonzero(bridge)[0]
    if not len(bidx):
        return np.zeros_like(bridge)
    bf = faces[bidx]
    comp = _components_fast(len(verts), bf)
    fcomp = comp[bf[:, 0]]
    names = skeleton.names
    ua = names.index(UPPER_ARM[group])
    child = [e for j, e in skeleton.segments if j == ua]
    a = np.asarray(skeleton.positions[ua])
    length = float(np.linalg.norm(np.asarray(skeleton.positions[child[0]]) - a)) if child else 0.0
    d = np.linalg.norm(verts[bf].reshape(-1, 3) - a, axis=1).reshape(-1, 3).min(1)
    r_root = ARM_ROOT_FRACTION * length
    band = np.zeros_like(bridge)
    for c in np.unique(fcomp):
        sel = fcomp == c
        if d[sel].min() < 1.2 * r_root:  # this cluster reaches the armpit
            band[bidx[sel & (d < keep * r_root)]] = True
    return band


def _rip(verts, faces, bridge, side, offset):
    """Split the surface along the bridge faces instead of deleting them.

    Each bridge face goes to the side most of its vertices are on; its other vertex gets a copy owned by
    that side (moved ``offset`` so welding keeps it apart). Both sides end up with coincident open
    boundaries that are capped separately: at rest nothing shows, posed each side is closed.
    """
    f = faces.copy()
    bidx = np.nonzero(bridge)[0]
    owner = side[f[bidx]].sum(1) >= 2
    copy_of, new_pos, new_side = {}, [], []
    n0 = len(verts)
    for fi, own in zip(bidx, owner):
        for k in range(3):
            v = int(f[fi, k])
            if bool(side[v]) != bool(own):
                key = (v, bool(own))
                if key not in copy_of:
                    copy_of[key] = n0 + len(new_pos)
                    new_pos.append(v)
                    new_side.append(bool(own))
                f[fi, k] = copy_of[key]
    src = np.asarray(new_pos, dtype=np.int64)
    if len(src):
        nrm = np.zeros((len(src), 3))
        nrm[:, 1] = 1.0
        v_new = np.concatenate([verts, verts[src] + offset * nrm], 0)
        side_new = np.concatenate([side, np.asarray(new_side, dtype=bool)])
    else:
        v_new, side_new = verts, side
    return v_new, f, side_new, src


@torch.no_grad()
def separate_fused_limbs(verts: np.ndarray, faces: np.ndarray, skeleton: Skeleton, device: torch.device,
                         groups=('L_arm', 'R_arm')):
    """Split forearms/hands/upper arms that are fused to the body. Returns (verts_out, faces_out,
    copy_src, carve_points (M,3), info).

    The surface is ripped along the contact: original vertices keep their indices; vertices
    ``len(verts) + i`` are copies of ``copy_src[i]`` (one per side of the rip). Holes are capped per side.
    """
    verts = np.asarray(verts, dtype=np.float64)
    if skeleton.rig_type != 'humanoid':
        return verts, faces, np.zeros(0, np.int64), np.zeros((0, 3), np.float32), {'skipped': 'only humanoid rigs are cut'}
    V = torch.as_tensor(verts, dtype=torch.float32, device=device)
    radii = limb_radii(skeleton, V)
    labels = label_parts(skeleton, V, radii).cpu().numpy()
    names = skeleton.names
    f = np.asarray(faces, dtype=np.int64)
    diag = float(np.linalg.norm(verts.max(0) - verts.min(0)))
    info = {'limb_radius': {names[j]: round(r, 4) for j, r in radii.items()}, 'contacts': {}}
    carve_all, ripped, capped, caps_added, restored = [], 0, 0, 0, 0
    band_pts, touched_all, arm_sides, cap_list = [], [], [], []
    src_all = np.zeros(0, dtype=np.int64)
    forbid = []
    arm_ids = {g: [names.index(n) for n in ARM_BONES[g]] for g in groups}
    body_ids = [names.index(n) for n in BODY_GROUP if n in names]
    for g in groups:
        c_info = {'fused_before': not check_separation(skeleton, f, labels, g, verts), 'bridge_faces': 0, 'passes': 0}
        side = root = None
        if c_info['fused_before']:
            bridge = _contact_bridge(verts, f, labels, skeleton, g)
            if bridge.any():
                side, root, n_isl = _cut_sides(verts, f, bridge, labels, skeleton, g)
                band = _armpit_band(verts, f, bridge, skeleton, g)
                if band.any():
                    band_pts.append(verts[f[band]].reshape(-1, 3))
                bridge = bridge & ~band
                c_info.update(bridge_faces=int(bridge.sum()), armpit_band_faces_kept=int(band.sum()), passes=1,
                              islands_joined_to_arm=n_isl)
                if bridge.any():
                    c_info['centers'] = [np.round(verts[f[bridge]].mean((0, 1)), 3).tolist()]
                    carve_all.append(verts[f[bridge]].reshape(-1, 3))
            if bridge.any():
                n_before = len(verts)
                touched_old = np.unique(f[bridge])
                verts2, f2, side2, src = _rip(verts, f, bridge, side, offset=2e-5 * diag)
                touched = np.unique(np.concatenate([touched_old, np.arange(n_before, len(verts2))]))
                mov = np.zeros(len(verts2), dtype=bool)
                mov[touched] = True
                caps, n_loops, (npos, nsrc, nside) = cap_holes(f2, touched=touched, side=side2, verts=verts2, movable=mov)
                if len(npos):  # chord / strip vertices: appended like rip copies, attached to a lip vertex
                    verts2 = np.concatenate([verts2, npos], 0)
                    side2 = np.concatenate([side2, nside])
                    src = np.concatenate([src, np.where(nsrc < n_before, nsrc, src[np.clip(nsrc - n_before, 0, max(len(src) - 1, 0))] if len(src) else nsrc)])
                base = np.arange(n_before)
                if len(src_all):
                    base[n_before - len(src_all):] = src_all
                if len(src):
                    src_all = np.concatenate([src_all, base[src]])
                    labels = np.concatenate([labels, labels[src]])
                    root = np.concatenate([root, root[src]])
                    forbid = [(np.concatenate([m, m[src]]),) + tuple(r) for m, *r in forbid]
                    arm_sides = [np.concatenate([m, m[src]]) for m in arm_sides]
                verts, f, side = verts2, (np.concatenate([f2, caps], 0) if len(caps) else f2), side2
                if len(caps):
                    cap_list.append(caps)
                touched_all.append(touched)
                ripped += int(bridge.sum())
                caps_added += int(len(caps))
                capped += n_loops
        sep_root, sep_side, sep_main = _distal_side(verts, skeleton, f, labels, g)
        c_info['fused_after'] = bool((sep_side & sep_main).any())
        info['contacts'][g] = c_info
        if side is not None and (not c_info['fused_after'] or c_info.get('armpit_band_faces_kept')):
            # once an arm is free its bones must not pull the body, and body bones must not pull the arm
            # (an arm piece left with only body weights falls back to its nearest arm bone)
            forbid.append((~side & ~root, arm_ids[g], None))
            forbid.append((side & ~root, body_ids, arm_ids[g]))
            arm_sides.append(side.copy())
    # around a kept armpit band the weights must blend, not switch: no restriction there, extra smoothing
    blend = np.zeros(len(verts), dtype=bool)
    if band_pts:
        from scipy.spatial import cKDTree
        bp = np.concatenate(band_pts, 0)
        dd, _ = cKDTree(bp[::max(1, len(bp) // 20000)]).query(verts, distance_upper_bound=2 * BLEND_RADIUS * diag)
        free = dd < BLEND_RADIUS * diag  # no restriction here
        blend = np.isfinite(dd)  # smoothed last over this wider zone so the restriction fades in
        forbid = [(m & ~free,) + tuple(r) for m, *r in forbid]
    info['blend_vertices'] = int(blend.sum())
    info['blend_mask'] = blend  # popped by the caller
    cut = np.zeros(len(verts), dtype=bool)
    for t in touched_all:
        cut[t] = True
    info['cut_mask'] = cut  # popped by the caller
    arm_side = np.zeros(len(verts), dtype=bool)
    for m in arm_sides:
        arm_side |= m
    info['arm_side_mask'] = arm_side  # popped by the caller
    info['cap_faces'] = np.concatenate(cap_list, 0) if cap_list else np.zeros((0, 3), np.int64)  # popped
    info['faces_ripped'] = ripped
    info['vertices_split'] = int(len(src_all))
    info['cap_faces_added'] = caps_added
    info['holes_capped'] = capped
    carve = np.concatenate(carve_all, 0).astype(np.float32) if carve_all else np.zeros((0, 3), np.float32)
    info['forbid'] = forbid  # list of (vertex mask, joint ids, fallback ids); popped by the caller
    return verts, f, src_all, carve, info
