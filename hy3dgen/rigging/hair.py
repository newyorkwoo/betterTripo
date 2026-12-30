"""Hair chains: bones, continuous skin weights and baked secondary motion for long hair.

Generated hair is one fused sheet with a few loose strands, so chains are not cut per strand. Every hair vertex
gets coordinates (column across the head, distance along the hair) and blends the two nearest chains and the two
nearest bones of each. That is at most four influences and leaves no seam between chains.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

BACK_COLUMNS = (-0.8, -0.4, 0.0, 0.4, 0.8)
BONES = 4  # per chain, plus an end marker


def _edges(F):
    return np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)


def _pieces(tri, n):
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]]])
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]


def drop_crumbs(V, faces, original, smallest=25):
    """Remove tiny loose pieces that a cut created; pieces that small in the original model are kept."""
    def sizes(vertices, f):
        _, inv = np.unique(np.round(vertices, 6), axis=0, return_inverse=True)
        tri = inv.reshape(-1)[f]
        part = _pieces(tri, inv.max() + 1)
        return np.bincount(part)[part[tri[:, 0]]]
    if sizes(*original).min() < smallest:
        return faces
    return faces[sizes(V, faces) >= smallest]


def hair_mask(V, F, skeleton, res=256):
    """Vertices on thin geometry reached from the head. ``skeleton`` uses the canonical joint names."""
    import torch
    from .skinning import _dilate, hair_voxels, voxel_occupancy
    Vt = torch.as_tensor(V, dtype=torch.float32)
    occ, origin, pitch = voxel_occupancy(Vt, torch.as_tensor(F, dtype=torch.int64), res)
    H = _dilate(hair_voxels(occ, origin, pitch, skeleton))
    i = torch.minimum(torch.floor((Vt - origin) / pitch).long().clamp_min(0), torch.tensor(H.shape) - 1)
    return H[i[:, 0], i[:, 1], i[:, 2]].numpy()


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _chin_height(v, axis_x, neck_y, root_y, H, forward):
    """Height of the chin: walking down the middle of the face, the first place where the profile steps back.

    Returns ``root_y`` when there is no such step (a mask, a beard, a scarf up to the mouth).
    """
    mid = np.abs(v[:, 0] - axis_x) < 0.02 * H
    seen = []
    for y in np.arange(root_y, neck_y - 0.04 * H, -0.01 * H):
        band = mid & (np.abs(v[:, 1] - y) < 0.006 * H)
        if not band.any():
            continue
        front = (forward * v[band, 2]).max()
        if len(seen) and front < max(z for _, z in seen[-3:]) - 0.025 * H:
            return seen[-1][0] - 0.005 * H
        seen.append((y, front))
    return root_y


def _move_as_one(p, W, H, rounds=3):
    """Average the weights ``W`` of hair points ``p`` over what is near in space, not along the surface.

    Strands lie on top of each other but are measured each along itself. Unless what is in one place moves as one,
    the lower strand comes out through the upper one."""
    dist, nb = cKDTree(p).query(p, k=min(96, len(p)), distance_upper_bound=0.03 * H)
    dist, nb = dist.reshape(len(p), -1), nb.reshape(len(p), -1)
    near = np.where(np.isfinite(dist), np.exp(-(np.minimum(dist, H) / (0.015 * H)) ** 2), 0)
    near /= near.sum(1, keepdims=True)
    nb = np.minimum(nb, len(p) - 1)
    for _ in range(rounds):
        W = np.stack([(near * W[:, j][nb]).sum(1) for j in range(W.shape[1])], 1)
    return W


def loose_locks(v, E, hair, head, root_y, H, forward=1.0):
    """Locks modelled as pieces of their own that hang from the head in front: [(vertex ids, distance from top)]."""
    n = len(v)
    _, piece = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    main = np.bincount(piece).argmax()
    rest = cKDTree(v[piece == main])
    out = []
    for k in np.unique(piece[hair]):
        ids = np.nonzero(piece == k)[0]
        if k == main or len(ids) < 30:
            continue
        p = v[ids]
        top, size = p[:, 1].max(), np.ptp(p, axis=0)
        end = p[p[:, 1] > top - 0.03 * H]
        width = np.median([np.ptp(p[b][:, [0, 2]], axis=0).max() for y in np.linspace(p[:, 1].min(), top, 12)[2:-2]
                           if (b := np.abs(p[:, 1] - y) < 0.01 * H).sum() > 3] or [np.inf])
        if (size[1] < 0.07 * H or width > 0.35 * size[1] or top < root_y - 0.08 * H
                or p[:, 1].min() > root_y - 0.05 * H or forward * (p[:, 2].mean() - head[2]) < 0
                or rest.query(end)[0].min() > 0.02 * H):
            continue
        # walk down the middle of the lock
        ys = np.linspace(top, p[:, 1].min(), 24)
        mid = np.array([np.average(p, axis=0, weights=np.exp(-((p[:, 1] - y) / (0.01 * H)) ** 2) + 1e-12) for y in ys])
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
        out.append((ids, np.interp(-p[:, 1], -ys, run), mid, run))
    return out


def build(V, F, idx, w, names, parents, positions, hair, forward=1.0):
    """Add hair chains to a rig. Returns None for short hair, else a dict with the extended rig and chain ids."""
    V, F = np.asarray(V, float), np.asarray(F)
    # work on welded vertices: UV or cut duplicates must move together
    _, first, inv = np.unique(np.round(V, 6), axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    v, h = V[first], hair[first]
    n, H = len(v), np.ptp(V[:, 1])
    E = _edges(inv[F])
    E = E[E[:, 0] != E[:, 1]]
    head, neck = names.index('Head'), names.index('Neck')
    root_y, axis_x = positions[head, 1] + 0.02 * H, positions[head, 0]

    # locks that are pieces of their own keep out of everything below and get their own chains at the end
    locks = loose_locks(v, E, h, positions[head], root_y, H, forward)
    lock = np.zeros(n, bool)
    for ids, *_ in locks:
        lock[ids] = True
    h = h & ~lock

    # Where the sheet is thick the mask misses it. Such patches only touch hair, never the body: take them back.
    # Same for patches that hang on to the back by a few faces but stand well clear of it.
    bone_d = np.min([_to_segment(v, positions[p], positions[j])[0] for j, p in enumerate(parents) if p >= 0], 0)
    spine_z = np.interp(v[:, 1], *np.array([(positions[names.index(k), 1], positions[names.index(k), 2])
                                            for k in ('Hips', 'Spine', 'Chest', 'Neck')]).T)
    h = h | ((bone_d > 0.072 * H) & (forward * (v[:, 2] - spine_z) < -0.05 * H) & (v[:, 1] < root_y)
             & (v[:, 1] > positions[names.index('Spine'), 1]) & ~lock)
    be = E[~h[E[:, 0]] & ~h[E[:, 1]]]
    _, piece = connected_components(coo_matrix((np.ones(len(be)), (be[:, 0], be[:, 1])), shape=(n, n)), directed=False)
    size = np.bincount(piece[~h], minlength=piece.max() + 1)
    height = np.bincount(piece, v[:, 1]) / np.maximum(np.bincount(piece), 1)
    border = E[h[E[:, 0]] != h[E[:, 1]]]
    near_hair = np.zeros(len(size), bool)
    near_hair[piece[np.where(h[border[:, 0]], border[:, 1], border[:, 0])]] = True
    lost = near_hair & (size < 0.05 * n) & (height < root_y) & (height > positions[names.index('Hips'), 1])
    lost[size.argmax()] = False
    lost[np.unique(piece[lock])] = False
    h = h | (lost[piece] & ~h)

    # The lower face is thin enough to look like hair. It belongs to the head, and so do the locks resting on it:
    # in front, hair only starts to swing below the chin. The throat is not hair at all.
    z = forward * (v[:, 2] - positions[neck, 2])
    ahead = z > 0.02 * H
    chin = _chin_height(v, axis_x, positions[neck, 1], root_y, H, forward)
    face = ahead & (v[:, 1] >= chin) & (v[:, 1] < root_y)
    if chin < root_y:
        h = h & ~(ahead & (v[:, 1] < chin) & (np.abs(v[:, 0] - axis_x) < 0.03 * H))

    # distance along the hair, measured from where it leaves the skull
    he = E[h[E[:, 0]] & h[E[:, 1]]]
    length = np.linalg.norm(v[he[:, 0]] - v[he[:, 1]], axis=1) + 1e-9
    graph = coo_matrix((np.r_[length, length], (np.r_[he[:, 0], he[:, 1]], np.r_[he[:, 1], he[:, 0]])),
                       shape=(n, n)).tocsr()
    roots = np.nonzero(h & ((v[:, 1] >= root_y) | face))[0]
    if not len(roots):
        return None
    s = dijkstra(graph, indices=roots, min_only=True)
    hang = h & np.isfinite(s) & (s > 0) & (v[:, 1] < root_y) & ~face
    if hang.sum() < 40 or np.percentile(s[hang], 95) < 0.08 * H:
        return None

    front = hang & ahead
    back = hang & ~front
    # lateral coordinate relative to the local width of the back hair, so columns fan out with it
    u = np.zeros(n)
    bands = np.linspace(0, s[hang].max(), 9)
    mid = 0.5 * (bands[1:] + bands[:-1])
    half = [np.percentile(np.abs(v[b, 0] - axis_x), 95) if (b := back & (s >= lo) & (s <= hi)).sum() > 8 else np.nan
            for lo, hi in zip(bands[:-1], bands[1:])]
    half = np.array(half)
    ok = np.isfinite(half)
    if ok.any():
        u = (v[:, 0] - axis_x) / np.maximum(np.interp(s.clip(0, mid[-1]), mid[ok], half[ok]), 0.02 * H)
    u = u.clip(-1, 1)

    groups = []  # (label, per-vertex column weight)
    cols = np.array(BACK_COLUMNS)
    spacing = cols[1] - cols[0]
    for k, c in enumerate(cols):
        cw = np.clip(1 - np.abs(np.clip(u, cols[0], cols[-1]) - c) / spacing, 0, 1) * back
        groups.append((f'Back{k + 1}', cw))
    for label, side in (('FrontL', 1), ('FrontR', -1)):
        groups.append((label, 1.0 * (front & (forward * side * (v[:, 0] - axis_x) > 0))))

    names, parents, pos = list(names), [int(p) for p in parents], [np.asarray(p, float) for p in positions]
    chains, W = [], np.zeros((n, len(names) + len(groups) * (BONES + 1)))
    base = np.zeros((n, len(names)))
    np.add.at(base, (np.arange(n)[:, None], idx[first]), w[first])
    for label, cw in groups:
        own = cw > 0.35
        short = own.sum() < 12 or np.percentile(s[own], 95) < 0.06 * H
        if not short and label.startswith('Front'):  # a lock lying on the shoulder is long, but does not hang
            short = np.subtract(*np.percentile(v[own, 1], [95, 5])) < 0.06 * H
        if short:
            W[:, head] += cw
            if label.startswith('Front'):  # too short to swing: no cut, it follows head and chest like skin
                hang = hang & ~(cw > 0)
            continue
        L = np.percentile(s[own], 97) / BONES
        ids = []
        for j in range(BONES + 1):
            near = np.where(own, np.exp(-(np.where(own, s, 0) - j * L) ** 2 / (0.35 * L) ** 2), 0) * cw
            names.append(f'Hair_{label}_{j + 1}' if j < BONES else f'Hair_{label}_end')
            parents.append(head if j == 0 else ids[-1])
            pos.append((near[:, None] * v).sum(0) / near.sum())
            ids.append(len(names) - 1)
        chains.append(ids)
        c = np.clip(np.where(cw > 0, s, 0) / L - 0.5, -1, BONES - 1)  # bone centres sit half-way between joints
        lo = np.floor(c).astype(int)
        for lev, part in ((lo, 1 - (c - lo)), (np.minimum(lo + 1, BONES - 1), c - lo)):
            j = np.where(lev < 0, head, np.array(ids)[np.maximum(lev, 0)])
            W[np.arange(n), j] += cw * part
    if not chains:
        return None
    for ids, along, mid, run in locks:
        x0 = forward * (mid[-1, 0] - axis_x)
        label = f"Front{'L' if x0 > 0 else 'R'}Lock"
        if any(q.startswith(f'Hair_{label}_') for q in names):
            label += str(len(names))
        # above the chin the lock is held by the head
        start = min(np.interp(-(min(chin, root_y) + 0.01 * H), -mid[:, 1], run), 0.5 * run[-1])
        L = (run[-1] - start) / BONES
        own = []
        for j in range(BONES + 1):
            names.append(f'Hair_{label}_{j + 1}' if j < BONES else f'Hair_{label}_end')
            parents.append(head if j == 0 else own[-1])
            pos.append(np.array([np.interp(start + j * L, run, mid[:, a]) for a in range(3)]))
            own.append(len(names) - 1)
        chains.append(own)
        W = np.pad(W, ((0, 0), (0, max(0, len(names) - W.shape[1]))))
        c = np.clip((along - start) / L - 0.5, -1, BONES - 1)
        lo = np.floor(c).astype(int)
        W[ids] = 0
        for lev, part in ((lo, 1 - (c - lo)), (np.minimum(lo + 1, BONES - 1), c - lo)):
            W[ids, np.where(lev < 0, head, np.array(own)[np.maximum(lev, 0)])] += part
    W = W[:, :len(names)]
    if chin < root_y:  # hold the jaw to the head, fading out towards the neck
        rigid = (_smoothstep((z - 0.02 * H) / (0.03 * H)) * _smoothstep((v[:, 1] - chin) / (0.01 * H) + 1)
                 * ~hang)[:, None]
        base *= 1 - rigid
        base[:, head] += rigid[:, 0]

    # A lock that ends on the shoulder can go from head to shoulder within one long edge: ease that over a few.
    free = ~hang & ~lock & ((v[:, 1] < chin) | (np.abs(v[:, 0] - axis_x) > 0.05 * H)) & (v[:, 1] < root_y)
    be = E[~hang[E[:, 0]] & ~hang[E[:, 1]]]
    near = coo_matrix((np.ones(2 * len(be)), (np.r_[be[:, 0], be[:, 1]], np.r_[be[:, 1], be[:, 0]])), shape=(n, n)).tocsr()
    count = np.maximum(np.asarray(near.sum(1)), 1)
    for _ in range(30):
        jump = np.abs(base[be[:, 0], head] - base[be[:, 1], head]) > 0.4
        spot = np.zeros(n)
        spot[be[jump].ravel()] = 1
        spot = free & (near @ spot + spot > 0)
        if not spot.any():
            break
        base[spot] = 0.5 * base[spot] + 0.5 * (near[spot] @ base) / count[spot]

    # Marching cubes welds hair to the back and shoulders. Open those contacts, or the sheet tears when it swings.
    tri = inv[F]
    keep = ~(hang[tri].any(1) & (~h[tri]).any(1))
    full = np.zeros_like(W)
    full[:, :base.shape[1]] = base
    full[hang] = W[hang]
    where = np.nonzero(hang)[0]
    full[where] = _move_as_one(v[where], full[where], H)
    # light diffusion inside the hair hides the front/back split
    deg = np.maximum(np.bincount(he.reshape(-1), minlength=n), 1)[:, None]
    A = coo_matrix((np.ones(2 * len(he)), (np.r_[he[:, 0], he[:, 1]], np.r_[he[:, 1], he[:, 0]])), shape=(n, n)).tocsr()
    rounds = int(np.clip((0.012 * H / np.median(length)) ** 2 * 4, 3, 40))
    for _ in range(rounds):
        full = np.where(hang[:, None], 0.5 * full + 0.5 * (A @ full) / deg, full)
    full[lock] = W[lock]
    hang = hang | lock
    order = np.argsort(-full, 1)[:, :5]
    top = np.take_along_axis(full, order, 1)
    soft = np.clip(top[:, :4] - top[:, 4:], 0, None)
    soft = np.where(soft.sum(1, keepdims=True) > 1e-6, soft, top[:, :4])
    soft /= soft.sum(1, keepdims=True)
    new_idx, new_w = order[:, :4].copy(), soft
    pos = np.array(pos)
    return {'names': names, 'parents': parents, 'positions': pos, 'joint_indices': new_idx[inv],
            'joint_weights': new_w[inv], 'faces': F[keep], 'cut_faces': int((~keep).sum()), 'chains': np.array(chains), 'forward': forward, 'hanging': hang[inv], 'hair': (hang | (h & (v[:, 1] < root_y) & ~ahead))[inv]}


# ----------------------------------------------------------------------------- motion

def _between(a, b):
    """Smallest rotations taking unit vectors a to b, (C,3) -> (C,3,3)."""
    c = np.einsum('ij,ij->i', a, b)
    x = np.cross(a, b)
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -x[:, 2], x[:, 1], x[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -x[:, 0], -x[:, 1], x[:, 0]
    return np.eye(3) + K + K @ K / np.maximum(1 + c, 1e-3)[:, None, None]


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


LOCK_SWING = (6, 11, 16, 20)  # degrees
CAPSULES = (('Hips', 'Spine', .075), ('Spine', 'Chest', .075), ('Chest', 'Neck', .07), ('Head', 'Head_end', .075))
# Pushed radially, a fast arm hooks the hair and drags it to the wrong side of the body: arms only push it backwards.
ARMS = (('L_UpperArm', 'L_LowerArm'), ('L_LowerArm', 'L_Hand'), ('R_UpperArm', 'R_LowerArm'), ('R_LowerArm', 'R_Hand'))


def _behind(p, a, b, back, r):
    """How far points ``p`` must move along ``back`` to lie behind the capsule a-b (negative: already clear)."""
    flat = lambda q: q - (q @ back)[..., None] * back
    d, c = _to_segment(flat(p), flat(a), flat(b))
    ab = flat(b) - flat(a)
    t = np.clip(((flat(p) - flat(a)) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    deep = (a @ back) + t * ((b - a) @ back)
    return np.where(d < r, deep + np.sqrt(np.maximum(r * r - d * d, 0)) - p @ back, -np.inf)


def simulate(rig, G, T, H, ground, fps=30, loop=False, substeps=4, stiffness=55.0, damping=5.0, gravity=5.0,
             max_swing=(14, 27, 40, 52), slack=0.15):
    """Swing the chains behind an animated body. ``G``/``T``: (frames, J, 3,3)/(frames, J, 3) world joint transforms.

    Returns local rotations (frames, chains, BONES, 3, 3). Gravity acts relative to the head, so the rest pose is an
    equilibrium: hair hangs as modelled when idle and falls the other way when the character is upside down.
    """
    names, pos, chains = rig['names'], rig['positions'], rig['chains']
    head = names.index('Head')
    rest = pos[chains] - pos[head]                      # (C, BONES+1, 3) in the head frame
    seg = np.linalg.norm(np.diff(rest, axis=1), axis=2)
    C, N = rest.shape[:2]
    soft = stiffness * np.linspace(1.6, 0.35, N - 1)[None, :, None]
    # short locks in front of the shoulders sway a little and slide over the chest, never into it
    short = np.array([names[c[0]].split('_')[1].startswith('Front') and 'Lock' in names[c[0]] for c in chains])
    swing = np.radians(np.where(short[:, None], LOCK_SWING, max_swing))
    cos_max, sin_max = np.cos(swing), np.sin(swing)
    soft = soft * np.where(short, 2.0, 1.0)[:, None, None]
    # neighbouring back chains carry one fused sheet: keep them about as far apart as they were modelled
    links = [(a, a + 1) for a in range(C - 1) if names[chains[a, 0]].startswith('Hair_Back')
             and names[chains[a + 1, 0]].startswith('Hair_Back')]
    la, lb = np.array(links, int).reshape(-1, 2).T
    gap = np.linalg.norm(rest[la, 1:] - rest[lb, 1:], axis=2)
    caps = []
    for a, b, r in CAPSULES:
        if a in names and b in names:
            ia, ib = names.index(a), names.index(b)
            d = _to_segment(pos[chains[:, 1:]], pos[ia], pos[ib])[0]
            caps.append((ia, ib, np.minimum(r * H, d)))  # never push hair that already rests on the body
    chest = names.index('Chest') if 'Chest' in names else head
    back0 = np.array([0, 0, -np.sign(rig.get('forward', 1.0))])
    arms = []
    for a, b in ARMS:
        if a in names and b in names:
            ia, ib = names.index(a), names.index(b)
            free = np.array([not names[c[0]].startswith('Hair_Front') for c in chains])[:, None]
            already = np.maximum(_behind(pos[chains[:, 1:]], pos[ia], pos[ib], back0, 0.05 * H), 0)
            arms.append((ia, ib, already, free))
    frames = len(G)
    seq = list(range(frames))
    if loop:
        seq = list(range(frames - 1)) * 2 + seq         # reach the periodic state first
    x = np.einsum('ab,cjb->cja', G[seq[0], head], rest) + T[seq[0], head]
    vel = np.zeros_like(x)
    dt = 1.0 / (fps * substeps)
    down = np.array([0, -1.0, 0]) * gravity * H
    out = []
    for q, f in enumerate(seq):
        p = seq[q - 1] if q else f
        for sub in range(substeps):
            t = (sub + 1) / substeps
            Rh = G[p, head] * (1 - t) + G[f, head] * t
            Uu, _, Vv = np.linalg.svd(Rh)
            Rh = Uu @ Vv
            Th = T[p] * (1 - t) + T[f] * t
            target = np.einsum('ab,cjb->cja', Rh, rest) + Th[head]
            old = x.copy()
            force = soft * (target[:, 1:] - x[:, 1:]) + down - Rh @ down
            vel[:, 1:] = (vel[:, 1:] + dt * force) * np.exp(-damping * dt)
            x[:, 1:] += dt * vel[:, 1:]
            x[:, 0] = target[:, 0]
            Rc = G[p, chest] * (1 - t) + G[f, chest] * t
            back = _unit(Rc @ back0)
            lying = np.einsum('ab,cjb->cja', Rc, pos[chains[short]] - pos[chest]) + Th[chest]
            for _ in range(3):
                if len(la):
                    e = x[lb, 1:] - x[la, 1:]
                    d = np.maximum(np.linalg.norm(e, axis=2), 1e-9)
                    fix = (0.5 * (d - np.clip(d, gap * (1 - 2 * slack), gap * (1 + slack))) / d)[..., None] * e
                    np.add.at(x[:, 1:], la, fix)
                    np.add.at(x[:, 1:], lb, -fix)
                for ia, ib, r in caps:
                    d, c = _to_segment(x[:, 1:], Th[ia], Th[ib])
                    push = np.clip(r - d, 0, None)[..., None]
                    x[:, 1:] += push * (x[:, 1:] - c) / np.maximum(d, 1e-6)[..., None]
                if short.any():
                    sunk = np.clip((x[short][:, 1:] - lying[:, 1:]) @ back, 0, None)
                    x[short, 1:] -= sunk[..., None] * back
                if arms:
                    for ia, ib, already, free in arms:
                        need = np.clip(_behind(x[:, 1:], Th[ia], Th[ib], back, 0.05 * H) - already, 0, 0.12 * H) * free
                        x[:, 1:] += need[..., None] * back
                low = rig['clearance']
                x[:, 1:, 1] = np.maximum(x[:, 1:, 1], ground + low)
                for j in range(1, N):                   # root to tip: exact lengths
                    t = _unit(target[:, j] - target[:, j - 1])
                    dr = _unit(x[:, j] - x[:, j - 1])
                    cos = np.einsum('ij,ij->i', dr, t)[:, None]
                    side = _unit(dr - cos * t)          # stay inside a cone around the modelled direction
                    cm, sm = cos_max[:, j - 1, None], sin_max[:, j - 1, None]
                    dr = np.where(cos < cm, cm * t + sm * side, dr)
                    # hair lying on the floor bends more than hair in the air: raise the direction, keep the length
                    lift = np.clip((ground + low[:, j - 1] - x[:, j - 1, 1]) / seg[:, j - 1], -1, 1)
                    flat = dr[:, 1] < lift
                    if flat.any():
                        along = dr.copy()
                        along[:, 1] = 0
                        weak = np.linalg.norm(along, axis=1) < 1e-3
                        along[weak] = [0, 0, -1.0]
                        bent = _unit(along) * np.sqrt(1 - lift ** 2)[:, None]
                        bent[:, 1] = lift
                        dr = np.where(flat[:, None], bent, dr)
                    x[:, j] = x[:, j - 1] + dr * seg[:, j - 1, None]
            vel = (x - old) / dt
            sp = np.linalg.norm(vel, axis=2, keepdims=True)
            vel *= np.minimum(1, 8 * H / np.maximum(sp, 1e-9))
        out.append(x.copy())
    X = np.array(out[-frames:])
    if loop:                                            # close the last trace of a gap evenly over the cycle
        X += np.linspace(0, 1, frames)[:, None, None, None] * (X[0] - X[-1])
    L = np.zeros((frames, C, N - 1, 3, 3))
    for f in range(frames):
        parent = np.tile(G[f, head], (C, 1, 1))
        for j in range(N - 1):
            carried = np.einsum('cab,cb->ca', parent, _unit(rest[:, j + 1] - rest[:, j]))
            world = _between(carried, _unit(X[f, :, j + 1] - X[f, :, j])) @ parent
            L[f, :, j] = np.swapaxes(parent, 1, 2) @ world
            parent = world
    return L


def _to_segment(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    c = a + t[..., None] * ab
    return np.linalg.norm(p - c, axis=-1), c


def clearance(rig, V):
    """How far hair geometry reaches around each chain particle: kept above the floor."""
    out = np.zeros(rig['chains'][:, 1:].shape)
    for c, ids in enumerate(rig['chains']):
        for j in range(1, len(ids)):
            ww = (rig['joint_weights'] * (rig['joint_indices'] == ids[j - 1])).sum(1)
            sel = ww > 0.5
            if sel.any():
                out[c, j - 1] = np.percentile(_to_segment(V[sel], rig['positions'][ids[j - 1]],
                                                          rig['positions'][ids[j]])[0], 90)
    return out
