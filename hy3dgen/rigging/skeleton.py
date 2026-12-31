# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

"""Skeleton templates fitted to a mesh (Y-up, as produced by Hunyuan3D)."""

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

UP = 1  # Hunyuan3D meshes are Y-up


@dataclass
class Skeleton:
    names: List[str]
    parents: List[int]  # parent index, -1 for the root; parents[j] < j
    positions: np.ndarray  # (J, 3) rest-pose world positions
    is_end: List[bool]  # end markers (leaf tips): carry no skin influence
    segments: List[Tuple[int, int]]  # (weighted joint, segment end joint): bone volumes used for skinning
    rig_type: str = 'custom'
    meta: dict = field(default_factory=dict)

    @property
    def num_joints(self):
        return len(self.names)

    def index(self, name):
        return self.names.index(name)

    def children(self, j):
        return [i for i, p in enumerate(self.parents) if p == j]

    def subtree(self, j):
        out, stack = [], [j]
        while stack:
            k = stack.pop()
            out.append(k)
            stack.extend(self.children(k))
        return out

    def local_offsets(self):
        off = self.positions.copy()
        for j, p in enumerate(self.parents):
            if p >= 0:
                off[j] = self.positions[j] - self.positions[p]
        return off

    def to_dict(self):
        return {
            'rig_type': self.rig_type,
            'joints': [{'name': n, 'parent': (self.names[p] if p >= 0 else None),
                        'position': [round(float(x), 6) for x in pos], 'end': bool(e)}
                       for n, p, pos, e in zip(self.names, self.parents, self.positions, self.is_end)],
        }


# ----------------------------------------------------------------------------- helpers

def _slab(points, axis, value, half):
    return points[np.abs(points[:, axis] - value) < half]


def _intervals(values, lo, hi, bin_size):
    """Occupied 1D intervals of ``values`` (connected runs of non-empty bins)."""
    nb = max(1, int(np.ceil((hi - lo) / bin_size)))
    hist, edges = np.histogram(values, bins=nb, range=(lo, hi))
    occ = hist > 0
    runs, start = [], None
    for i, o in enumerate(occ):
        if o and start is None:
            start = i
        if (not o) and start is not None:
            runs.append((edges[start], edges[i]))
            start = None
    if start is not None:
        runs.append((edges[start], edges[-1]))
    return runs


def _recentre_on_line(points, p, u, along_half, radius):
    """Move ``p`` to the centroid of the limb cross-section around it (perpendicular to ``u``)."""
    d = points - p
    t = d @ u
    perp = d - t[:, None] * u
    sel = (np.abs(t) < along_half) & (np.linalg.norm(perp, axis=1) < radius)
    if sel.sum() < 8:
        return p
    c = points[sel].mean(0)
    off = c - p
    return p + off - (off @ u) * u


# ----------------------------------------------------------------------------- humanoid

HUMANOID_JOINTS = [
    # name, parent, end
    ('Hips', None, False),
    ('Spine', 'Hips', False),
    ('Chest', 'Spine', False),
    ('Neck', 'Chest', False),
    ('Head', 'Neck', False),
    ('Head_end', 'Head', True),
    ('L_Shoulder', 'Chest', False),
    ('L_UpperArm', 'L_Shoulder', False),
    ('L_LowerArm', 'L_UpperArm', False),
    ('L_Hand', 'L_LowerArm', False),
    ('L_Hand_end', 'L_Hand', True),
    ('R_Shoulder', 'Chest', False),
    ('R_UpperArm', 'R_Shoulder', False),
    ('R_LowerArm', 'R_UpperArm', False),
    ('R_Hand', 'R_LowerArm', False),
    ('R_Hand_end', 'R_Hand', True),
    ('L_UpperLeg', 'Hips', False),
    ('L_LowerLeg', 'L_UpperLeg', False),
    ('L_Foot', 'L_LowerLeg', False),
    ('L_Toe_end', 'L_Foot', True),
    ('R_UpperLeg', 'Hips', False),
    ('R_LowerLeg', 'R_UpperLeg', False),
    ('R_Foot', 'R_LowerLeg', False),
    ('R_Toe_end', 'R_Foot', True),
]

HUMANOID_SEGMENTS = [
    ('Hips', 'Spine'), ('Spine', 'Chest'), ('Chest', 'Neck'), ('Neck', 'Head'), ('Head', 'Head_end'),
    ('L_Shoulder', 'L_UpperArm'), ('L_UpperArm', 'L_LowerArm'), ('L_LowerArm', 'L_Hand'), ('L_Hand', 'L_Hand_end'),
    ('R_Shoulder', 'R_UpperArm'), ('R_UpperArm', 'R_LowerArm'), ('R_LowerArm', 'R_Hand'), ('R_Hand', 'R_Hand_end'),
    ('L_UpperLeg', 'L_LowerLeg'), ('L_LowerLeg', 'L_Foot'), ('L_Foot', 'L_Toe_end'),
    ('R_UpperLeg', 'R_LowerLeg'), ('R_LowerLeg', 'R_Foot'), ('R_Foot', 'R_Toe_end'),
]

FINGER_SPECS = [
    # (name, base_frac_along_hand, spread_frac, tip_frac_along_hand)
    # spread_frac: +1 = thumb (forward), -1 = pinky (back)
    ('Thumb',  0.14,  0.88, 0.60),
    ('Index',  0.46,  0.54, 0.96),
    ('Middle', 0.49,  0.12, 1.00),
    ('Ring',   0.47, -0.30, 0.93),
    ('Pinky',  0.44, -0.72, 0.78),
]

HUMANOID_FINGER_JOINTS = []
HUMANOID_FINGER_SEGMENTS = []
for _side in ('L', 'R'):
    for _fname, _, _, _ in FINGER_SPECS:
        _j1 = f'{_side}_{_fname}_1'
        _j2 = f'{_side}_{_fname}_2'
        _je = f'{_side}_{_fname}_end'
        HUMANOID_FINGER_JOINTS.extend([
            (_j1, f'{_side}_Hand', False),
            (_j2, _j1, False),
            (_je, _j2, True),
        ])
        HUMANOID_FINGER_SEGMENTS.extend([
            (_j1, _j2),
            (_j2, _je),
        ])

MIRROR_PAIRS = [(a, 'R_' + a[2:]) for a, _, _ in (HUMANOID_JOINTS + HUMANOID_FINGER_JOINTS) if a.startswith('L_')]


def _trace_hanging_arm(V, sgn, lat, dep, c_lat, half_w, sh, y_stop, H, bin_size):
    """Follow a hanging arm down from the shoulder through horizontal slices.

    In every slice the arm is the outermost lateral run on its side; its centre is a point on the arm's
    centreline. Tracing stops when the run jumps sideways (we reached the leg below the hand) or vanishes.
    Returns the centreline (M,3) or None when this is not a hanging arm.
    """
    pts = []
    prev = None
    y = sh[UP] - 0.06 * H
    while y > y_stop:
        s = _slab(V, UP, y, 0.5 * bin_size)
        side = s[sgn * (s[:, lat] - c_lat) > 0.5 * half_w]
        if len(side) < 6:
            break
        runs = _intervals(side[:, lat], side[:, lat].min(), side[:, lat].max() + 1e-9, bin_size)
        if not runs:
            break
        # the arm is the run nearest the previous centreline point (starting at the shoulder) that is not
        # the torso; picking the outermost run instead would follow hair or props hanging beside the arm
        ref_lat = prev[lat] if prev is not None else sh[lat]
        runs = [r for r in runs if not (r[0] - bin_size <= c_lat <= r[1] + bin_size)]
        if not runs:
            break
        a, b = min(runs, key=lambda r: abs(0.5 * (r[0] + r[1]) - ref_lat))
        if (b - a) > 0.22 * H:
            break  # the arm run is the whole body (arms raised / T-pose): not a hanging arm
        c = 0.5 * (a + b)
        if prev is not None and abs(c - prev[lat]) > 0.05 * H:
            break
        run_pts = side[(side[:, lat] >= a) & (side[:, lat] <= b)]
        ref = prev[dep] if prev is not None else sh[dep]
        druns = _intervals(run_pts[:, dep], run_pts[:, dep].min(), run_pts[:, dep].max() + 1e-9, bin_size)
        da, db = min(druns, key=lambda r: 0.0 if r[0] <= ref <= r[1] else min(abs(r[0] - ref), abs(r[1] - ref)))
        p = np.zeros(3)
        p[lat], p[UP], p[dep] = c, y, 0.5 * (da + db)
        pts.append(p)
        prev = p
        y -= bin_size
    if len(pts) < 10:
        return None
    line = np.stack(pts)
    # the lowest slices only clip the fingertips; extend to the bottom of the last run
    return line


def _surface_samples(V, F, count=300_000):
    """Evenly spread surface points: vertices are sparse on large quads and would leave holes in a slice."""
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cum = np.cumsum(np.linalg.norm(n, axis=1))
    rng = np.random.default_rng(0)
    pick = np.searchsorted(cum, (np.arange(count) + rng.random(count)) / count * cum[-1]).clip(0, len(F) - 1)
    a, b = np.sqrt(rng.random(count)), rng.random(count)
    t = tri[pick]
    return (1 - a)[:, None] * t[:, 0] + (a * (1 - b))[:, None] * t[:, 1] + (a * b)[:, None] * t[:, 2]


def _sections(S, lat, dep, y, H):
    """Separate cross-sections at height y: list of (lat min, lat max, dep min, dep max)."""
    from scipy.ndimage import label
    s = _slab(S, UP, y, 0.004 * H)
    if len(s) < 6:
        return []
    cell = 0.009 * H
    q = np.floor((s[:, [lat, dep]] - s[:, [lat, dep]].min(0)) / cell).astype(int)
    grid = np.zeros(q.max(0) + 1, bool)
    grid[q[:, 0], q[:, 1]] = True
    ids = label(grid, np.ones((3, 3)))[0][q[:, 0], q[:, 1]]
    return [(*(f(s[ids == i, a]) for a in (lat, dep) for f in (np.min, np.max)),) for i in range(1, ids.max() + 1)]


def _trace_arm_sections(S, sgn, lat, dep, c_lat, half_w, d_ref, sh, crotch, y_stop, H, step):
    """Follow a hanging arm from the wrist, where nothing touches it, up and down through its sections.

    Above the height where it meets the chest or the hair it continues in the direction it had below.
    Returns (centreline from the shoulder down, shoulder) or None.
    """
    centre = lambda r: np.array([0.5 * (r[0] + r[1]), 0.5 * (r[2] + r[3])])
    size = lambda r: max(r[1] - r[0], r[3] - r[2])

    def walk(y, r, way):
        out = []
        while y_stop < y + way * step < sh[UP]:
            y += way * step
            near = [q for q in _sections(S, lat, dep, y, H) if np.abs(centre(q) - centre(r)).max() < 0.025 * H]
            if not near:
                break
            q = min(near, key=lambda q: np.linalg.norm(centre(q) - centre(r)))
            if way > 0 and size(q) > 1.35 * size(r) + 0.004 * H:
                break  # it has met another body part
            out.append((y, q))
            r = q
        return out

    for lift in (0.06, 0.10, 0.15, 0.03):
        y = crotch + lift * H
        own = [r for r in _sections(S, lat, dep, y, H) if 0.018 * H < size(r) < 0.14 * H
               and sgn * (centre(r)[0] - c_lat) > 0.6 * half_w and abs(centre(r)[1] - d_ref) < 0.16 * H]
        if not own:
            continue
        r = max(own, key=size)
        up, down = walk(y, r, 1), walk(y, r, -1)
        found = up[::-1] + [(y, r)] + down
        if len(up) < 8 or len(found) < 16:
            continue
        line = np.zeros((len(found), 3))
        line[:, UP] = [f[0] for f in found]
        line[:, [lat, dep]] = [centre(f[1]) for f in found]
        a, b = line[1], line[min(16, len(line) - 1)]  # the last section before the contact is often swollen
        slope = (a - b) / (a[UP] - b[UP])
        slope[dep] = 0.0
        rest = np.arange(a[UP] + step, sh[UP] - 0.03 * H, step)[::-1]
        top = a + slope * (rest - a[UP])[:, None]
        new = a + slope * (sh[UP] - a[UP])
        joint = sh.copy()
        joint[dep] = new[dep]
        joint[lat] = np.clip(new[lat], *sorted((sh[lat], a[lat])))
        return np.vstack([top, line[1:]]), joint
    return None


def _straighten_fused_top(line, sh, lat, dep, H):
    """Repair the part of a traced arm that is fused to the torso.

    There a slice shows arm and chest as one run, so its middle jumps towards the chest. Walk up from the
    clean forearm; from the first jump on, continue in the direction of the clean arm below it.
    Returns (line, shoulder); both are unchanged when the trace has no jump.
    """
    line, n = line.copy(), len(line)
    for i in range(n - 11, -1, -1):  # needs 10 clean slices below
        if max(abs(line[i, lat] - line[i + 1, lat]), abs(line[i, dep] - line[i + 1, dep])) <= 0.015 * H:
            continue
        a, b = line[i + 1], line[i + 10]
        slope = (a - b) / (a[UP] - b[UP])  # change per unit of height
        slope[dep] = 0.0  # a short forearm trend overshoots in depth
        for k in range(i + 1):
            line[k] = a + slope * (line[k, UP] - a[UP])
        new = a + slope * (sh[UP] - a[UP])
        sh = sh.copy()
        sh[dep] = new[dep]
        # never further in than the torso estimate, never further out than the arm itself
        lo, hi = sorted((sh[lat], line[0, lat]))
        sh[lat] = np.clip(new[lat], lo, hi)
        break
    return line, sh


def count_fingers(skeleton, V, F):
    """How many separate pieces each hand falls into beyond the palm (left, right)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    H = float(skeleton.meta['height'])
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    out = []
    for side in 'LR':
        wr, tip = (skeleton.positions[skeleton.index(f'{side}_{n}')] for n in ('Hand', 'Hand_end'))
        length = max(np.linalg.norm(tip - wr), 1e-9)
        t = (V - wr) @ (tip - wr) / length
        side_d = np.linalg.norm(V - wr - t[:, None] * (tip - wr) / length, axis=1)
        best = 0
        for level in np.linspace(0.1, 0.9, 17) * length:
            m = (t > level) & (t < 1.6 * length) & (side_d < 0.07 * H)
            k = e[m[e].all(1)]
            lab = connected_components(coo_matrix((np.ones(len(k)), k.T), (len(V), len(V))), directed=False)[1]
            best = max(best, int((np.bincount(lab[m]) >= 6).sum()) if m.any() else 0)
        out.append(best)
    return tuple(out)


def add_mitten_fingers(skeleton, V, F):
    """Two joints for the thumb and two for the fused fingers, for hands whose fingers are one lump.

    The hand is cut across at rising distance from the wrist; where it falls into two pieces, the shorter
    one is the thumb. Where the rest falls into four pieces further out, on both hands, every finger gets its
    own two joints. Returns the extended skeleton, or None when a hand has no separate thumb.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from trimesh.remesh import subdivide
    V, H = np.asarray(V, float), float(skeleton.meta['height'])
    # only the shape should count, not how finely it happens to be meshed
    mid = np.array([0.5 * (skeleton.positions[skeleton.index(f'{s}_Hand')]
                           + skeleton.positions[skeleton.index(f'{s}_Hand_end')]) for s in 'LR'])
    F = np.asarray(F)[(np.linalg.norm(V[F].mean(1)[:, None] - mid, axis=2) < 0.12 * H).any(1)]
    if not len(F):
        return None
    for _ in range(4):
        if np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1).mean() < 0.002 * H:
            break
        V, F = subdivide(V, F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    new, single = {}, {}

    def joints_of(p, level, t):
        low = p[t[p] < level + 0.35 * (t[p].max() - level)]
        top = p[t[p] > t[p].max() - 0.15 * (t[p].max() - level)]
        if len(low) < 3 or not len(top):
            return None  # too coarse to tell
        a, b = 0.5 * (V[low].min(0) + V[low].max(0)), V[top].mean(0)
        root = a + (a - b) * 0.15
        return root, 0.5 * (root + b), b

    for side in 'LR':
        wr, tip = (skeleton.positions[skeleton.index(f'{side}_{n}')] for n in ('Hand', 'Hand_end'))
        length = np.linalg.norm(tip - wr)
        u = (tip - wr) / max(length, 1e-9)
        t = (V - wr) @ u
        # from a little above the wrist: a thumb can part from the palm right at the joint
        hand = ((t > -0.35 * length) & (t < 1.6 * length)
                & (np.linalg.norm(V - wr - t[:, None] * u, axis=1) < 0.07 * H))
        found = None
        # a hand hanging next to the leg: keep what is connected to the wrist, or the thigh passes for a thumb
        k = e[hand[e].all(1)]
        lab = connected_components(coo_matrix((np.ones(len(k)), k.T), (len(V), len(V))), directed=False)[1]
        if not hand.any():
            return None
        at_wrist = np.nonzero(hand)[0]
        at_wrist = at_wrist[np.argsort(np.linalg.norm(V[at_wrist] - wr, axis=1))[:30]]
        hand &= lab == np.bincount(lab[at_wrist]).argmax()
        hand &= t > 0
        for level in np.linspace(0.05, 0.9, 35) * length:
            m = hand & (t > level)
            k = e[m[e].all(1)]
            lab = connected_components(coo_matrix((np.ones(len(k)), k.T), (len(V), len(V))), directed=False)[1]
            size = np.bincount(lab[m]) if m.any() else np.zeros(1)
            order = np.argsort(-size)
            wrist_side = order[:2][size[order[:2]] >= 6]
            if len(wrist_side) == 2:
                parts = [np.nonzero(m & (lab == c))[0] for c in wrist_side]
                # the rim of a cuff ends right below the wrist, a thumb reaches well along the hand
                if (min(np.ptp(t[p]) for p in parts) > 0.009 * H and min(map(len, parts)) > 0.06 * m.sum()
                        and min(t[p].max() for p in parts) > 0.28 * length):
                    found = level, sorted(parts, key=lambda p: t[p].max())
                    break
        if found is None:
            return None
        level, parts = found
        for name, p in zip(('Thumb', 'Middle'), parts):
            got = joints_of(p, level, t)
            if got is None:
                return None
            new[f'{side}_{name}'] = got
        rest = np.zeros(len(V), bool)
        rest[parts[1]] = True
        for cut in np.linspace(level, t[parts[1]].max(), 40)[1:-3]:
            m = rest & (t > cut)
            k = e[m[e].all(1)]
            lab = connected_components(coo_matrix((np.ones(len(k)), k.T), (len(V), len(V))), directed=False)[1]
            size = np.bincount(lab[m], minlength=1)
            four = [np.nonzero(m & (lab == c))[0] for c in np.nonzero(size >= 6)[0]]
            four = [p for p in four if np.ptp(t[p]) > 0.012 * H]
            if len(four) == 4:
                chains = [joints_of(p, cut, t) for p in four]
                if all(c is not None for c in chains):
                    chains.sort(key=lambda c: np.linalg.norm(c[0] - new[f'{side}_Thumb'][0]))
                    # fingers part well below the knuckles: the free end is a bit over half the length of a finger
                    chains = [(a + 0.55 * (a - b), a + 0.1 * (b - a), b) for a, _, b in chains]
                    single[side] = {f'{side}_{n}': c for n, c in zip(('Index', 'Middle', 'Ring', 'Pinky'), chains)}
                break
    separate = len(single) == 2
    if separate:
        for side in 'LR':
            new.update(single[side])
    names, parents, ends = list(skeleton.names), list(skeleton.parents), list(skeleton.is_end)
    pos, segs = list(skeleton.positions), list(skeleton.segments)
    palms = [names.index(f'{side}_Hand') for side in 'LR']
    segs = [sg for sg in segs if sg[0] not in palms]  # the palm bone ends where the fingers begin
    for name, points in new.items():
        up = names.index(name[:2] + 'Hand')
        segs.append((up, len(names)))
        for part, p in zip(('1', '2', 'end'), points):
            names.append(f'{name}_{part}')
            parents.append(up)
            ends.append(part == 'end')
            pos.append(p)
            if part != '1':
                segs.append((up, len(names) - 1))
            up = len(names) - 1
    return Skeleton(names, parents, np.array(pos), ends, segs, rig_type=skeleton.rig_type,
                    meta={**skeleton.meta, 'mitten': not separate, 'include_fingers': separate})


def _along(polyline, frac):
    seg = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    t = frac * cum[-1]
    i = int(np.clip(np.searchsorted(cum, t) - 1, 0, len(seg) - 1))
    w = (t - cum[i]) / max(seg[i], 1e-12)
    return polyline[i] + w * (polyline[i + 1] - polyline[i])


def _knee_height(leg, y0, top, H, lat, dep, ankle):
    """Height of the knee: where the knee cap stands out most, close to the narrowest place of the leg.
    A straight tube shows neither and gets the usual proportion."""
    usual = y0 + 0.58 * (top - y0)
    ys = np.linspace(y0 + 0.44 * (top - y0), y0 + 0.76 * (top - y0), 33)
    width, front = np.full(len(ys), np.nan), np.full(len(ys), np.nan)
    foot = leg[(leg[:, UP] < ankle[UP])]
    ahead = np.sign(np.ptp(foot[:, dep]) and (np.percentile(foot[:, dep], 98) + np.percentile(foot[:, dep], 2)
                                              - 2 * ankle[dep])) if len(foot) else 0
    for k, y in enumerate(ys):
        s = leg[np.abs(leg[:, UP] - y) < 0.008 * H]
        if len(s) >= 12:
            width[k] = np.subtract(*np.percentile(s[:, lat], [97, 3]))
            front[k] = np.percentile(ahead * s[:, dep], 97)
    if np.isnan(width).any():
        return usual
    k = int(width.argmin())
    if not 2 <= k <= len(ys) - 3 or min(width[:k].max(), width[k + 1:].max()) < 1.05 * width[k]:
        return usual
    smooth = lambda a: np.convolve(np.pad(a, 1, mode='edge'), [0.25, 0.5, 0.25], 'valid')
    bulge = front - np.interp(ys, ys[[0, -1]], front[[0, -1]])  # against the line from shin to thigh
    bulge = smooth(bulge)
    b = int(bulge.argmax())
    if ahead and bulge[b] > 0.004 * H and abs(ys[b] - ys[k]) < 0.05 * H:
        return float(ys[b])
    return float(ys[k])


def build_humanoid_skeleton(vertices: np.ndarray, include_fingers: bool = True, faces: np.ndarray = None) -> Skeleton:
    """Fit a humanoid skeleton (24 core joints, or 54 with 5-finger hands) to a standing character.

    The lateral axis is the horizontal axis with the larger upper-body extent
    (arm span), so the fit works whichever way the character faces.
    """
    V = np.asarray(vertices, dtype=np.float64)
    S = None
    if faces is not None and len(faces):  # every slice below then sees a closed outline
        S = _surface_samples(V, np.asarray(faces))
        V = np.concatenate([V, S])
    vmin, vmax = V.min(0), V.max(0)
    H = vmax[UP] - vmin[UP]
    y0, y1 = vmin[UP], vmax[UP]

    upper = V[V[:, UP] > y0 + 0.55 * H]
    ext = {a: np.percentile(upper[:, a], 99.5) - np.percentile(upper[:, a], 0.5) for a in (0, 2)}
    lat = 0 if ext[0] >= ext[2] else 2
    dep = 2 if lat == 0 else 0
    # body centre line from the lower body: hair, capes or held props can stretch the bounding box
    lower = V[V[:, UP] < y0 + 0.40 * H]
    # midpoint of the leg silhouette per height. A median over the vertices is wrong here: legs form two
    # clusters, so it jumps into whichever leg happens to have more vertices.
    mids = []
    for f in np.linspace(0.06, 0.32, 27):
        sl = _slab(V, UP, y0 + f * H, 0.008 * H)
        if len(sl) >= 10:
            mids.append(0.5 * (sl[:, lat].min() + sl[:, lat].max()))
    c_lat = float(np.median(mids)) if mids else 0.5 * (vmin[lat] + vmax[lat])
    d_ref = float(np.median(lower[:, dep])) if len(lower) > 100 else 0.5 * (vmin[dep] + vmax[dep])
    bin_size = 0.01 * H

    # --- crotch: highest height where the gap between the legs closes solidly (avoids knee touches)
    crotch = None
    seen_gap = False
    gap_closed_run = 0
    for f in np.linspace(0.04, 0.58, 55):
        y = y0 + f * H
        s = _slab(V, UP, y, 0.006 * H)
        if len(s) < 10:
            continue
        gap = not np.any(np.abs(s[:, lat] - c_lat) < 0.012 * H)
        if gap:
            seen_gap = True
            gap_closed_run = 0
        elif seen_gap and f >= 0.46:
            gap_closed_run += 1
            if gap_closed_run >= 2:
                crotch = y - 0.01 * H
                break
    legs_split = crotch is not None
    if crotch is None:
        crotch = y0 + 0.47 * H
    top = y1
    T = top - crotch  # crotch -> head top

    def torso_interval(y):
        s = _slab(V, UP, y, 0.006 * H)
        for a, b in _intervals(s[:, lat], vmin[lat], vmax[lat], bin_size):
            if a - bin_size <= c_lat <= b + bin_size:
                return a, b, s[(s[:, lat] >= a) & (s[:, lat] <= b)]
        return c_lat - 0.08 * H, c_lat + 0.08 * H, s

    def body_depth(s):
        # middle of the depth run closest to the legs (ignores hair hanging behind the back)
        if len(s) < 8:
            return d_ref
        runs = _intervals(s[:, dep], vmin[dep], vmax[dep], bin_size)
        if not runs:
            return d_ref
        a, b = min(runs, key=lambda r: 0.0 if r[0] <= d_ref <= r[1] else min(abs(r[0] - d_ref), abs(r[1] - d_ref)))
        return 0.5 * (a + b)

    def torso_point(y):
        a, b, s = torso_interval(y)
        core = s[np.abs(s[:, lat] - c_lat) < 0.5 * max(b - a, bin_size)]
        d = body_depth(core)
        p = np.zeros(3)
        p[lat], p[UP], p[dep] = c_lat, y, d
        return p

    hips = torso_point(crotch + 0.06 * T)
    neck = torso_point(crotch + 0.65 * T)
    head = torso_point(crotch + 0.72 * T)
    head_end = head.copy()
    head_end[UP] = top
    spine = torso_point(hips[UP] + (neck[UP] - hips[UP]) / 3)
    chest = torso_point(hips[UP] + 2 * (neck[UP] - hips[UP]) / 3)
    # neck/head sit slightly behind chest front (so they stay centered inside the throat/skull, never pulled sideways)
    neck_head_dep = float(np.median(core_dep)) if False else 0.5 * (chest[dep] + d_ref)
    # Better: use median depth of neck slab around the centerline (bounded so long back hair cannot pull it too far back)
    _ns = _slab(V, UP, neck[UP], 0.015 * H)
    _ns = _ns[np.abs(_ns[:, lat] - c_lat) < 0.05 * H]
    if len(_ns) >= 12:
        _z_lo, _z_hi = float(np.percentile(_ns[:, dep], 10)), float(np.percentile(_ns[:, dep], 90))
        _z_mid = float(np.clip(0.5 * (_z_lo + _z_hi), d_ref - 0.05 * H, chest[dep] - 0.01 * H))
        neck[dep] = head[dep] = _z_mid
    else:
        neck[dep] = head[dep] = neck_head_dep
    neck[lat] = head[lat] = chest[lat] = spine[lat] = hips[lat] = c_lat

    # torso half-width measured at the waist (arms are usually separated from the body there)
    wa, wb, _ = torso_interval(crotch + 0.30 * T)
    half_w = max(0.5 * (wb - wa), 0.06 * H)
    y_sh = crotch + 0.59 * T

    joints = {'Hips': hips, 'Spine': spine, 'Chest': chest, 'Neck': neck, 'Head': head, 'Head_end': head_end}
    meta = {'lateral_axis': int(lat), 'depth_axis': int(dep), 'legs_split': bool(legs_split),
            'height': float(H), 'crotch_y': float(crotch)}

    upper_body = V[V[:, UP] > crotch]
    # points that belong to the torso/hip outline at their own height; hanging hands are separated from
    # it by a gap, so excluding these keeps the fingertip search off the hips and thighs
    in_torso = np.zeros(len(upper_body), dtype=bool)
    hb = np.floor((upper_body[:, UP] - crotch) / bin_size).astype(np.int64)
    for b in np.unique(hb):
        sel = np.nonzero(hb == b)[0]
        for a0, b0 in _intervals(upper_body[sel, lat], vmin[lat], vmax[lat], bin_size):
            if a0 - bin_size <= c_lat <= b0 + bin_size:
                in_torso[sel] = (upper_body[sel, lat] >= a0) & (upper_body[sel, lat] <= b0)
                break
    shoulders, arm_cands = {}, {}
    for side, sgn in (('L', 1.0), ('R', -1.0)):
        sh = chest.copy()
        sh[UP] = y_sh
        sh[lat] = c_lat + sgn * 0.72 * half_w
        sh[dep] = chest[dep]
        shoulders[side] = sh
        # candidate fingertips: the extreme point in directions from straight out (T-pose) to straight
        # down (arms at the sides); hair or props reach far too, so the choice is made per pair below
        near_shoulder = upper_body[:, UP] > y_sh - 0.05 * H  # T-pose arms are joined to the torso there
        outside = sgn * (upper_body[:, lat] - c_lat) > 0.7 * half_w
        side_pts = upper_body[outside & (~in_torso | near_shoulder)]
        if len(side_pts) < 20:
            side_pts = upper_body
        cands = []
        for deg in range(30, -90, -10):
            th = np.radians(deg)
            u = np.zeros(3)
            u[lat], u[UP] = sgn * np.cos(th), np.sin(th)
            proj = (side_pts - sh) @ u
            tip = side_pts[proj >= np.percentile(proj, 99.7)].mean(0)
            cands.append(tip)
        arm_cands[side] = cands

    # choose the left/right pair that mirrors best and has a plausible arm length (~0.42 H)
    def mirror(p):
        q = p.copy()
        q[lat] = 2 * c_lat - q[lat]
        return q

    best, best_score = (0, 0), np.inf
    for i, tl in enumerate(arm_cands['L']):
        for k, tr in enumerate(arm_cands['R']):
            mis = np.linalg.norm(tl - mirror(tr)) / H
            dev = (abs(np.linalg.norm(tl - shoulders['L']) / H - 0.42) +
                   abs(np.linalg.norm(tr - shoulders['R']) / H - 0.42))
            score = mis + 0.5 * dev
            if score < best_score:
                best, best_score = (i, k), score
    meta['arm_pair_score'] = float(best_score)

    meta['arm_mode'] = {}
    traced = {}
    if S is not None:
        traced = {side: _trace_arm_sections(S, sgn, lat, dep, c_lat, half_w, d_ref, shoulders[side], crotch,
                                            y0 + 0.2 * H, H, bin_size) for side, sgn in (('L', 1.0), ('R', -1.0))}
    for side, ci, sgn in (('L', best[0], 1.0), ('R', best[1], -1.0)):
        sh, tip = shoulders[side], arm_cands[side][ci]
        clav = chest + 0.35 * (sh - chest)
        clav[UP] = y_sh - 0.01 * H
        good = traced.get(side)
        if good is not None and np.linalg.norm(good[0][-1] - sh) > 0.25 * H:
            line, sh = good
            clav[dep] = 0.65 * chest[dep] + 0.35 * sh[dep]
            poly = np.vstack([sh[None], line])
            joints.update({f'{side}_Shoulder': clav, f'{side}_UpperArm': sh, f'{side}_LowerArm': _along(poly, 0.37),
                           f'{side}_Hand': _along(poly, 0.78), f'{side}_Hand_end': poly[-1]})
            meta['arm_mode'][side] = 'sections'
            continue
        line = _trace_hanging_arm(V, sgn, lat, dep, c_lat, half_w, sh, y0 + 0.2 * H, H, bin_size)
        if line is not None and np.linalg.norm(line[-1] - sh) > 0.25 * H:
            # hanging arm: joints on the traced centreline (by arc length from the shoulder)
            line, sh = _straighten_fused_top(line, sh, lat, dep, H)
            clav[dep] = 0.65 * chest[dep] + 0.35 * sh[dep]
            poly = np.vstack([sh[None], line])
            el, wr, tip = _along(poly, 0.37), _along(poly, 0.78), poly[-1]
            meta['arm_mode'][side] = 'traced'
        else:
            d = tip - sh
            u = d / max(np.linalg.norm(d), 1e-8)
            arm_r = 0.08 * H
            el = _recentre_on_line(upper_body, sh + 0.36 * d, u, 0.012 * H, arm_r)
            wr = _recentre_on_line(upper_body, sh + 0.80 * d, u, 0.012 * H, arm_r * 0.8)
            meta['arm_mode'][side] = 'extreme_point'
        joints.update({f'{side}_Shoulder': clav, f'{side}_UpperArm': sh, f'{side}_LowerArm': el,
                       f'{side}_Hand': wr, f'{side}_Hand_end': tip})

    for side, sgn in (('L', 1.0), ('R', -1.0)):
        # --- leg: exclude hanging arms/hands by constraining lateral distance from body centre
        leg_pts = V[
            (V[:, UP] < crotch + 0.02 * H)
            & (sgn * (V[:, lat] - c_lat) > 0)
            & (np.abs(V[:, lat] - c_lat) < 0.145 * H)
        ]
        if len(leg_pts) < 40:
            leg_pts = V[(V[:, UP] < crotch + 0.02 * H) & (sgn * (V[:, lat] - c_lat) > 0)]
        if len(leg_pts) < 20:
            leg_pts = V[V[:, UP] < crotch]

        def leg_point(y, ref_lat=None, max_rad=0.12):
            s = _slab(leg_pts, UP, y, 0.014 * H)
            if ref_lat is not None:
                s = s[np.abs(s[:, lat] - ref_lat) < max_rad * H]
            p = np.zeros(3)
            p[UP] = y
            if len(s) >= 8:
                p[lat], p[dep] = np.median(s[:, lat]), np.median(s[:, dep])
            else:
                p[lat], p[dep] = c_lat + sgn * 0.5 * half_w, hips[dep]
            return p

        # Compute ankle first (well below hanging hands), then knee and hip aligned to leg axis
        ank = leg_point(y0 + 0.05 * H)
        ul = leg_point(crotch - 0.03 * H, ref_lat=ank[lat], max_rad=0.09)
        ul[UP] = crotch + 0.015 * H
        kn = leg_point(_knee_height(leg_pts, y0, ul[UP], H, lat, dep, ank), ref_lat=0.5 * (ul[lat] + ank[lat]), max_rad=0.09)
        foot = _slab(leg_pts, UP, y0 + 0.02 * H, 0.02 * H)
        foot = foot[np.abs(foot[:, lat] - ank[lat]) < 0.1 * H]
        toe = ank.copy()
        toe[UP] = y0 + 0.02 * H
        if len(foot) >= 8:
            fwd = np.percentile(foot[:, dep], 98) - ank[dep]
            bwd = ank[dep] - np.percentile(foot[:, dep], 2)
            toe[dep] = np.percentile(foot[:, dep], 98) if fwd >= bwd else np.percentile(foot[:, dep], 2)
            toe[lat] = np.median(foot[:, lat])
            meta['forward_sign'] = 1.0 if fwd >= bwd else -1.0
        else:
            toe[dep] += 0.06 * H
        joints.update({f'{side}_UpperLeg': ul, f'{side}_LowerLeg': kn, f'{side}_Foot': ank, f'{side}_Toe_end': toe})

    # both knees at one height, in the middle of the leg there (more vertices on one side must not pull them)
    kl, kr = joints['L_LowerLeg'], joints['R_LowerLeg']
    if abs(kl[UP] - kr[UP]) < 0.04 * H:
        for side, sgn in (('L', 1.0), ('R', -1.0)):
            kn = joints[f'{side}_LowerLeg']
            kn[UP] = 0.5 * (kl[UP] + kr[UP]) if side == 'L' else kl[UP]
            s = _slab(V[(sgn * (V[:, lat] - c_lat) > 0)], UP, kn[UP], 0.01 * H)
            s = s[np.abs(s[:, lat] - kn[lat]) < 0.09 * H]
            if len(s) >= 12:
                lo, hi = np.percentile(s, [2, 98], axis=0)
                kn[lat], kn[dep] = 0.5 * (lo[lat] + hi[lat]), 0.5 * (lo[dep] + hi[dep])

    joint_defs = list(HUMANOID_JOINTS)
    seg_defs = list(HUMANOID_SEGMENTS)

    if include_fingers:
        fwd_sgn = float(meta.get('forward_sign', 1.0))
        u_spread = np.zeros(3)
        u_spread[dep] = fwd_sgn
        for side, sgn in (('L', 1.0), ('R', -1.0)):
            wr = joints[f'{side}_Hand']
            tip = joints[f'{side}_Hand_end']
            hand_vec = tip - wr
            hand_len = float(np.linalg.norm(hand_vec))
            if hand_len < 0.03 * H:
                hand_len = 0.09 * H
                u_hand = np.zeros(3)
                u_hand[UP] = -1.0
            else:
                u_hand = hand_vec / hand_len
            # Estimate palm depth span from actual vertices around the hand
            hpts = V[
                (np.abs(V[:, lat] - wr[lat]) < 0.065 * H)
                & (V[:, UP] <= wr[UP] + 0.015 * H)
                & (V[:, UP] >= wr[UP] - max(hand_len * 1.15, 0.11 * H))
            ]
            if len(hpts) >= 24:
                d_lo = float(np.percentile(hpts[:, dep], 5))
                d_hi = float(np.percentile(hpts[:, dep], 95))
                palm_half_w = float(np.clip(0.42 * (d_hi - d_lo), 0.018 * H, 0.045 * H))
                palm_dep_c = 0.5 * (d_lo + d_hi)
            else:
                palm_half_w = 0.028 * H
                palm_dep_c = float(wr[dep])

            palm_origin = wr.copy()
            palm_origin[dep] = palm_dep_c
            # Lateral offset curves slightly outward as fingers extend along the arm
            for fname, base_f, sp_f, tip_f in FINGER_SPECS:
                p1 = palm_origin + (base_f * hand_len) * u_hand + (sp_f * palm_half_w) * u_spread
                pt = palm_origin + (tip_f * hand_len) * u_hand + (sp_f * palm_half_w * 0.92) * u_spread
                p2 = 0.52 * p1 + 0.48 * pt
                joints[f'{side}_{fname}_1'] = p1
                joints[f'{side}_{fname}_2'] = p2
                joints[f'{side}_{fname}_end'] = pt

        joint_defs.extend(HUMANOID_FINGER_JOINTS)
        seg_defs.extend(HUMANOID_FINGER_SEGMENTS)
        meta['include_fingers'] = True
    else:
        meta['include_fingers'] = False

    names = [n for n, _, _ in joint_defs]
    parents = [names.index(p) if p is not None else -1 for _, p, _ in joint_defs]
    ends = [e for _, _, e in joint_defs]
    pos = np.stack([joints[n] for n in names]).astype(np.float64)
    segs = [(names.index(a), names.index(b)) for a, b in seg_defs]
    return Skeleton(names, parents, pos, ends, segs, rig_type='humanoid', meta=meta)


# ----------------------------------------------------------------------------- chain

def build_chain_skeleton(vertices: np.ndarray, num_joints: int = 6) -> Skeleton:
    """A spine chain along the principal axis (tails, tentacles, props, simple creatures)."""
    V = np.asarray(vertices, dtype=np.float64)
    num_joints = int(max(2, num_joints))
    c = V.mean(0)
    _, _, vt = np.linalg.svd(V[::max(1, len(V) // 200000)] - c, full_matrices=False)
    axis = vt[0]
    if axis[UP] < 0 or (abs(axis[UP]) < 1e-6 and axis[np.argmax(np.abs(axis))] < 0):
        axis = -axis  # root at the low / negative end
    t = (V - c) @ axis
    lo, hi = np.percentile(t, 0.5), np.percentile(t, 99.5)
    ts = np.linspace(lo, hi, num_joints)
    span = (hi - lo) / max(num_joints - 1, 1)
    pos = []
    for tv in ts:
        sel = np.abs(t - tv) < 0.25 * span
        p = V[sel].mean(0) if sel.sum() >= 8 else c + tv * axis
        off = p - (c + tv * axis)
        pos.append(c + tv * axis + off - (off @ axis) * axis)
    names = [f'Chain_{i:02d}' for i in range(num_joints - 1)] + ['Chain_end']
    parents = [-1] + list(range(num_joints - 1))
    ends = [False] * (num_joints - 1) + [True]
    segs = [(i, i + 1) for i in range(num_joints - 1)]
    return Skeleton(names, parents, np.stack(pos), ends, segs, rig_type='chain',
                    meta={'axis': axis.tolist()})


SKELETON_BUILDERS = {
    'humanoid': build_humanoid_skeleton,
    'chain': build_chain_skeleton,
}
