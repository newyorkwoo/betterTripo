"""Built-in humanoid clips (run, jump, roll) solved against the actual skinned mesh.

Rotations are given per joint as (pitch, yaw, roll) degrees about the character's own axes:
x = character's left, y = up, z = forward. Rest joints have identity orientation, as in the exported GLB.
Root height comes from the posed vertices, so whatever is lowest (foot, hand or back) touches the ground.
"""
import numpy as np

FPS = 30


def _keys(phase, table):
    """Smooth (cosine-eased) interpolation of {phase: value} keys."""
    ks = sorted(table)
    vals = np.array([np.atleast_1d(table[k]).astype(float) for k in ks])
    i = int(np.clip(np.searchsorted(ks, phase, side='right') - 1, 0, len(ks) - 2))
    u = np.clip((phase - ks[i]) / (ks[i + 1] - ks[i]), 0, 1)
    return vals[i] + (vals[i + 1] - vals[i]) * (0.5 - 0.5 * np.cos(np.pi * u))


def _mirror(pose):
    """Copy L_ entries to R_ (pitch kept, yaw and roll mirrored)."""
    out = dict(pose)
    for k, (x, y, z) in pose.items():
        if k.startswith('L_'):
            out['R_' + k[2:]] = (x, -y, -z)
    return out


def run_pose(t):
    """Two steps per cycle; the knee folds on the forward swing and extends before contact."""
    pose = {'Hips': (6, 0, 0), 'Spine': (4, 6 * np.sin(2 * np.pi * t), 0), 'Chest': (3, 8 * np.sin(2 * np.pi * t), 0),
            'Neck': (-4, -6 * np.sin(2 * np.pi * t), 0), 'Head': (-5, -6 * np.sin(2 * np.pi * t), 0)}
    for side, off, s in (('L', 0.0, 1), ('R', 0.5, -1)):
        p = (t + off) % 1.0
        hip = _keys(p, {0: -38, .15: -18, .38: 28, .55: 4, .8: -68, 1: -38})[0]
        knee = _keys(p, {0: 18, .15: 34, .38: 14, .6: 105, .8: 88, 1: 18})[0]
        foot = _keys(p, {0: -6, .15: -14, .38: 26, .6: 18, 1: -6})[0]
        arm = 42 * np.cos(2 * np.pi * p)  # opposite to the same-side leg
        pose[f'{side}_UpperLeg'] = (hip - 6, 0, 0)
        pose[f'{side}_LowerLeg'] = (knee, 0, 0)
        pose[f'{side}_Foot'] = (foot, 0, 0)
        pose[f'{side}_UpperArm'] = (arm, 0, -8 * s)
        pose[f'{side}_LowerArm'] = (-75 - 12 * np.cos(2 * np.pi * p), 0, 0)
    return pose, 0.035 * abs(np.sin(2 * np.pi * (t - 0.02))), 0.0, 0.0


def jump_pose(t):
    c = _keys(t, {0: 0, .22: 1, .36: 0, .72: 0, .82: .75, 1: 0})[0]       # crouch
    a = _keys(t, {0: 0, .30: 0, .45: 1, .62: .8, .74: 0, 1: 0})[0]        # airborne tuck
    swing = _keys(t, {0: 0, .20: 40, .40: -120, .60: -95, .82: -20, 1: 0})[0]
    pose = _mirror({'L_UpperLeg': (-78 * c - 42 * a, 0, 4 * c), 'L_LowerLeg': (100 * c + 62 * a, 0, 0),
                    'L_Foot': (-32 * c + 25 * a, 0, 0), 'L_UpperArm': (swing, 0, 0),
                    'L_LowerArm': (-25 * c - 22 * a, 0, 0)})
    pose.update({'Hips': (24 * c, 0, 0), 'Spine': (12 * c, 0, 0), 'Chest': (8 * c, 0, 0), 'Head': (-22 * c, 0, 0)})
    u = np.clip((t - .34) / (.74 - .34), 0, 1)
    return pose, 0.26 * 4 * u * (1 - u), 0.0, 0.0


def roll_pose(t):
    k = _keys(t, {0: 0, .24: 1, .72: 1, 1: 0})[0]                          # crouch / tuck amount
    spin = 360 * _keys(t, {0: 0, .14: 0, .40: .42, .60: .78, .78: 1, 1: 1})[0]
    pose = _mirror({'L_UpperLeg': (-122 * k, 0, 6 * k), 'L_LowerLeg': (132 * k, 0, 0), 'L_Foot': (-12 * k, 0, 0),
                    'L_UpperArm': (-70 * k, 0, 0), 'L_LowerArm': (-70 * k, 0, 0)})
    pose.update({'Spine': (32 * k, 0, 0), 'Chest': (26 * k, 0, 0), 'Neck': (18 * k, 0, 0), 'Head': (22 * k, 0, 0)})
    return pose, 0.0, spin, 0.9 * _keys(t, {0: 0, .12: 0, .85: 1, 1: 1})[0]


CLIPS = {'run': (run_pose, 0.7, True), 'jump': (jump_pose, 1.5, False), 'roll': (roll_pose, 1.5, False)}


GRIP = {'run': 88, 'jump': 18, 'roll': 30}  # bend of each finger joint, degrees; from 70 on it is a fist


def _about(axis, a):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _euler(deg):
    x, y, z = np.radians(deg)
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    return (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))


def _toward(a, b, most):
    """Rotation taking direction ``a`` towards ``b``, by no more than ``most`` degrees."""
    axis = np.cross(a, b)
    n = np.linalg.norm(axis)
    if n < 1e-9:
        return np.eye(3)
    return _about(axis / n, min(np.arctan2(n, a @ b), np.radians(most)))


def _close_hand(R, names, positions, side, grip):
    """Bend the fingers into the palm; from a tight grip on the thumb lies across them."""
    ids = [names.index(f'{side}_{k}') for k in ('Middle_1', 'Middle_2', 'Thumb_1') if f'{side}_{k}' in names]
    if len(ids) < 3:
        return
    p = positions
    axis = np.cross(p[ids[1]] - p[ids[0]], p[ids[2]] - p[ids[0]])
    five = all(f'{side}_{k}_1' in names for k in ('Index', 'Ring', 'Pinky'))
    if five:  # the row of knuckles is the hinge
        row = p[names.index(f'{side}_Index_1')] - p[names.index(f'{side}_Pinky_1')]
        axis = row * np.sign(row @ axis or 1)
    else:
        grip = min(grip, 38)  # joined fingers fold over themselves beyond that
    axis = axis / max(np.linalg.norm(axis), 1e-9)
    bend = _about(axis, np.radians(grip))
    for k in ('Index', 'Middle', 'Ring', 'Pinky'):
        for i in (1, 2):
            if f'{side}_{k}_{i}' in names and f'{side}_{k}_end' in names:
                # square to the finger itself, or a slanted little finger swings out sideways
                d = p[names.index(f'{side}_{k}_end')] - p[names.index(f'{side}_{k}_1')]
                own = axis - (axis @ d) / max(d @ d, 1e-12) * d
                R[names.index(f'{side}_{k}_{i}')] = _about(own / max(np.linalg.norm(own), 1e-9), np.radians(grip))
    if five and grip >= 70:
        a, b = (p[names.index(f'{side}_Thumb_{e}')] for e in ('1', 'end'))
        k1, k2 = (p[names.index(f'{side}_{k}_1')] for k in ('Index', 'Middle'))
        along = p[ids[1]] - p[ids[0]]
        # in front of the folded fingers: their first part now points into the palm
        goal = 0.5 * (k1 + k2) + 1.1 * bend @ along
        R[ids[2]] = _toward(b - a, goal - a, 85)


def _leg_fit(V, idx, w, names, parents, positions, side):
    """Rest corrections of a leg for running: sideways lean of thigh and shin, and where the foot points.

    A figure modelled with its feet apart would run bow-legged with the shins kicking outwards."""
    hip, knee, foot = (positions[names.index(f'{side}_{k}')] for k in ('UpperLeg', 'LowerLeg', 'Foot'))
    mid = 0.5 * (positions[names.index('L_UpperLeg'), 0] + positions[names.index('R_UpperLeg'), 0])
    out = hip[0] - mid
    lean = lambda a, b: np.arctan2(b[0] - a[0], a[1] - b[1])
    thigh, shin = np.arctan2(-0.25 * out, hip[1] - knee[1]), np.arctan2(-0.1 * out, knee[1] - foot[1])
    below = {names.index(f'{side}_Foot')}
    for j, q in enumerate(parents):
        if q in below:
            below.add(j)
    on = (w * np.isin(idx, list(below))).sum(1) > 0.6
    yaw = 0.0
    if on.sum() > 20:
        P = V[on][:, [0, 2]]
        # Middle of the foot in slices of equal length from heel to toes, then the median slope between them.
        # Spread toes would fool a main axis, and a dense patch of vertices on one toe any share of the vertices.
        lo, hi = np.percentile(P[:, 1], [1, 99])
        cell = np.clip((P[:, 1] - lo) / max(hi - lo, 1e-9) * 10, 0, 9).astype(int)
        mids = np.array([[0.5 * (q[:, 0].min() + q[:, 0].max()), 0.5 * (q[:, 1].min() + q[:, 1].max())]
                         for c in range(10) if len(q := P[cell == c]) >= 4]).reshape(-1, 2)
        i, j = np.triu_indices(len(mids), 1)
        far = mids[j, 1] - mids[i, 1] > 0.3 * (hi - lo)
        if far.any():
            slope = (mids[j, 0] - mids[i, 0])[far] / (mids[j, 1] - mids[i, 1])[far]
            yaw = np.clip(np.arctan(np.median(slope)), -0.5, 0.5)
    return thigh - lean(hip, knee), shin - lean(knee, foot), -yaw


def _straight_leg(R, names, side, fit, pose, turn):
    """Thigh, shin and foot all move in the running direction, whatever stance the figure was modelled in."""
    z = np.array([0, 0, 1.0])
    lean = [_about(z, a) for a in fit[:2]]
    pitch = [turn @ _euler((pose[f'{side}_{k}'][0], 0, 0)) @ turn for k in ('UpperLeg', 'LowerLeg', 'Foot')]
    R[names.index(f'{side}_UpperLeg')] = pitch[0] @ lean[0]
    R[names.index(f'{side}_LowerLeg')] = lean[0].T @ pitch[1] @ lean[1]
    R[names.index(f'{side}_Foot')] = lean[1].T @ pitch[2] @ _about(np.array([0, 1.0, 0]), fit[2])


def world_transforms(positions, parents, local_rot, root_t):
    J = len(parents)
    G, T = np.zeros((J, 3, 3)), np.zeros((J, 3))
    for j in range(J):
        p = parents[j]
        if p < 0:
            G[j], T[j] = local_rot[j], positions[j] + root_t
        else:
            G[j] = G[p] @ local_rot[j]
            T[j] = G[p] @ (positions[j] - positions[p]) + T[p]
    return G, T


def skin(V, idx, w, positions, parents, local_rot, root_t):
    """Linear blend skinning with rotations about identity-oriented joints."""
    G, T = world_transforms(positions, parents, local_rot, root_t)
    off = T - np.einsum('jab,jb->ja', G, positions)
    out = np.zeros_like(V)
    for k in range(idx.shape[1]):
        j = idx[:, k]
        out += w[:, k, None] * (np.einsum('nab,nb->na', G[j], V) + off[j])
    return out


def _body_vertices(V, positions, parents, H):
    """Vertices that can carry weight on the ground: near a bone, so long hair or a cape does not prop up a roll."""
    d = np.full(len(V), np.inf)
    for j, p in enumerate(parents):
        if p >= 0:
            a, ab = positions[p], positions[j] - positions[p]
            u = np.clip((V - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
            d = np.minimum(d, np.linalg.norm(V - a - u[:, None] * ab, axis=1))
    return d < 0.085 * H


def solve_clips(V, F, idx, w, positions, parents, canonical_names, clips=tuple(CLIPS), contact=None):
    """Return ``(clips, report)``: per clip local rotations (T,J,3,3), root offsets (T,3) and deformation stats."""
    V, F, positions = np.asarray(V, float), np.asarray(F), np.asarray(positions, float)
    names, parents = list(canonical_names), [int(p) for p in parents]
    H, root = np.ptp(V[:, 1]), parents.index(-1)
    flip = 1.0 if positions[names.index('L_UpperLeg'), 0] >= positions[names.index('R_UpperLeg'), 0] else -1.0
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    rest = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    floor = np.median(rest)
    rest = np.maximum(rest, floor)
    body = _body_vertices(V, positions, parents, H) if contact is None else np.asarray(contact)
    ground = V[body, 1].min()
    # a character modelled facing -z has its left side at -x: turn the clip by 180 degrees
    turn = np.diag([flip, 1.0, flip])
    legs = {side: _leg_fit(V, idx, w, names, parents, positions, side) for side in 'LR'
            if all(f'{side}_{k}' in names for k in ('UpperLeg', 'LowerLeg', 'Foot'))}
    out, report = {}, {}
    for clip in clips:
        fn, seconds, loop = CLIPS[clip]
        n = int(round(seconds * FPS)) + 1
        R = np.tile(np.eye(3), (n, len(names), 1, 1))
        T, stretch, torn, contact = np.zeros((n, 3)), [], [], []
        for f in range(n):
            pose, air, spin, travel = fn(f / (n - 1))
            for name, deg in pose.items():
                if name in names:
                    R[f, names.index(name)] = turn @ _euler(deg) @ turn
            if clip == 'run':
                for side, fit in legs.items():
                    _straight_leg(R[f], names, side, fit, pose, turn)
            for side in 'LR':
                _close_hand(R[f], names, positions, side,
                            GRIP[clip] * (np.sin(np.pi * f / (n - 1)) ** 0.5 if not loop else 1))
            if spin:
                R[f, root] = turn @ _euler((spin, 0, 0)) @ turn @ R[f, root]
            P = skin(V, idx, w, positions, parents, R[f], np.zeros(3))
            T[f] = (0, ground - P[body, 1].min() + air * H, flip * travel * H)
            s = np.maximum(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), floor) / rest
            stretch.append(np.percentile(s, 99))
            torn.append(float((s > 3).mean()))
        if clip == 'jump':  # in flight the body follows a parabola, however far the legs tuck
            air = np.array([fn(f / (n - 1))[1] for f in range(n)]) * H
            fly = np.nonzero(air > 1e-9)[0]
            a, b = fly[0] - 1, fly[-1] + 1
            T[fly, 1] = np.interp(fly, [a, b], [T[a, 1], T[b, 1]]) + air[fly]
        if loop:  # identical first and last frame, so the clip cycles without a hitch
            T[-1], R[-1] = T[0], R[0]
        out[clip] = (R, T)
        report[clip] = {'frames': n, 'seconds': seconds, 'loop': loop, 'worst_frame': int(np.argmax(torn)),
                        'stretch_p99_max': round(float(max(stretch)), 2),
                        'torn_edge_pct_max': round(100 * max(torn), 3), 'pass': max(torn) < 0.01}
    return out, report


def add_hair_motion(rig, V, F, clips, report):
    """Extend solved clips with simulated hair chains (see hair.py) and re-measure deformation with them."""
    from .hair import clearance, simulate
    V, pos, parents, names = np.asarray(V, float), rig['positions'], rig['parents'], rig['names']
    H = np.ptp(V[:, 1])
    n_body = int(rig['chains'].min())
    ground = V[~rig['hanging'], 1].min()
    spare = clearance(rig, V)
    hang = rig['hanging']
    owner = np.take_along_axis(rig['joint_indices'][hang], rig['joint_weights'][hang].argmax(1)[:, None], 1)[:, 0]
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    rest = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    floor = np.median(rest)
    out = {}
    for clip, (R, T) in clips.items():
        n = len(R)
        full = np.tile(np.eye(3), (n, len(names), 1, 1))
        full[:, :n_body] = R[:, :n_body]
        world = [world_transforms(pos, parents, full[f], T[f]) for f in range(n)]
        rig['clearance'] = spare
        for attempt in range(3):
            local = simulate(rig, np.array([g for g, _ in world]), np.array([t for _, t in world]), H, ground, FPS,
                             loop=CLIPS[clip][2])
            full[:, rig['chains'][:, :-1]] = local
            if attempt == 2:
                break
            # a lock lying on the floor twists and blends with its neighbours: hold each piece higher by what it sank
            sunk = np.zeros(len(names))
            for f in range(n):
                P = skin(V[hang], rig['joint_indices'][hang], rig['joint_weights'][hang], pos, parents, full[f], T[f])
                np.maximum.at(sunk, owner, ground - P[:, 1])
            if sunk.max() < 0.003 * H:
                break
            rig['clearance'] = rig['clearance'] + np.minimum(sunk[rig['chains'][:, :-1]], 0.03 * H)
        torn, p99, below, rigid = [], [], 0.0, 0.0
        for f in range(n):
            P = skin(V, rig['joint_indices'], rig['joint_weights'], pos, parents, full[f], T[f])
            s = np.maximum(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), floor) / np.maximum(rest, floor)
            torn.append(float((s > 3).mean()))
            p99.append(np.percentile(s, 99))
            below = max(below, ground - P[hang, 1].min())
            still = np.tile(np.eye(3), (len(names), 1, 1))
            still[:n_body] = full[f, :n_body]
            Q = skin(V[hang], rig['joint_indices'][hang], rig['joint_weights'][hang], pos, parents, still, T[f])
            rigid = max(rigid, ground - Q[:, 1].min())
        out[clip] = (full, T)
        report[clip].update(stretch_p99_max=round(float(max(p99)), 2), torn_edge_pct_max=round(100 * max(torn), 3),
                            worst_frame=int(np.argmax(torn)), hair_below_floor_pct=round(float(100 * below / H), 2),
                            hair_below_floor_pct_rigid=round(float(100 * rigid / H), 2))
        report[clip]['pass'] = bool(max(torn) < 0.01)
    return out, report
