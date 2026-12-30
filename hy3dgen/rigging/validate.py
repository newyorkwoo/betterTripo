# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

"""Joint placement repair and GPU validation of a rig (structure, weights, LBS pose tests)."""

import math

import numpy as np
import torch

from .skeleton import Skeleton, MIRROR_PAIRS, UP
from .skinning import winding_number, forward_kinematics, linear_blend_skinning, axis_angle_to_matrix, unique_edges


CENTRAL_JOINTS = ('Hips', 'Spine', 'Chest', 'Neck', 'Head')


@torch.no_grad()
def _fix_central_joint(p, verts, faces, lat, height, reach=0.12, clearance=0.006):
    """Nearest solid spot for a joint of the body's centre line, searched inside the middle plane only.

    The hips of a character whose thighs (or thigh armour) do not touch can land in the gap between the legs.
    The nearest surface is then a thigh, but a pelvis moved into one thigh is never right. Every height within
    ``reach`` is scanned front to back; the joint goes to the middle of the solid span that needs the least move
    (going down counts double, a pelvis does not belong lower between the legs).
    """
    dep = 2 if lat == 0 else 0
    lo, hi = float(verts[:, dep].min()), float(verts[:, dep].max())
    dys = torch.linspace(-reach, reach, 33, device=verts.device) * height
    deps = torch.linspace(lo, hi, 64, device=verts.device)
    grid = p[None, None].repeat(len(dys), len(deps), 1)
    grid[..., UP] += dys[:, None]
    grid[..., dep] = deps[None]
    solid = (winding_number(grid.reshape(-1, 3), verts, faces).abs() > 0.5).reshape(len(dys), len(deps)).cpu().numpy()
    step = (hi - lo) / 63
    best, best_cost = None, float('inf')
    for r in range(len(dys)):
        row = np.concatenate([[False], solid[r], [False]]).astype(np.int8)
        starts, ends = np.nonzero(np.diff(row) == 1)[0], np.nonzero(np.diff(row) == -1)[0]
        for a, b in zip(starts, ends):
            if (b - a) * step < 2 * clearance * height:  # a sliver (a belt plate, a strand of hair)
                continue
            mid = grid[r, (a + b - 1) // 2]
            dy = float(dys[r])
            cost = abs(dy) * (2.0 if dy < 0 else 1.0) + 0.5 * abs(float(mid[dep] - p[dep]))
            if cost < best_cost:
                best, best_cost = mid.clone(), cost
    return best


@torch.no_grad()
def fix_joints_inside(skeleton: Skeleton, verts: torch.Tensor, faces: torch.Tensor,
                      knn: int = 32, samples: int = 48, max_depth_rel: float = 0.2, max_move_rel: float = 0.06):
    """Move joints that sit outside the mesh into the nearest part of the volume.

    For each outside joint: take its nearest surface points, march inwards along their averaged
    inverted normal, and place the joint in the middle of the first inside span (the local medial
    point of that limb). Joints of the centre line only move within the middle plane.
    All winding-number tests run batched on the GPU.
    """
    from .skinning import vertex_normals, signed_volume
    device = verts.device
    P = torch.as_tensor(skeleton.positions, dtype=torch.float32, device=device)
    gwn = winding_number(P, verts, faces).abs()
    normals = vertex_normals(verts, faces)
    if signed_volume(verts, faces) < 0:
        normals = -normals
    diag = float((verts.max(0).values - verts.min(0).values).norm())
    ts = torch.linspace(0.0, max_depth_rel * diag, samples, device=device)
    moved = []
    for j in range(skeleton.num_joints):
        if skeleton.is_end[j] or gwn[j] > 0.5:
            continue
        if skeleton.rig_type == 'humanoid' and skeleton.names[j] in CENTRAL_JOINTS:
            spot = _fix_central_joint(P[j], verts, faces, int(skeleton.meta.get('lateral_axis', 0)),
                                      float(verts[:, UP].max() - verts[:, UP].min()))
            if spot is not None:
                P[j] = spot
                moved.append(skeleton.names[j])
            continue
        # nearest surface patch: the closest vertex and its neighbours on the same side
        # (averaging over e.g. both legs would cancel the normals out)
        d = (verts - P[j]).norm(dim=1)
        nearest = int(d.argmin())
        near = (verts - verts[nearest]).norm(dim=1).topk(min(knn, verts.shape[0]), largest=False).indices
        q = verts[near].mean(0)
        n = torch.nn.functional.normalize(normals[near].mean(0), dim=0)
        ray = q[None] - ts[:, None] * n[None]
        inside = (winding_number(ray, verts, faces).abs() > 0.5).cpu().numpy()
        hits = np.nonzero(inside)[0]
        if len(hits) == 0:
            continue
        first = hits[0]
        last = first
        while last + 1 < samples and inside[last + 1]:
            last += 1
        target = ray[(first + last) // 2]
        if float((target - P[j]).norm()) > max_move_rel * diag:
            continue  # that is another body part (an elbow pushed into the chest): let validation report it
        P[j] = target
        moved.append(skeleton.names[j])
    skeleton.positions = P.cpu().numpy().astype(np.float64)
    return moved


@torch.no_grad()
def validate_rig(skeleton: Skeleton, verts: np.ndarray, faces: np.ndarray,
                 joint_idx: np.ndarray, weights: np.ndarray, device: torch.device,
                 test_angle_deg: float = 45.0, max_stretch_p99: float = 2.5, skin_info: dict = None,
                 max_torn_fraction: float = 0.01, max_tear_length_h: float = 0.05):
    """Validate joints and skin weights; every check runs on ``device``.

    Checks
    - hierarchy: one root, parents topologically ordered, no zero-length bones
    - joints inside the mesh (|winding number| > 0.5) for all non-end joints
    - weights finite, non-negative, sum to 1, every vertex bound, every bone drives vertices
    - rest pose: LBS with identity rotations reproduces the bind mesh exactly
    - per-joint pose test: rotate each joint by ``test_angle_deg``; vertices with no weight on the
      joint's subtree must not move (locality) and driven vertices must move; edge stretch is
      reported per joint and raises a warning (not a failure) above ``max_stretch_p99``
    - humanoid: left/right joint symmetry
    - skin bleed: under each joint's pose test, edges stretched more than 3x ("torn" - e.g. a thigh bound
      to the hand hanging next to it) must stay below ``max_torn_fraction`` of the edges the joint moves
    """
    V = torch.as_tensor(np.asarray(verts), dtype=torch.float32, device=device)
    Fc = torch.as_tensor(np.asarray(faces, dtype=np.int64), device=device)
    JI = torch.as_tensor(joint_idx, device=device)
    W = torch.as_tensor(weights, dtype=torch.float32, device=device)
    J = skeleton.num_joints
    diag = float((V.max(0).values - V.min(0).values).norm())
    eps = 1e-5 * diag
    checks, warnings = {}, []

    # --- hierarchy
    roots = [j for j, p in enumerate(skeleton.parents) if p < 0]
    ordered = all(p < j for j, p in enumerate(skeleton.parents) if p >= 0)
    bone_len = [float(np.linalg.norm(skeleton.positions[j] - skeleton.positions[p]))
                for j, p in enumerate(skeleton.parents) if p >= 0]
    short = [skeleton.names[j] for j, p in enumerate(skeleton.parents)
             if p >= 0 and np.linalg.norm(skeleton.positions[j] - skeleton.positions[p]) < 1e-3 * diag]
    checks['hierarchy'] = {'pass': len(roots) == 1 and ordered and not short,
                           'roots': [skeleton.names[r] for r in roots], 'zero_length_bones': short,
                           'min_bone_length': min(bone_len) if bone_len else 0.0}

    # --- joints inside
    P = torch.as_tensor(skeleton.positions, dtype=torch.float32, device=device)
    gwn = winding_number(P, V, Fc).abs().cpu().numpy()
    outside = [skeleton.names[j] for j in range(J) if not skeleton.is_end[j] and gwn[j] <= 0.5]
    checks['joints_inside_mesh'] = {'pass': not outside, 'outside': outside,
                                    'winding_numbers': {n: round(float(g), 3) for n, g in zip(skeleton.names, gwn)}}

    # --- weights
    wsum = W.sum(1)
    influence = torch.zeros(J, device=device)
    influence.index_add_(0, JI.reshape(-1), (W > 1e-4).float().reshape(-1))
    driving = [j for j in range(J) if not skeleton.is_end[j]]
    idle = [skeleton.names[j] for j in driving if influence[j] == 0]
    checks['weights'] = {
        'pass': bool(torch.isfinite(W).all()) and bool((W >= 0).all())
                and float((wsum - 1).abs().max()) < 1e-4 and bool((W.max(1).values > 0).all()),
        'max_sum_error': float((wsum - 1).abs().max()),
        'unbound_vertices': int((W.max(1).values <= 0).sum()),
        'influences_per_vertex': int(JI.shape[1]),
        'vertices_per_joint': {skeleton.names[j]: int(influence[j]) for j in range(J)},
    }
    if idle:
        warnings.append(f'joints with no skinned vertices: {idle}')

    if skin_info is not None:
        checks['skinning_method'] = {'pass': True, **skin_info}

    # --- rest pose identity
    eye = torch.eye(3, device=device).repeat(J, 1, 1)
    rest = linear_blend_skinning(V, JI, W, forward_kinematics(skeleton, eye))
    rest_err = float((rest - V).norm(dim=1).max())
    checks['rest_pose_identity'] = {'pass': rest_err < 10 * eps, 'max_error': rest_err}
    del rest

    # --- per-joint pose tests
    E = torch.as_tensor(unique_edges(np.asarray(faces)), device=device)
    rest_len = (V[E[:, 0]] - V[E[:, 1]]).norm(dim=1)
    # marching cubes emits near-zero-length edges; normalising by them makes ratios meaningless
    len_floor = float(torch.median(rest_len[:: max(1, rest_len.numel() // 1_000_000)]))
    rest_len = rest_len.clamp_min(len_floor)
    angle = math.radians(test_angle_deg)
    height = float(V[:, UP].max() - V[:, UP].min()) or diag
    pose_results, pose_ok, stretched = {}, True, []
    for j in driving:
        sub = skeleton.subtree(j)
        sub_mask = torch.zeros(J, dtype=torch.bool, device=device)
        sub_mask[sub] = True
        w_sub = (W * sub_mask[JI].float()).sum(1)
        kids = skeleton.children(j)
        bone = (P[kids[0]] - P[j]) if kids else torch.tensor([0., 1., 0.], device=device)
        ref = torch.tensor([0., 1., 0.], device=device) if abs(float(torch.nn.functional.normalize(bone, dim=0)[UP])) < 0.9 \
            else torch.tensor([1., 0., 0.], device=device)
        axis = torch.cross(bone, ref, dim=0)
        rot = eye.clone()
        rot[j] = axis_angle_to_matrix(axis.cpu(), angle).to(device)
        posed = linear_blend_skinning(V, JI, W, forward_kinematics(skeleton, rot))
        disp = (posed - V).norm(dim=1)
        finite = bool(torch.isfinite(posed).all())
        static = w_sub <= 1e-6
        leak = float(disp[static].max()) if static.any() else 0.0
        moved = float(disp[~static].max()) if (~static).any() else 0.0
        touched = (~static[E[:, 0]]) | (~static[E[:, 1]])
        if touched.any():
            posed_len = (posed[E[touched, 0]] - posed[E[touched, 1]]).norm(dim=1)
            stretch = posed_len.clamp_min(len_floor) / rest_len[touched]
            p99 = float(torch.quantile(stretch[:: max(1, stretch.numel() // 1_000_000)], 0.99))
            smax = float(stretch.max())
            tmask = stretch > 3.0
            torn = float(tmask.float().mean())
            tear_len = float(posed_len[tmask].max()) / height if bool(tmask.any()) else 0.0
        else:
            p99 = smax = 1.0
            torn = tear_len = 0.0
        # correctness: finite, local (only the subtree moves) and the joint actually drives vertices
        ok = finite and leak < 10 * eps and (moved > 1e-3 * diag or influence[j] == 0) and torn < max_torn_fraction \
            and tear_len < max_tear_length_h
        # quality: LBS always loses some volume at a bend; large stretch means a too-narrow blend zone
        quality_ok = p99 < max_stretch_p99
        pose_ok &= ok
        if not quality_ok:
            stretched.append(skeleton.names[j])
        pose_results[skeleton.names[j]] = {'pass': ok, 'quality_ok': quality_ok, 'locality_leak': leak,
                                           'max_displacement': moved, 'torn_edge_fraction': round(torn, 5),
                                           'max_tear_length_h': round(tear_len, 4),
                                           'edge_stretch_p99': round(p99, 4),
                                           'edge_stretch_max': round(smax, 4)}
        del posed, disp
    checks['pose_tests'] = {'pass': pose_ok, 'angle_deg': test_angle_deg, 'joints': pose_results}
    if stretched:
        warnings.append(f'edge stretch p99 >= {max_stretch_p99} at a {test_angle_deg:g} deg bend for '
                        f'{stretched} (LBS volume loss; consider a larger sigma_rel)')

    # --- symmetry (humanoid)
    if skeleton.rig_type == 'humanoid':
        lat = skeleton.meta.get('lateral_axis', 0)
        c = 0.5 * (skeleton.positions[:, lat].min() + skeleton.positions[:, lat].max())
        H = skeleton.meta.get('height', diag)
        asym = {}
        for a, b in MIRROR_PAIRS:
            if a not in skeleton.names or b not in skeleton.names:  # rigs without finger bones
                continue
            pa, pb = skeleton.positions[skeleton.index(a)].copy(), skeleton.positions[skeleton.index(b)].copy()
            pb[lat] = 2 * c - pb[lat]
            asym[a[2:]] = round(float(np.linalg.norm(pa - pb) / H), 4)
        worst = max(asym.values())
        checks['symmetry'] = {'pass': worst < 0.08, 'relative_mismatch': asym}
        # a left joint on the right half of the body (or the reverse) is never a usable rig
        mid = skeleton.positions[skeleton.index('Hips')][lat]
        side = np.sign(skeleton.positions[skeleton.index('L_UpperArm')][lat] - mid)
        crossed = [n for n, p in zip(skeleton.names, skeleton.positions)
                   if n[:2] in ('L_', 'R_') and (p[lat] - mid) * (side if n[0] == 'L' else -side) < -0.01 * H]
        checks['limb_sides'] = {'pass': not crossed, 'crossed': crossed}
        if worst >= 0.08:
            warnings.append('left/right joints differ by more than 8% of the height '
                            '(asymmetric pose or not a standing humanoid?)')

    required = ['hierarchy', 'joints_inside_mesh', 'weights', 'rest_pose_identity', 'pose_tests']
    required += [k for k in ('limb_sides', 'symmetry') if k in checks]

    return {
        'pass': all(checks[k]['pass'] for k in required),
        'device': str(device),
        'num_joints': J,
        'num_vertices': int(V.shape[0]),
        'checks': checks,
        'warnings': warnings,
    }
