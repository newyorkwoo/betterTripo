# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

"""Optional automatic rigging for generated meshes.

    from hy3dgen.rigging import AutoRigger
    result = AutoRigger()(mesh, rig_type='humanoid')   # or 'chain'
    print(result.report['pass'])
    result.export('rigged.glb')
"""

import time
from dataclasses import dataclass

import numpy as np
import torch
import trimesh

from .export import export_skinned_glb
from .presets import SKELETON_PRESETS, apply_skeleton_preset, symmetrize_skeleton
from .skeleton import Skeleton, SKELETON_BUILDERS, build_humanoid_skeleton, build_chain_skeleton
from .skinning import get_device, weld_vertices, compute_skin_weights, linear_blend_skinning, forward_kinematics, \
    winding_number
from .validate import validate_rig, fix_joints_inside
from .contacts import separate_fused_limbs

RIG_TYPES = ('none',) + tuple(SKELETON_BUILDERS.keys())


@dataclass
class RigResult:
    mesh: trimesh.Trimesh
    skeleton: Skeleton
    joint_indices: np.ndarray  # (N, K) per original mesh vertex
    joint_weights: np.ndarray  # (N, K)
    report: dict

    def export(self, path: str, image_format: str = 'PNG'):
        extras = {'rig_type': self.skeleton.rig_type, 'rig_validation_pass': bool(self.report['pass'])}
        return export_skinned_glb(path, self.mesh, self.skeleton, self.joint_indices, self.joint_weights,
                                  extras=extras, image_format=image_format)


def _apply_cut(mesh, welded_faces, welded_verts_cut, welded_faces_cut, copy_src, inverse, cap_faces=None):
    """Apply a rip made on the welded mesh to the original (possibly UV-split) mesh.

    Kept faces are matched by their welded vertex triple. Welded vertex ``n + i`` is a copy of welded
    vertex ``copy_src[i]``: it is appended to the original mesh (position from the rip, UV from the first
    original vertex of the source). New and changed faces reuse, for each welded vertex, that first
    original vertex. ``cap_faces`` (welded) are flagged in ``metadata['cap_face_mask']`` so the export
    leaves them out of the surface normals.
    """
    orig_faces = np.asarray(mesh.faces)
    key = lambda f: f[:, 0] * (1 << 42) + f[:, 1] * (1 << 21) + f[:, 2]
    old_keys = key(np.asarray(welded_faces, dtype=np.int64))
    new_keys = key(np.asarray(welded_faces_cut, dtype=np.int64))
    keep = np.isin(old_keys, new_keys)
    added = welded_faces_cut[~np.isin(new_keys, old_keys)]
    n_w = int(inverse.max()) + 1
    first = np.full(n_w, -1, dtype=np.int64)
    first[inverse[::-1]] = np.arange(len(inverse))[::-1]
    n_o = len(mesh.vertices)
    src = np.asarray(copy_src, dtype=np.int64)
    first_all = np.concatenate([first, n_o + np.arange(len(src))])
    faces = np.concatenate([orig_faces[keep], first_all[added]], 0)
    verts = np.concatenate([np.asarray(mesh.vertices), np.asarray(welded_verts_cut)[n_w:]], 0)
    visual = None
    uv = getattr(mesh.visual, 'uv', None)
    if uv is not None and len(src):
        visual = mesh.visual.copy()
        visual.uv = np.concatenate([np.asarray(uv), np.asarray(uv)[first[src]]], 0)
    out = trimesh.Trimesh(vertices=verts, faces=faces, process=False,
                          visual=visual if visual is not None else (mesh.visual.copy() if not len(src) else None))
    if cap_faces is not None and len(cap_faces):
        is_cap = np.isin(key(np.asarray(added, dtype=np.int64)), key(np.asarray(cap_faces, dtype=np.int64)))
        out.metadata['cap_face_mask'] = np.concatenate([np.zeros(int(keep.sum()), bool), is_cap])
    return out


def _adopt_island_weights(verts, faces, idx, w, cut_mask, arm_side=None, max_frac=0.01):
    """Small pieces split off by the contact cut take the weights of the nearest vertex of the big piece
    they came from, so they move rigidly with it (the rip lips coincide, so nothing opens)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(verts)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]], 0)
    _, comp = connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n)),
                                   directed=False)
    sizes = np.bincount(comp)
    used = np.zeros(n, dtype=bool)
    used[faces.reshape(-1)] = True
    big = sizes[comp] > max_frac * n
    small_cut = set(np.unique(comp[cut_mask & used & ~big]).tolist())
    if not small_cut:
        return 0
    if arm_side is None:
        arm_side = np.zeros(n, dtype=bool)
    pools = {}
    for flag in (True, False):
        ids = np.nonzero(big & used & (arm_side == flag))[0]
        if len(ids):
            pools[flag] = (cKDTree(verts[ids]), ids)
    for c in small_cut:
        vs = np.nonzero(comp == c)[0]
        flag = bool(arm_side[vs].mean() >= 0.5)
        if flag not in pools:
            continue
        tree, big_ids = pools[flag]
        _, nn = tree.query(verts[vs])
        idx[vs] = idx[big_ids[nn]]
        w[vs] = w[big_ids[nn]]
    return len(small_cut)


def _fingers_unresolved(skeleton, verts, faces, max_outside=0.4):
    """True when many finger joints miss the mesh, i.e. the hand has no separate fingers."""
    ids = [j for j, n in enumerate(skeleton.names) if not skeleton.is_end[j]
           and any(f in n for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'))]
    if not ids:
        return False
    from .skeleton import count_fingers
    if min(count_fingers(skeleton, verts.cpu().numpy(), faces.cpu().numpy())) < 4:
        return True
    P = torch.as_tensor(skeleton.positions[ids], dtype=torch.float32, device=verts.device)
    return float((winding_number(P, verts, faces).abs() <= 0.5).float().mean()) > max_outside


class AutoRigger:
    def __init__(self, device: str = None, max_influences: int = 4, sigma_rel: float = 0.02,
                 smooth_iters: int = 10, chain_joints: int = 6, separate_contacts: bool = False):
        self.device = get_device(device)
        self.max_influences = max_influences
        self.sigma_rel = sigma_rel
        self.smooth_iters = smooth_iters
        self.chain_joints = chain_joints
        # cut forearms/hands that marching cubes fused to the body or legs (changes faces, not vertices)
        self.separate_contacts = separate_contacts

    @torch.no_grad()
    def __call__(
        self,
        mesh,
        rig_type: str = 'humanoid',
        skeleton_preset: str = 'standard_54',
        symmetrize: bool = True,
    ) -> RigResult:
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        if rig_type not in SKELETON_BUILDERS:
            raise ValueError(f'rig_type must be one of {list(SKELETON_BUILDERS)}, got {rig_type}')
        t0 = time.time()
        timings = {}

        wv, wf, inverse = weld_vertices(mesh.vertices, mesh.faces)
        Vt = torch.as_tensor(wv, dtype=torch.float32, device=self.device)
        Ft = torch.as_tensor(wf, dtype=torch.int64, device=self.device)

        t = time.time()
        fingers_dropped = False
        if rig_type == 'chain':
            skeleton = build_chain_skeleton(wv, self.chain_joints)
        elif rig_type == 'humanoid':
            preset_info = SKELETON_PRESETS.get(skeleton_preset, SKELETON_PRESETS['standard_54'])
            skeleton = build_humanoid_skeleton(wv, include_fingers=bool(preset_info['include_fingers']), faces=wf)
            if preset_info['include_fingers'] and _fingers_unresolved(skeleton, Vt, Ft):
                # mitten or fist hands: finger bones would float in the air and drive nothing
                skeleton = build_humanoid_skeleton(wv, include_fingers=False, faces=wf)
                fingers_dropped = True
                from .skeleton import add_mitten_fingers
                mitten = add_mitten_fingers(skeleton, wv, wf)
                if mitten is not None:
                    skeleton = mitten
                    fingers_dropped = not mitten.meta['include_fingers']
        else:
            skeleton = SKELETON_BUILDERS[rig_type](wv)
        moved = fix_joints_inside(skeleton, Vt, Ft)
        if symmetrize and skeleton.rig_type == 'humanoid':
            symmetrize_skeleton(skeleton)
            # averaging left and right can push a joint back out of a slightly asymmetric body
            moved = sorted(set(moved) | set(fix_joints_inside(skeleton, Vt, Ft)))
        timings['skeleton_fit'] = time.time() - t

        carve, contact_info, forbid, blend, cutm, arm_side = None, None, None, None, None, None
        if self.separate_contacts and skeleton.rig_type == 'humanoid':
            t = time.time()
            wv_cut, wf_cut, copy_src, carve, contact_info = separate_fused_limbs(wv, wf, skeleton, self.device)
            timings['separate_contacts'] = time.time() - t
            forbid = contact_info.pop('forbid', [])
            blend = contact_info.pop('blend_mask', None)
            cutm = contact_info.pop('cut_mask', None)
            arm_side = contact_info.pop('arm_side_mask', None)
            cap_faces = contact_info.pop('cap_faces', None)
            if len(wf_cut) != len(wf) or not np.array_equal(wf_cut, wf):
                mesh = _apply_cut(mesh, wf, wv_cut, wf_cut, copy_src, inverse, cap_faces)
                wv_old = wv_cut
                wv, wf, inverse = weld_vertices(mesh.vertices, mesh.faces)
                if forbid:  # re-welding can renumber vertices: carry the masks over by position
                    from scipy.spatial import cKDTree
                    _, nn = cKDTree(wv_old).query(wv)
                    forbid = [(e[0][nn],) + tuple(e[1:]) for e in forbid]
                    blend = blend[nn] if blend is not None else None
                    cutm = cutm[nn] if cutm is not None else None
                    arm_side = arm_side[nn] if arm_side is not None else None
                Vt = torch.as_tensor(wv, dtype=torch.float32, device=self.device)
                Ft = torch.as_tensor(wf, dtype=torch.int64, device=self.device)
                # without the contact the limb is thinner: a joint can end up just outside it
                moved = sorted(set(moved) | set(fix_joints_inside(skeleton, Vt, Ft)))

        t = time.time()
        idx, w, skin_info = compute_skin_weights(wv, wf, skeleton, self.device, max_influences=self.max_influences,
                                                 sigma_rel=self.sigma_rel, smooth_iters=self.smooth_iters,
                                                 return_info=True, carve_points=carve, forbid=forbid,
                                                 blend_mask=blend)
        if cutm is not None and cutm.any():
            n_isl = _adopt_island_weights(wv, wf, idx, w, cutm, arm_side)
            skin_info['cut_islands_reweighted'] = n_isl
        if skeleton.rig_type == 'humanoid':
            from .skinning import tighten_fingers, tighten_hinges
            new_idx, new_w = tighten_hinges(wv, skeleton, np.asarray(torch.as_tensor(idx).cpu()), np.asarray(torch.as_tensor(w).cpu()))
            new_idx, new_w = tighten_fingers(wv, skeleton, new_idx, new_w)
            idx, w = (torch.as_tensor(n).to(o) if torch.is_tensor(o) else n.astype(o.dtype)
                      for n, o in ((new_idx, idx), (new_w, w)))
        timings['skin_weights'] = time.time() - t

        t = time.time()
        report = validate_rig(skeleton, wv, wf, idx, w, self.device, skin_info=skin_info)
        timings['validation'] = time.time() - t
        timings['total'] = time.time() - t0
        # Apply standard export naming (Mixamo / Unity / Standard) after internal L_/R_ validation
        if skeleton.rig_type == 'humanoid':
            apply_skeleton_preset(skeleton, skeleton_preset)
            report['preset'] = skeleton_preset
        report['joints_moved_inside'] = moved
        report['fingers_dropped'] = fingers_dropped
        if fingers_dropped:
            report['warnings'].append('hands have no separate fingers: ' + (
                'the thumb and the joined fingers got one chain each' if skeleton.meta.get('mitten')
                else 'rigged without finger bones'))
        if contact_info is not None:
            report['contacts'] = contact_info
        report['timings'] = {k: round(v, 3) for k, v in timings.items()}
        report['skeleton'] = skeleton.to_dict()
        report['welded_vertices'] = int(len(wv))
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

        return RigResult(mesh=mesh, skeleton=skeleton, joint_indices=idx[inverse],
                         joint_weights=w[inverse], report=report)


__all__ = ['AutoRigger', 'RigResult', 'RIG_TYPES', 'SKELETON_PRESETS', 'Skeleton', 'export_skinned_glb',
           'build_humanoid_skeleton', 'build_chain_skeleton', 'get_device',
           'linear_blend_skinning', 'forward_kinematics']
