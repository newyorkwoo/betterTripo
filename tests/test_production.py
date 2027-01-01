"""python -m unittest tests.test_production   (Blender tests are skipped when Blender is missing)"""
import os
import sys
import tempfile
import unittest

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from hy3dgen.production import build_production_asset, find_blender, joint_part
from hy3dgen.rigging.geodesic import solve
from hy3dgen.rigging.motions import CLIPS, solve_clips
from hy3dgen.studio_tools import adaptive_head_retopology, check_printability, run_retopology


def seam_split(mesh):
    """Give every face its own vertices, like the worst case of UV seams in a GLB."""
    return trimesh.Trimesh(mesh.vertices[mesh.faces].reshape(-1, 3), np.arange(len(mesh.faces) * 3).reshape(-1, 3),
                           process=False)


class Tools(unittest.TestCase):
    def setUp(self):
        self.mesh = trimesh.creation.icosphere(subdivisions=5)

    def test_face_focus_is_reversible_and_local(self):
        from hy3dgen.face_focus import focus, unfocus
        p = np.random.default_rng(0).normal(size=(500, 3))
        region = (np.array([0.1, 0.5, 0.2]), 0.3)
        q = focus(p, region, 1.5)
        np.testing.assert_allclose(unfocus(q, region, 1.5), p, atol=1e-9)
        near = region[0] + [[0, 0, 0], [0.01, 0, 0]]
        self.assertAlmostEqual(np.ptp(focus(near, region, 1.5)[:, 0]), 0.025, places=4)
        np.testing.assert_allclose(focus([[5., 5, 5]], region, 1.5), [[5, 5, 5]], atol=1e-6)

    def test_region_fill_does_not_mix_colours(self):
        from hy3dgen.surface_inpaint import surface_inpaint
        n = 40
        x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
        v = np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], 1).astype(np.float32)
        a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        f = np.concatenate([np.stack([a, a + 1, a + n], 1), np.stack([a + 1, a + n + 1, a + n], 1)])
        tex = np.zeros((128, 128, 3), np.float32)
        white, navy = np.array([.9, .9, .95]), np.array([.15, .15, .3])
        tex[:, :64], tex[:, 64:] = white, navy
        trust = np.zeros((128, 128), np.float32)
        trust[:, :26] = trust[:, 102:] = 1
        flat = surface_inpaint(tex, trust, v, f, v[:, :2], f, keep_seen=True, colours=4)
        pure = np.minimum(np.abs(flat - white).max(-1), np.abs(flat - navy).max(-1)) < 0.08
        self.assertGreater(pure.mean(), 0.85)

    def test_suit_colour_on_hair_is_found(self):
        from hy3dgen.production import _off_colour
        img = np.full((1024, 1024, 3), (0.9, 0.45, 0.42), np.float32)
        img[:, 512:] *= 0.6                       # shaded hair
        img[300:360, 300:360] = (0.13, 0.13, 0.2)  # the suit
        img[700:702, :] = 0.05                    # an ink line
        off = _off_colour(img, np.ones(img.shape[:2], bool))
        self.assertTrue(off[305:355, 305:355].all())
        self.assertFalse(off[:, 520:].any())
        self.assertFalse(off[600:, :].any())

    def test_dark_brown_on_hair_is_found(self):
        from hy3dgen.production import _off_colour
        img = np.full((1024, 1024, 3), (0.9, 0.45, 0.42), np.float32)
        img[300:360, 300:360] = (0.27, 0.13, 0.12)  # hair blended with a dark suit: right hue, far too dark
        off = _off_colour(img, np.ones(img.shape[:2], bool))
        self.assertTrue(off[305:355, 305:355].all())
        self.assertFalse(off[600:, :].any())

    def test_arm_pushes_hair_only_backwards(self):
        from hy3dgen.rigging.hair import _behind
        back = np.array([0, 0, -1.])
        p = np.array([[0, 0, .05], [0, 0, -.3], [.5, 0, 0]])  # in front of the arm, behind it, beside it
        need = _behind(p, np.array([0, .5, 0]), np.array([0, -.5, 0]), back, 0.1)
        self.assertAlmostEqual(need[0], 0.15)
        self.assertTrue((need[1:] < 0).all())

    @unittest.skipUnless(sys.platform == 'darwin', 'uses the JavaScript engine of macOS')
    def test_rig_viewer_knows_bone_names_without_colon(self):
        # three.js drops the colon of "mixamorig:Hips"; the page then found no joint and nothing moved
        import subprocess
        with open(os.path.join(os.path.dirname(__file__), '..', 'assets', 'rig-viewer-template.html')) as f:
            page = f.read()
        code = page[page.index('const MIXAMO'):]
        start = code.index('function canonical')
        code = code[:code.index('\n}', start) + 2]
        names = ['mixamorig:LeftArm', 'mixamorigLeftArm', 'mixamorigHips', 'L_UpperArm']
        out = subprocess.run(['osascript', '-l', 'JavaScript', '-e', code + f'\n{names}.map(canonical).join(" ")'],
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.split(), ['L_UpperArm', 'L_UpperArm', 'Hips', 'L_UpperArm'])

    def test_mitten_hand_gets_thumb_and_finger_bones(self):
        from hy3dgen.rigging.skeleton import Skeleton, add_mitten_fingers, count_fingers
        from skimage.measure import marching_cubes
        h = 0.005
        grid = np.stack(np.meshgrid(np.arange(-.06, .06, h), np.arange(.26, .6, h), np.arange(-.06, .13, h),
                                    indexing='ij'), -1)

        def rod(a, b, r):
            a, b = np.array(a), np.array(b)
            t = np.clip(((grid - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            return np.linalg.norm(grid - a - t[..., None] * (b - a), axis=-1) - r
        sdf = np.minimum(rod([0, .55, 0], [0, .33, 0], .035), rod([0, .48, 0], [0, .38, .09], .015))
        verts, faces, _, _ = marching_cubes(sdf, 0)
        V, F, n, names, pos = [], [], 0, ['Hips'], [[0, 1., 0]]
        for s, k in ((1, 'L'), (-1, 'R')):
            hand = trimesh.Trimesh(verts * h + grid[0, 0, 0] + [s * .5, 0, 0], faces, process=False)
            V.append(hand.vertices)
            F.append(hand.faces + n)
            n += len(hand.vertices)
            names += [f'{k}_Hand', f'{k}_Hand_end']
            pos += [[s * .5, .52, 0], [s * .5, .31, 0]]
        V, F = np.concatenate(V), np.concatenate(F)
        sk = Skeleton(names, [-1, 0, 1, 0, 3], np.array(pos), [False, False, True, False, True], [(1, 2), (3, 4)],
                      rig_type='humanoid', meta={'height': 2.0})
        self.assertLess(max(count_fingers(sk, V, F)), 4)
        out = add_mitten_fingers(sk, V, F)
        self.assertIsNotNone(out)
        self.assertGreater(out.positions[out.index('L_Thumb_end')][2], 0.05)
        self.assertLess(abs(out.positions[out.index('L_Middle_end')][2]), 0.02)
        # the leg next to the hand is not a thumb
        for i, x in enumerate((.5, -.5)):
            leg = trimesh.creation.cylinder(radius=.08, height=.3).subdivide_to_size(.006).apply_transform(
                trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])).apply_translation([x, .45, -.14])
            F = np.r_[F, leg.faces + len(V)]
            V = np.r_[V, leg.vertices]
        beside = add_mitten_fingers(sk, V, F)
        np.testing.assert_allclose(beside.positions, out.positions, atol=0.01)

    def test_open_hand_gets_five_finger_chains(self):
        from hy3dgen.rigging.skeleton import Skeleton, add_mitten_fingers
        from skimage.measure import marching_cubes
        h = 0.004
        grid = np.stack(np.meshgrid(np.arange(-.05, .05, h), np.arange(.22, .6, h), np.arange(-.08, .14, h),
                                    indexing='ij'), -1)

        def rod(a, b, r):
            a, b = np.array(a), np.array(b)
            t = np.clip(((grid - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            return np.linalg.norm(grid - a - t[..., None] * (b - a), axis=-1) - r
        depth = {'Index': .045, 'Middle': .015, 'Ring': -.015, 'Pinky': -.045}
        palm = np.minimum.reduce([rod([0, .55, 0], [0, .42, 0], .03), rod([0, .42, -.045], [0, .42, .045], .02)]
                                 + [rod([0, .42, z], [0, .28, z], .009) for z in depth.values()])
        verts, faces, _, _ = marching_cubes(np.minimum(palm, rod([0, .5, 0], [0, .44, .1], .012)), 0)
        V, F, n, names, pos = [], [], 0, ['Hips'], [[0, 1., 0]]
        for s, k in ((1, 'L'), (-1, 'R')):
            V.append(verts * h + grid[0, 0, 0] + [s * .5, 0, 0])
            F.append(faces + n)
            n += len(verts)
            names += [f'{k}_Hand', f'{k}_Hand_end']
            pos += [[s * .5, .54, 0], [s * .5, .27, 0]]
        sk = Skeleton(names, [-1, 0, 1, 0, 3], np.array(pos), [False, False, True, False, True], [(1, 2), (3, 4)],
                      rig_type='humanoid', meta={'height': 2.0})
        out = add_mitten_fingers(sk, np.concatenate(V), np.concatenate(F))
        self.assertTrue(out.meta['include_fingers'])
        for side in 'LR':
            for name, z in depth.items():
                for part in ('1', '2', 'end'):
                    self.assertLess(abs(out.positions[out.index(f'{side}_{name}_{part}')][2] - z), 0.01)
        # the web between two fingers follows both of them, further down each finger is on its own
        from hy3dgen.rigging.skinning import tighten_fingers
        a, b = (out.positions[out.index(f'L_{k}_1')] for k in ('Index', 'Middle'))
        ends = [out.positions[out.index(f'L_{k}_end')] - q for k, q in (('Index', a), ('Middle', b))]
        down = [e / np.linalg.norm(e) for e in ends]
        H = 2.0
        web = (a + down[0] * .01 * H + b + down[1] * .01 * H) / 2
        side = np.array([a + down[0] * .03 * H, b + down[1] * .03 * H])
        pts = np.concatenate([[web + [0, 0, 1e-4], web - [0, 0, 1e-4]], side, [[0, 0, 0], [0, H, 0]]])
        i, w = tighten_fingers(pts, out, np.tile([out.index('L_Hand'), 0, 1, 2], (len(pts), 1)),
                               np.tile([1., 0, 0, 0], (len(pts), 1)))
        share = lambda q, k: sum(w[q][np.isin(i[q], [out.index(f'L_{k}_{e}') for e in '12'])])
        np.testing.assert_allclose(w.sum(1), 1, atol=1e-5)
        self.assertLess(abs(share(0, 'Index') - share(0, 'Middle')), 0.1)
        self.assertGreater(share(0, 'Index'), 0.1)
        self.assertLess(abs(share(0, 'Index') - share(1, 'Index')), 0.05)  # no jump across the middle
        self.assertGreater(share(2, 'Index'), 0.95)
        self.assertGreater(share(3, 'Middle'), 0.95)
        # the thumb parts from the palm above the wrist joint: it still belongs to the hand
        thumb = np.minimum(rod([0, .54, 0], [0, .50, .1], .012), rod([0, .50, .1], [0, .38, .1], .012))
        verts, faces, _, _ = marching_cubes(np.minimum(palm, thumb), 0)
        V = np.concatenate([verts * h + grid[0, 0, 0] + [x, 0, 0] for x in (.5, -.5)])
        F = np.concatenate([faces, faces + len(verts)])
        for wrist in (.50, .48, .46):
            sk.positions[[1, 3], 1] = wrist
            low = add_mitten_fingers(sk, V, F)
            self.assertTrue(low is not None and low.meta['include_fingers'], wrist)
            for side in 'LR':
                self.assertGreater(low.positions[low.index(f'{side}_Thumb_end')][2], 0.08)
        # the rim of a cuff next to the wrist is no thumb
        rim = np.minimum(rod([0, .56, 0], [0, .56, -.058], .018), rod([0, .56, -.058], [0, .50, -.058], .018))
        verts, faces, _, _ = marching_cubes(np.minimum.reduce([palm, rim, rod([0, .5, 0], [0, .44, .1], .012)]), 0)
        V = np.concatenate([verts * h + grid[0, 0, 0] + [x, 0, 0] for x in (.5, -.5)])
        F = np.concatenate([faces, faces + len(verts)])
        sk.positions[[1, 3], 1] = .54
        cuff = add_mitten_fingers(sk, V, F)
        self.assertTrue(cuff.meta['include_fingers'])
        for side in 'LR':
            self.assertGreater(cuff.positions[cuff.index(f'{side}_Thumb_end')][2], 0.08)

    def test_elbow_bends_at_the_joint_only(self):
        from hy3dgen.rigging.skeleton import Skeleton
        from hy3dgen.rigging.skinning import tighten_hinges
        names = ['Hips', 'L_UpperArm', 'L_LowerArm', 'L_Hand', 'L_Hand_end']
        sk = Skeleton(names, [-1, 0, 1, 2, 3], np.array([[0, 0, 0], [0, 1, 0], [0, .7, 0], [0, .4, 0], [0, .2, 0.]]),
                      [False] * 4 + [True], [], rig_type='humanoid', meta={})
        V = np.array([[0, y, 0] for y in np.linspace(0, 2, 201)])
        idx, w = np.tile([1, 2, 0, 3], (201, 1)), np.tile([.45, .45, .1, 0], (201, 1))
        i, out = tighten_hinges(V, sk, idx, w)
        share = lambda j: (out * (i == j)).sum(1)
        np.testing.assert_allclose(out.sum(1), 1, atol=1e-5)
        np.testing.assert_allclose(share(0), .1, atol=1e-5)  # other bones keep their part
        self.assertAlmostEqual(share(1)[78], .9, places=4)   # a little above the elbow: upper arm only
        self.assertAlmostEqual(share(2)[62], .9, places=4)
        self.assertAlmostEqual(share(2)[70], .45, places=2)  # half way in the joint itself
        self.assertAlmostEqual(share(3)[34], .9, places=4)

    def test_dense_toe_does_not_turn_the_foot(self):
        from hy3dgen.rigging.motions import _leg_fit
        names, parents = ['L_UpperLeg', 'R_UpperLeg', 'L_LowerLeg', 'L_Foot'], [-1, -1, 0, 2]
        pos = np.array([[.13, .95, 0], [-.13, .95, 0], [.16, .5, 0], [.2, .08, 0]])
        rng = np.random.default_rng(1)
        foot = np.c_[rng.uniform(-.06, .06, 500) + .2, rng.uniform(0, .05, 500), rng.uniform(-.05, .2, 500)]
        toe = np.c_[rng.uniform(.0, .02, 700) + .2, rng.uniform(0, .02, 700), rng.uniform(.2, .21, 700)]
        for V in (foot, np.r_[foot, toe + [.03, 0, 0]], np.r_[foot, toe - [.06, 0, 0]]):
            fit = _leg_fit(V, np.full((len(V), 1), 3), np.ones((len(V), 1)), names, parents, pos, 'L')
            self.assertLess(abs(np.degrees(fit[2])), 4)

    def test_loose_front_locks_get_their_own_chains(self):
        from hy3dgen.rigging.hair import LOCK_SWING, build, clearance, simulate
        names = ['Hips', 'Spine', 'Chest', 'Neck', 'Head', 'Head_end', 'L_UpperLeg', 'R_UpperLeg']
        pos = np.array([[0, 1, 0], [0, 1.1, 0], [0, 1.25, 0], [0, 1.45, 0], [0, 1.55, 0], [0, 1.8, 0], [.1, .9, 0],
                        [-.1, .9, 0]], float)
        parents = [-1, 0, 1, 2, 3, 4, 0, 0]
        body = trimesh.creation.box((.3, 1.8, .2)).subdivide_to_size(.03)
        body.apply_translation((0, .9, 0))
        sheet = trimesh.creation.box((.4, .6, .03)).subdivide().subdivide().subdivide().subdivide()
        sheet.apply_translation((0, 1.4, -.2))
        parts = [body, sheet]
        for x in (.11, -.11):
            lock = trimesh.creation.box((.03, .4, .03)).subdivide().subdivide().subdivide().subdivide()
            lock.apply_translation((x, 1.4, .125))
            parts.append(lock)
        m = trimesh.util.concatenate(parts)
        part = np.repeat(np.arange(4), [len(q.vertices) for q in parts])
        idx = np.argmin(np.linalg.norm(m.vertices[:, None] - pos[None], axis=2), 1)
        idx[part > 0] = 4
        rig = build(m.vertices, m.faces, idx[:, None], np.ones((len(idx), 1)), names, parents, pos, part > 0)
        first = {rig['names'][c[0]] for c in rig['chains']}
        self.assertTrue({'Hair_FrontLLock_1', 'Hair_FrontRLock_1'} <= first)
        np.testing.assert_allclose(rig['joint_weights'].sum(1), 1, atol=1e-6)
        for k, label in ((2, 'FrontLLock'), (3, 'FrontRLock')):  # nothing else moves a lock, and it moves nothing else
            mine = np.array([n == 'Head' or label in n for n in rig['names']])
            own = np.array([label in n for n in rig['names']])
            on = part == k
            self.assertTrue(((rig['joint_weights'] < 1e-6) | mine[rig['joint_indices']])[on].all())
            self.assertFalse(((rig['joint_weights'] > 1e-6) & own[rig['joint_indices']])[~on].any())
            tip = on & (m.vertices[:, 1] < 1.22)
            self.assertGreater((rig['joint_weights'] * own[rig['joint_indices']]).sum(1)[tip].min(), .99)
        # shaken hard, a lock stays near its shape and out of the chest
        rig['clearance'] = clearance(rig, m.vertices)
        frames, J = 30, len(names)
        T = np.tile(np.asarray(pos)[None], (frames, 1, 1))
        T += (.1 * np.sin(np.linspace(0, 6 * np.pi, frames)))[:, None, None] * np.array([1, 1, 1.])
        R = simulate(rig, np.tile(np.eye(3), (frames, J, 1, 1)), T, 1.8, -1.0)
        for c, ids in enumerate(rig['chains']):
            if 'Lock' in rig['names'][ids[0]]:
                G, x = np.tile(np.eye(3), (frames, 1, 1)), np.zeros((frames, 3))
                for j in range(len(ids) - 1):
                    G = G @ R[:, c, j]
                    angle = np.degrees(np.arccos(np.clip((np.trace(G, axis1=1, axis2=2) - 1) / 2, -1, 1)))
                    self.assertLess(angle.max(), LOCK_SWING[j] + 1)
                    x += G @ (rig['positions'][ids[j + 1]] - rig['positions'][ids[j]])
                rest = rig['positions'][ids[-1]] - rig['positions'][ids[0]]
                self.assertGreater((x[:, 2] - rest[2]).min(), -.012)
                self.assertGreater(np.linalg.norm(x - rest, axis=1).max(), .005)

    def test_running_feet_point_ahead_and_fists_close(self):
        from hy3dgen.rigging.motions import _close_hand, _leg_fit, _straight_leg, run_pose, world_transforms
        names, parents, pos = ['Hips'], [-1], [[0, 1, 0]]

        def add(name, parent, p):
            names.append(name)
            parents.append(names.index(parent))
            pos.append(p)
        for side, s in (('L', 1), ('R', -1)):
            add(f'{side}_UpperLeg', 'Hips', [.13 * s, .95, 0])
            add(f'{side}_LowerLeg', f'{side}_UpperLeg', [.16 * s, .5, 0])
            add(f'{side}_Foot', f'{side}_LowerLeg', [.22 * s, .08, 0])
            add(f'{side}_Hand', 'Hips', [.5 * s, 1, 0])
            for f, z in (('Index', .03), ('Middle', .01), ('Ring', -.01), ('Pinky', -.03)):
                for part, y in (('1', .92), ('2', .88), ('end', .84)):
                    add(f'{side}_{f}_{part}', f'{side}_Hand' if part == '1' else names[-1], [.5 * s, y, z])
            for part, p in (('1', [.46 * s, .97, .04]), ('2', [.45 * s, .94, .05]), ('end', [.44 * s, .91, .06])):
                add(f'{side}_Thumb_{part}', f'{side}_Hand' if part == '1' else names[-1], p)
        pos = np.array(pos, float)
        rng = np.random.default_rng(0)
        for side, s in (('L', 1), ('R', -1)):
            foot = names.index(f'{side}_Foot')
            along = rng.uniform(-.05, .2, 400)  # the toes point 20 degrees outwards and spread
            wide = rng.uniform(-1, 1, 400) * (.03 + .2 * np.clip(along, 0, 1))
            a = np.radians(20) * s
            V = np.c_[wide * np.cos(a) + along * np.sin(a) + .22 * s, rng.uniform(0, .05, 400),
                      along * np.cos(a) - wide * np.sin(a)]
            fit = _leg_fit(V, np.full((400, 1), foot), np.ones((400, 1)), names, parents, pos, side)
            self.assertAlmostEqual(np.degrees(fit[2]) * s, -20, delta=3)
            for t in (0, .2, .45, .7):
                pose = run_pose(t)[0]
                R = np.tile(np.eye(3), (len(names), 1, 1))
                _straight_leg(R, names, side, fit, pose, np.eye(3))
                _close_hand(R, names, pos, side, 88)
                G, T = world_transforms(pos, parents, R, np.zeros(3))
                toes = G[foot] @ [np.sin(a), 0, np.cos(a)]
                self.assertLess(abs(toes[0]), .06)
                self.assertLess(T[foot][0] * s, .13)  # under the body, not out to the side
                hand = names.index(f'{side}_Hand')
                for f in ('Index', 'Middle', 'Ring', 'Pinky'):
                    root, tip = T[names.index(f'{side}_{f}_1')], T[names.index(f'{side}_{f}_end')]
                    self.assertLess(np.linalg.norm(tip - T[hand]), np.linalg.norm(root - T[hand]) + .02)
                    self.assertGreater((root - tip)[0] * s, .02)  # into the palm

    def test_arm_fused_to_chest_keeps_its_line(self):
        from hy3dgen.rigging.skeleton import _straighten_fused_top
        y = np.arange(0.5, 0.0, -0.01)
        true = np.stack([0.2 + 0.3 * (0.5 - y), y, np.full_like(y, 0.05)], 1)
        traced = true.copy()
        traced[:12, 2] = 0.17  # upper slices see the chest
        line, sh = _straighten_fused_top(traced, np.array([0.1, 0.55, 0.17]), 0, 2, 1.0)
        self.assertLess(np.abs(line - true).max(), 0.005)
        self.assertAlmostEqual(sh[2], 0.05, places=3)
        same, sh2 = _straighten_fused_top(true, np.array([0.1, 0.55, 0.05]), 0, 2, 1.0)
        np.testing.assert_allclose(same, true)
        np.testing.assert_allclose(sh2, [0.1, 0.55, 0.05])

    def test_chin_is_found_from_the_profile(self):
        from hy3dgen.rigging.hair import _chin_height
        y = np.arange(0.5, 1.0, 0.002)
        face = np.stack([np.zeros_like(y), y, np.where(y > 0.82, 0.12, 0.06)], 1)
        for forward in (1.0, -1.0):
            chin = _chin_height(face * [1, 1, forward], 0.0, 0.8, 0.88, 1.0, forward)
            self.assertAlmostEqual(chin, 0.82, delta=0.012)
        flat = face * [1, 1, 0]
        self.assertEqual(_chin_height(flat, 0.0, 0.8, 0.88, 1.0, 1.0), 0.88)

    def test_limb_on_the_wrong_side_fails_the_rig(self):
        import torch
        import trimesh
        from hy3dgen.rigging import AutoRigger
        from hy3dgen.rigging.validate import validate_rig
        parts = [trimesh.creation.capsule(height=h, radius=r).apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])).apply_translation(c) for h, r, c in (
            (0.4, 0.14, (0, 1.2, 0)), (0.1, 0.1, (0, 1.65, 0)), (0.6, 0.07, (0.1, 0.5, 0)), (0.6, 0.07, (-0.1, 0.5, 0)),
            (0.6, 0.045, (0.27, 1.1, 0)), (0.6, 0.045, (-0.27, 1.1, 0)))]
        m = trimesh.util.concatenate(parts)
        r = AutoRigger(device='cpu')(m, rig_type='humanoid')
        sk = r.skeleton
        a, b = sk.index('L_LowerArm'), sk.index('R_LowerArm')
        sk.positions[[a, b]] = sk.positions[[b, a]]
        rep = validate_rig(sk, np.asarray(m.vertices), np.asarray(m.faces), np.asarray(r.joint_indices),
                           np.asarray(r.joint_weights), torch.device('cpu'))
        self.assertFalse(rep['pass'])
        self.assertFalse(rep['checks']['limb_sides']['pass'])

    def test_seams_are_not_holes(self):
        self.assertTrue(check_printability(seam_split(self.mesh))['print_ready'])

    def test_retopology_hits_target_and_stays_closed(self):
        out, _ = run_retopology(seam_split(self.mesh), 2000)
        self.assertLessEqual(len(out.faces), 2000)
        self.assertTrue(check_printability(out)['print_ready'])

    def test_adaptive_retopology_has_no_crack(self):
        out, stats = adaptive_head_retopology(self.mesh, 1500, 1500)
        self.assertTrue(check_printability(out)['print_ready'])
        self.assertLess(stats['after_faces'], 3200)

    def test_geodesic_goes_around_walls(self):
        occ = np.ones((5, 5, 1), bool)
        occ[2, :4] = False
        seeds = np.full((1, occ.sum()), np.inf)
        seeds[0, 0] = 0
        end = [tuple(i) for i in np.argwhere(occ)].index((4, 0, 0))
        self.assertAlmostEqual(float(solve(occ, seeds)[0, end]), 4 * 1.4142 + 4, places=3)  # up to the gap and back down

    def test_skeleton_centre_ignores_vertex_density(self):
        from hy3dgen.rigging.skeleton import build_humanoid_skeleton

        def limb(x, y0, y1, r, n):
            t, y = np.random.default_rng(0).random((2, n))
            return np.stack([x + r * np.cos(6.283 * t), y0 + y * (y1 - y0), r * np.sin(6.283 * t)], 1)

        body = np.concatenate([limb(.13, 0, .9, .08, 9000), limb(-.13, 0, .9, .08, 3000), limb(0, .85, 1.8, .16, 6000),
                               limb(.35, .8, 1.4, .05, 2000), limb(-.35, .8, 1.4, .05, 2000)])
        sk = build_humanoid_skeleton(body, include_fingers=False)
        self.assertLess(abs(sk.positions[sk.names.index('Hips'), 0]), 0.02)

    def test_hair_chains_swing_and_stay_above_the_floor(self):
        from hy3dgen.rigging.hair import build
        from hy3dgen.rigging.motions import add_hair_motion
        names = ['Hips', 'Spine', 'Chest', 'Neck', 'Head', 'Head_end', 'L_UpperLeg', 'R_UpperLeg']
        pos = np.array([[0, 1, 0], [0, 1.1, 0], [0, 1.25, 0], [0, 1.45, 0], [0, 1.55, 0], [0, 1.8, 0], [.1, .9, 0],
                        [-.1, .9, 0]], float)
        parents = [-1, 0, 1, 2, 3, 4, 0, 0]
        body = trimesh.creation.box((.3, 1.8, .2)).subdivide().subdivide().subdivide().subdivide()
        body.apply_translation((0, .9, 0))
        sheet = trimesh.creation.box((.4, .6, .03)).subdivide().subdivide().subdivide().subdivide()
        sheet.apply_translation((0, 1.4, -.2))
        m = trimesh.util.concatenate([body, sheet])
        hair = np.arange(len(m.vertices)) >= len(body.vertices)
        idx = np.argmin(np.linalg.norm(m.vertices[:, None] - pos[None], axis=2), 1)
        idx[hair] = 4
        w = np.ones((len(idx), 1))
        rig = build(m.vertices, m.faces, idx[:, None], w, names, parents, pos, hair)
        self.assertGreaterEqual(len(rig['chains']), 3)
        np.testing.assert_allclose(rig['joint_weights'].sum(1), 1, atol=1e-6)
        clips, report = solve_clips(m.vertices, rig['faces'], idx[:, None], w, pos, parents, names, contact=~hair)
        clips, report = add_hair_motion(rig, m.vertices, rig['faces'], clips, report)
        j = rig['chains'][0, 1]
        self.assertGreater(np.abs(clips['jump'][0][:, j] - np.eye(3)).max(), 0.05)
        np.testing.assert_allclose(clips['run'][0][0], clips['run'][0][-1], atol=1e-6)
        self.assertLess(report['roll']['hair_below_floor_pct'], report['roll']['hair_below_floor_pct_rigid'])
        # roots go where the head goes, but the loose ends are held above the floor
        from hy3dgen.rigging.motions import skin
        V, (R, T), lead = np.asarray(m.vertices), clips['roll'], rig['joint_weights'].argmax(1)[:, None]
        loose = np.isin(np.take_along_axis(rig['joint_indices'], lead, 1)[:, 0], rig['chains'][:, 1:])
        sunk = max((V[~rig['hanging'], 1].min() - skin(V[loose], rig['joint_indices'][loose], rig['joint_weights'][loose],
                                                       rig['positions'], rig['parents'], R[f], T[f])[:, 1]).max()
                   for f in range(len(R)))
        self.assertLess(sunk, 0.008 * np.ptp(V[:, 1]))
        self.assertIsNone(build(m.vertices, m.faces, idx[:, None], w, names, parents, pos, np.zeros_like(hair)))

    def test_overlapping_strands_move_together(self):
        from hy3dgen.rigging.hair import _move_as_one
        g = np.stack(np.meshgrid(np.arange(0, .3, .01), np.arange(0, .3, .01), [0, .012, .5], indexing='ij'), -1)
        layer = np.tile(np.arange(3), g.shape[0] * g.shape[1])
        W = np.eye(3)[layer]                       # every layer follows a bone of its own
        out = _move_as_one(g.reshape(-1, 3), W, 2.0)
        np.testing.assert_allclose(out.sum(1), 1)
        self.assertLess(np.abs(out[layer == 0] - out[layer == 1]).max(), 0.25)  # layers that touch
        np.testing.assert_allclose(out[layer == 2], W[layer == 2])              # hair far away is left alone

    def test_corner_folding_over_its_island_gets_its_own_texture(self):
        # A strip whose last triangle bends back and covers a far one with its tip, by less than a tenth of its size.
        import ast
        from types import SimpleNamespace as N
        path = os.path.join(os.path.dirname(__file__), '..', 'hy3dgen', 'production', 'blender_worker.py')
        tree = ast.parse(open(path, encoding='utf-8').read())
        f = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'split_uv_overlaps']
        space = dict(np=np, bpy=None, edit_mesh=lambda *a: None)
        exec(compile(ast.Module(f, []), path, 'exec'), space)

        def moved(tip):
            pts = np.array([[0, 0], [20, 0], [20, 20], [0, 20], [40, 0], [40, 20], [30, 40], tip,
                            [-20, 0], [-20, 20]], float) / 64 + .35
            faces = [(0, 1, 2, 3), (1, 4, 5, 2), (2, 5, 6), (2, 6, 7), (8, 0, 3, 9)]
            loops, at = [v for q in faces for v in q], 0
            polys = []
            for q in faces:
                polys.append(N(loop_indices=range(at, at + len(q))))
                at += len(q)
            uv = pts[loops].astype(np.float32).ravel()

            class Data(list):
                def foreach_get(self, name, out):
                    out[:] = uv if name == 'uv' else loops

                def foreach_set(self, name, v):
                    uv[:] = v
            me = N(loops=Data(loops), polygons=polys, update=lambda: None,
                   uv_layers=N(active=N(data=Data(loops))))
            return space['split_uv_overlaps'](N(data=me), 64)
        self.assertEqual(moved([10, 40]), 0)   # beside the strip
        self.assertEqual(moved([5, 16]), 0)    # over a face it shares a corner with: the colours meet there anyway
        self.assertEqual(moved([-2, 19]), 1)   # the tip lies on the far face

    def test_slivers_do_not_tilt_the_light_and_edges_stay_sharp(self):
        import ast, math
        path = os.path.join(os.path.dirname(__file__), '..', 'hy3dgen', 'production', 'blender_worker.py')
        tree = ast.parse(open(path, encoding='utf-8').read())
        space = dict(np=np, math=math)
        exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef)
                                 and n.name == 'corner_normals'], []), path, 'exec'), space)
        # a large floor quad, a low step of 40 degrees along its edge, and a wall standing on another edge
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [1.008, 0, .0067], [1.008, 1, .0067],
                      [0, 1, 1], [1, 1, 1]], float)
        faces = [(0, 1, 2, 3), (1, 4, 5, 2), (3, 2, 7, 6)]
        loops = np.array([c for f in faces for c in f])
        n = space['corner_normals'](v, loops, np.array([0, 4, 8, 12]), 50.0)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-9)
        self.assertGreater(n[:4, 2].min(), 0.999)               # the floor stays flat beside the step
        self.assertGreater(n[4:8][[0, 3], 2].min(), 0.999)      # and the step joins it smoothly
        np.testing.assert_allclose(n[8:], [[0, -1, 0]] * 4, atol=1e-9)  # the wall keeps its own light
        soft = space['corner_normals'](v, loops, np.array([0, 4, 8, 12]), 180.0)
        self.assertLess(soft[3, 2], 0.8)                        # without the limit the corner is rounded
        np.testing.assert_allclose(space['corner_normals'](v, loops, np.array([0, 4, 8, 12]), 50.0, chunk=5), n)

    def test_unseen_texture_is_filled_along_the_surface(self):
        # Two balls share an atlas: a blue one with an unseen side, next to it a red one.
        import xatlas
        from hy3dgen.surface_inpaint import _raster, surface_inpaint
        a = trimesh.creation.icosphere(subdivisions=4)
        both = trimesh.util.concatenate([a, a.copy().apply_translation([3, 0, 0])])
        vmap, faces, uv = xatlas.parametrize(both.vertices, both.faces)
        pos, size = both.vertices[vmap], 512
        fid, bary = _raster((np.c_[uv[:, 0], 1 - uv[:, 1]] * (size - 1))[faces].astype(float), size, size)
        inside = fid >= 0
        b = np.dstack([bary, 1 - bary.sum(-1)])[inside]
        p = (pos[faces[fid[inside]]] * b[..., None]).sum(1)
        red, blue = np.array([1, 0, 0.]), np.array([0, 0, 1.])
        want = np.where(p[:, :1] > 1.5, red, blue)
        trust = np.zeros((size, size), np.float32)
        trust[inside] = np.where((p[:, 0] < 1.5) & (p[:, 2] < -0.2), 0, 1)
        tex = np.zeros((size, size, 3), np.float32)
        tex[inside] = want
        tex[trust == 0] = 0.5
        # A red sliver on the blue ball, on the border of the unseen side and seen only at a glance.
        stain = np.zeros((size, size), bool)
        stain[inside] = (p[:, 0] < 1.5) & (np.linalg.norm(p - [0.98, 0, -0.17], axis=1) < 0.07)
        tex[stain & (trust > 0)] = red
        trust[stain & (trust > 0)] = 0.1
        out = surface_inpaint(tex, trust, pos, faces, uv, faces, max_stain=2e-3)
        self.assertLess(np.abs(out[inside] - want).max(), 0.02)
        self.assertGreater(out[~inside].max(-1).min(), 0.9)  # gutters are padded

    def test_every_view_lands_on_its_own_side(self):
        from PIL import Image
        from hy3dgen.texgen.utils.front_projection import project_views_onto_mesh
        box = trimesh.creation.box((1, 2, 0.6))
        for _ in range(3):
            box = box.subdivide()
        box.unmerge_vertices()
        n = int(np.ceil(np.sqrt(len(box.faces))))
        cell = np.stack(np.divmod(np.arange(len(box.faces)), n), 1)[:, None] / n
        uv = (cell + np.array([[.1, .1], [.9, .1], [.1, .9]]) / n).reshape(-1, 2)
        box.visual = trimesh.visual.TextureVisuals(uv, material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new('RGB', (1024, 1024), 'white')))
        shade = {'front': (200, 0, 0), 'back': (0, 200, 0), 'left': (0, 0, 200), 'right': (200, 0, 200)}
        views = {}
        for k, c in shade.items():  # the right half of every picture is darker
            a = np.zeros((200, 100, 4), np.uint8)
            a[..., :3], a[..., 3] = c, 255
            a[:, 50:, :3] //= 2
            views[k] = Image.fromarray(a)
        out = project_views_onto_mesh(box, views)
        tex = np.asarray(out.visual.material.baseColorTexture).astype(int)
        p, m = out.triangles_center, out.face_normals
        u = out.visual.uv[out.faces].mean(1)
        got = tex[((1 - u[:, 1]) * 1023).round().astype(int), (u[:, 0] * 1023).round().astype(int)]
        # view -> (outward normal, direction that is the right-hand side of the picture)
        for k, (normal, right) in {'front': ((0, 0, 1), (1, 0, 0)), 'back': ((0, 0, -1), (-1, 0, 0)),
                                   'left': ((1, 0, 0), (0, 0, -1)), 'right': ((-1, 0, 0), (0, 0, 1))}.items():
            side = m @ np.array(normal) > 0.99
            r = p @ np.array(right)
            for half, div in ((r > 0.1, 2), (r < -0.1, 1)):
                err = np.abs(got[side & half] - np.array(shade[k]) // div).max()
                self.assertLess(err, 30, (k, div))

    def test_inverted_baked_normals_are_flattened(self):
        from hy3dgen.production import _repair_normals
        img = np.full((256, 256, 3), (170, 128, 247), np.uint8)
        img[100:120, 100:120] = (128, 200, 40)  # points into the surface
        out = _repair_normals(img)
        self.assertGreater(out[..., 2].min(), 240)
        np.testing.assert_array_equal(out[:50], img[:50])  # good detail is untouched

    def test_part_names(self):
        for name, part in {'mixamorig:LeftHandIndex1': 'left_hand', 'RightFoot': 'right_foot', 'L_UpperArm': 'left_arm',
                           'mixamorig:RightUpLeg': 'right_leg', 'Head': 'head', 'Spine': 'torso'}.items():
            self.assertEqual(joint_part(name), part)

    def test_clips_stay_on_the_ground(self):
        names = ['Hips', 'L_UpperLeg', 'L_LowerLeg', 'R_UpperLeg', 'R_LowerLeg', 'Head']
        parents = [-1, 0, 1, 0, 3, 0]
        pos = np.array([[0, 1, 0], [.1, .9, 0], [.1, .5, 0], [-.1, .9, 0], [-.1, .5, 0], [0, 1.6, 0]], float)
        m = trimesh.creation.box((.4, 1.8, .2)).subdivide().subdivide()
        m.apply_translation((0, .9, 0))
        idx = np.argmin(np.linalg.norm(m.vertices[:, None] - pos[None], axis=2), 1)[:, None]
        clips, _ = solve_clips(m.vertices, m.faces, idx, np.ones((len(idx), 1)), pos, parents, names)
        self.assertEqual(set(clips), set(CLIPS))
        self.assertGreater(clips['jump'][1][:, 1].max(), 0.4)
        np.testing.assert_allclose(clips['run'][0][0], clips['run'][0][-1])
        np.testing.assert_allclose(clips['roll'][0][-1], np.tile(np.eye(3), (len(names), 1, 1)), atol=1e-6)

    def test_side_picture_is_moved_onto_the_modelled_ear_piece(self):
        import cv2
        from hy3dgen.texgen.utils.view_align import align

        def drawing(x):
            img = np.full((800, 400, 4), 255, np.uint8)
            img[..., :3] = 200
            for r, c in ((40, 30), (28, 240), (12, 60)):
                cv2.circle(img, (x, 300), r, (c, c, c, 255), -1)
            return img
        relief = drawing(180)[..., :3].astype(np.float32) / 255
        mx, my = align(drawing(194), relief, np.ones((800, 400), bool), [(130, 250, 230, 350)])
        self.assertAlmostEqual(float(mx[300, 180]), 194, delta=2)
        self.assertAlmostEqual(float(my[300, 180]), 300, delta=2)
        self.assertAlmostEqual(float(mx[700, 200]), 200, delta=1)  # far away nothing moves

    def test_stained_strand_is_found_in_a_shredded_atlas(self):
        from hy3dgen.production import _off_colour
        n = 64  # every face owns a 4x4 block with a margin; neighbouring faces are far apart in the atlas
        order = np.random.default_rng(0).permutation(n * n)
        fid = np.full((8 * n, 8 * n), -1)
        for k in range(16):
            fid[2 + k // 4::8, 2 + k % 4::8] = order.reshape(n, n)
        faces = np.arange(n * n)[:, None] + np.arange(3)  # a strip: face k touches k-1 and k+1
        img = np.where((fid < 1000)[..., None], [0.15, 0.15, 0.2], [0.95, 0.5, 0.48])
        off = _off_colour(img, fid >= 0, fid, faces)
        self.assertGreater(off[(fid >= 0) & (fid < 980)].mean(), 0.98)
        self.assertFalse(off[fid > 1020].any())

    @unittest.skipUnless(find_blender(), 'needs Blender')
    def test_retopology_keeps_every_strand_and_picks_the_better_try(self):
        from hy3dgen.production import _retopo
        from skimage import measure
        g = np.mgrid[-1:1:120j, -1:1:120j, -1:1:120j]
        d = np.sqrt((g ** 2).sum(0)) - 0.45
        for x in np.linspace(-0.4, 0.4, 7):  # strands of 5 % thickness hanging side by side
            y = np.clip(g[1], -0.95, 0)
            d = np.minimum(d, np.sqrt((g[0] - x) ** 2 + (g[1] - y) ** 2 + (g[2] + 0.35) ** 2) - 0.05)
        v, f, _, _ = measure.marching_cubes(d, 0, gradient_direction='descent')
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, 'm.glb')
            m = trimesh.Trimesh(v, f)
            self.assertGreater(m.volume, 0)
            m.export(src)
            rep = _retopo(tmp, source=src, target_quads=6000)
            low = np.load(os.path.join(tmp, 'low.npz'))
        self.assertLess(rep['lost_surface_pct'], 1)
        self.assertEqual(rep['low']['boundary_edges'], 0)
        self.assertEqual(trimesh.Trimesh(low['vertices'], low['faces']).euler_number, m.euler_number)

    def test_retopology_leaves_modelled_parts_alone(self):
        from hy3dgen.production import _retopo
        body = trimesh.creation.icosphere(subdivisions=5, radius=0.8)
        part = trimesh.creation.torus(0.2, 0.05, major_sections=24, minor_sections=8)
        part.apply_translation([0, 0, 1.2])
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, 'm.glb')
            trimesh.util.concatenate([body, part]).export(src)
            rep = _retopo(tmp, source=src, target_quads=4000, keep_parts=True)
            low = np.load(os.path.join(tmp, 'low.npz'))
        self.assertEqual(rep['parts_kept'], 1)
        self.assertEqual(rep['low']['boundary_edges'], 0)
        v = low['vertices']
        kept = v[v[:, 2] > 0.95]
        self.assertEqual(len(kept), len(part.vertices))
        self.assertLess(cKDTree(part.vertices).query(kept)[0].max(), 1e-5)

    def test_retopology_prefers_the_try_without_webs(self):
        from unittest import mock
        from hy3dgen import production
        # lost, extra: the second loses least but has grown a web, such as an arm fused to the body
        scores = {1000: (3.0, 0.5), 930: (0.5, 6.0), 1050: (1.5, 0.6)}

        def fake(work, target_quads, thicken, **job):
            lost, extra = scores.get(target_quads, (9.0, 9.0))
            with open(os.path.join(work, 'who.txt'), 'w') as f:
                f.write(str(target_quads))
            return {'method': 'quadriflow', 'lost_surface_pct': lost, 'extra_surface_pct': extra}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(production, '_retopo_once', fake):
            rep = production._retopo(tmp, target_quads=1000, keep_parts=True)
            with open(os.path.join(tmp, 'who.txt')) as f:
                self.assertEqual(f.read(), '1050')
            self.assertEqual(os.listdir(tmp), ['who.txt'])
        self.assertEqual((rep['lost_surface_pct'], rep['extra_surface_pct']), (1.5, 0.6))
        self.assertIn((0.5, 6.0), rep['tries'])

    @unittest.skipUnless(find_blender(), 'needs Blender')
    def test_surface_score_sees_a_web_between_two_limbs(self):
        import ast
        import json
        import subprocess
        from hy3dgen import production
        with open(production._WORKER, encoding='utf-8') as f:
            tree = ast.parse(f.read())
        funcs = [ast.unparse(n) for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name in ('tri_arrays', 'lost_surface')]
        self.assertEqual(len(funcs), 2)
        limbs = [trimesh.creation.box((0.3, 0.3, 2)).apply_translation((x, 0, 0)) for x in (-0.4, 0.4)]
        web = trimesh.creation.box((0.5, 0.02, 1))
        apart, fused = [trimesh.util.concatenate(m).subdivide().subdivide().subdivide() for m in (limbs, limbs + [web])]
        with tempfile.TemporaryDirectory() as tmp:
            script, out = os.path.join(tmp, 's.py'), os.path.join(tmp, 'out.json')
            with open(script, 'w', encoding='utf-8') as f:
                f.write('import bpy, json\nimport numpy as np\n' + '\n'.join(funcs) + f"""
def obj(v, f):
    m = bpy.data.meshes.new('m')
    m.from_pydata(v, [], f)
    m.update()
    return bpy.data.objects.new('m', m)
a = obj({apart.vertices.tolist()}, {apart.faces.tolist()})
b = obj({fused.vertices.tolist()}, {fused.faces.tolist()})
json.dump([lost_surface(a, b, 2.0), lost_surface(b, a, 2.0)], open({out!r}, 'w'))
""")
            p = subprocess.run([find_blender(), '-b', '--factory-startup', '--python-exit-code', '1', '-P', script],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, (p.stdout + p.stderr)[-2000:])
            with open(out) as f:
                lost, extra = json.load(f)
        self.assertLess(lost, 0.1)
        self.assertAlmostEqual(extra, 100 * web.area / fused.area, delta=1.5)


@unittest.skipUnless(find_blender(), 'Blender not installed')
class Pipeline(unittest.TestCase):
    def test_pack(self):
        with tempfile.TemporaryDirectory() as d:
            r = build_production_asset(trimesh.creation.capsule(height=2, radius=.5, count=[48, 48]), d,
                                       target_quads=1000, texture_size=256)
            self.assertGreater(r['low']['quad_pct'], 95)
            self.assertTrue(r['print']['watertight'])
            for f in ('model.glb', 'model.fbx', 'model.usdz', 'model.obj', 'model_LOD3.glb', 'model_print.3mf'):
                self.assertGreater(os.path.getsize(os.path.join(d, f)), 500, f)
            self.assertTrue(trimesh.load(os.path.join(d, 'model_print.3mf'), force='mesh').is_watertight
                            if _has_lxml() else True)


def _has_lxml():
    try:
        import lxml  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == '__main__':
    unittest.main()
