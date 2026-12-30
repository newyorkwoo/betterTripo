"""python -m unittest tests.test_trellis2   (the engine itself is not needed)"""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import trimesh
from PIL import Image

from hy3dgen import trellis2
from hy3dgen.rigging import Skeleton, fix_joints_inside
from hy3dgen.rigging.presets import symmetrize_skeleton


def box(size, at):
    m = trimesh.creation.box(size)
    m.apply_translation(at)
    return m.subdivide().subdivide()


class Engine(unittest.TestCase):
    def test_views_are_chosen_and_weighted(self):
        im = Image.new('RGBA', (4, 4))
        self.assertEqual(trellis2.pick_views({'left': im, 'right': im, 'front': im, 'back': im}),
                         (['front', 'back', 'right'], [2.0, 1.0, 1.0]))
        self.assertEqual(trellis2.pick_views({'front': im, 'back': None}), (['front'], [2.0]))
        with self.assertRaises(ValueError):
            trellis2.pick_views({})

    def test_missing_engine_says_how_to_get_it(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(trellis2.available(d))
            with self.assertRaisesRegex(RuntimeError, 'setup.sh'):
                trellis2.generate({'front': Image.new('RGBA', (4, 4))}, root=d)

    def test_picture_with_background_is_refused(self):
        with mock.patch.object(trellis2, 'missing', return_value=[]), self.assertRaisesRegex(ValueError, 'background'):
            trellis2.generate({'front': Image.new('RGB', (4, 4))})

    def test_failed_program_reports_its_last_words(self):
        import sys
        seen = []
        code = "print('STEP 0.50 half way'); print('out of paper'); raise SystemExit(3)"
        with self.assertRaisesRegex(RuntimeError, 'out of paper'):
            trellis2._run([sys.executable, '-c', code], lambda f, m: seen.append((f, m)), 0, 0.8)
        self.assertEqual(seen, [(0.4, 'TRELLIS.2: half way')])

    def test_raw_surface_is_closed_and_stays_closed(self):
        from hy3dgen.trellis2.remesh import close, reduce
        rng = np.random.default_rng(0)
        m = trimesh.creation.icosphere(subdivisions=5, radius=0.4)
        f = m.faces[rng.random(len(m.faces)) > 0.002].copy()  # pinholes
        flip = rng.random(len(f)) < 0.5                       # random winding
        f[flip] = f[flip][:, ::-1]
        out = close(m.vertices.view(np.ndarray), f, 256)
        self.assertTrue(out.is_watertight)
        self.assertAlmostEqual(out.volume / m.volume, 1, delta=0.05)  # solid, facing outwards
        small = reduce(out, 2000)
        self.assertTrue(small.is_watertight)
        self.assertLessEqual(len(small.faces), 2000)
        self.assertAlmostEqual(float(np.ptp(small.vertices, axis=0).max()), 2, delta=0.02)


class Rig(unittest.TestCase):
    def body(self):
        """Torso and two legs that do not touch; the hips were placed in the gap between the thighs."""
        m = trimesh.util.concatenate([box((.5, .8, .3), (0, .4, 0)), box((.2, 1, .2), (-.2, -.52, 0)),
                                      box((.2, 1, .2), (.2, -.52, 0))])
        s = Skeleton(names=['Hips', 'L_UpperLeg', 'R_UpperLeg'], parents=[-1, 0, 0],
                     positions=np.array([[0, -.05, 0], [.2, -.1, 0], [-.2, -.1, 0.]]), is_end=[False] * 3,
                     segments=[(0, 1)], rig_type='humanoid', meta={'lateral_axis': 0, 'height': 2.0})
        return m, s

    def test_hips_between_the_legs_go_up_not_into_a_thigh(self):
        m, s = self.body()
        moved = fix_joints_inside(s, torch.tensor(m.vertices, dtype=torch.float32), torch.tensor(m.faces))
        self.assertEqual(moved, ['Hips'])
        self.assertAlmostEqual(s.positions[0, 0], 0, places=5)
        self.assertGreater(s.positions[0, 1], 0)
        self.assertLess(s.positions[0, 1], .15)

    def test_one_shifted_joint_does_not_move_the_limbs(self):
        _, s = self.body()
        s.positions[0, 0] = .2
        before = s.positions[1:].copy()
        symmetrize_skeleton(s)
        np.testing.assert_allclose(s.positions[1:], before, atol=1e-9)

    def test_winding_number_of_many_points_in_small_batches(self):
        from hy3dgen.rigging import skinning
        m = trimesh.creation.icosphere(subdivisions=5)  # 20480 faces: 819 points per batch
        p = np.random.default_rng(0).uniform(-1.2, 1.2, (3000, 3))
        p = p[np.abs(np.linalg.norm(p, axis=1) - 1) > .02]
        w = skinning.winding_number(torch.tensor(p, dtype=torch.float32), torch.tensor(m.vertices, dtype=torch.float32),
                                    torch.tensor(m.faces))
        np.testing.assert_array_equal(w.abs().numpy() > .5, np.linalg.norm(p, axis=1) < 1)

    def test_hair_on_a_sleeve_does_not_run_down_to_the_hand(self):
        from hy3dgen.rigging.skinning import hair_voxels
        occ = torch.zeros((60, 140, 40), dtype=torch.bool)
        y, x, z = np.meshgrid(np.arange(140), np.arange(60), np.arange(40), indexing='xy')
        ball = (x - 15) ** 2 + (y - 120) ** 2 + (z - 20) ** 2 < 12 ** 2
        arm = ((x - 40) ** 2 + (z - 20) ** 2 < 5.5 ** 2) & (y > 40) & (y < 95)
        arm |= (x > 31) & (x < 37) & (abs(z - 20) < 2) & (y > 30) & (y < 97)  # a thin seam down the sleeve
        hand = (abs(x - 40) < 7) & (abs(z - 20) < 3) & (y > 15) & (y <= 42)
        hand |= (x > 31) & (x < 41) & (abs(z - 20) < 2) & (y > 28) & (y < 36)
        strand = (abs(z - 20) < 2) & (abs(y - 118 + 1.6 * (x - 20)) < 3) & (x > 20) & (x < 37)
        occ |= torch.from_numpy(ball | arm | hand | strand)
        s = Skeleton(names=['Head', 'Head_end', 'L_UpperArm', 'L_LowerArm', 'L_Hand', 'L_Hand_end'],
                     parents=[-1, 0, -1, 2, 3, 4], is_end=[False, True, False, False, False, True],
                     positions=np.array([[15, 112, 20], [15, 131, 20], [40, 92, 20], [40, 68, 20], [40, 42, 20],
                                         [40, 16, 20.]]), segments=[(0, 1), (2, 3), (3, 4), (4, 5)], rig_type='humanoid')
        hair = hair_voxels(occ, torch.zeros(3), 1.0, s).numpy()
        self.assertGreater(hair[strand & ~arm].mean(), .9)
        self.assertEqual(hair[hand].sum(), 0)


class Drawing(unittest.TestCase):
    def test_only_the_surface_behind_a_near_edge_is_distrusted(self):
        from hy3dgen.texgen.utils.front_projection import _behind_edge
        depth = np.zeros((100, 100), np.float32)
        depth[:, 40:60] = 1  # an arm in front of the leg
        out = _behind_edge(depth, np.ones_like(depth, bool), 100, 0.05, 0.5)
        self.assertFalse(out[:, 40:60].any())
        self.assertTrue(out[:, 36:40].all() and out[:, 60:64].all())
        self.assertFalse(out[:, :30].any() or out[:, 70:].any())


if __name__ == '__main__':
    unittest.main()
