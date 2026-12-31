"""One-click production assets from any generated or uploaded mesh.

    python -m hy3dgen.production model.glb --out asset_pack --rig humanoid

Quad retopology, high-to-low PBR baking, LODs, body-part separation, rigging, print-ready
STL/3MF and engine formats (GLB, FBX, USDZ, OBJ). Everything runs locally; Blender does the heavy lifting.
"""
import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import trimesh

_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blender_worker.py')
FORMATS = ('glb', 'fbx', 'usdz', 'obj', 'stl', '3mf')
PART_KEYS = (('hand', ('hand', 'thumb', 'index', 'middle', 'ring', 'pinky', 'little', 'wrist', 'finger')),
             ('foot', ('foot', 'toe', 'ankle')),
             ('arm', ('arm', 'shoulder', 'elbow', 'clavicle')),
             ('leg', ('leg', 'knee', 'thigh', 'calf', 'shin')),
             ('head', ('head', 'neck', 'eye', 'jaw', 'hair')))


def find_blender():
    for c in (os.environ.get('BLENDER_PATH'), shutil.which('blender'),
              '/Applications/Blender.app/Contents/MacOS/Blender'):
        if c and os.path.exists(c):
            return c
    return None


def _run_blender(stage, work, timeout=900, **job):
    exe = find_blender()
    if exe is None:
        raise RuntimeError('Blender 4.2+ is required. Install it or set BLENDER_PATH to its executable.')
    report = os.path.join(work, f'{stage}_report.json')
    cfg = os.path.join(work, f'{stage}_job.json')
    with open(cfg, 'w', encoding='utf-8') as f:
        json.dump(dict(job, stage=stage, work_dir=work, report=report), f)
    p = subprocess.run([exe, '-b', '--factory-startup', '--python-exit-code', '1', '-P', _WORKER, '--', cfg],
                       capture_output=True, text=True, timeout=timeout)
    if p.returncode or not os.path.exists(report):
        raise RuntimeError(f'Blender stage "{stage}" failed:\n{(p.stdout + p.stderr)[-2500:]}')
    with open(report, encoding='utf-8') as f:
        return json.load(f)


def _retopo_once(work, **job):
    """QuadriFlow can loop forever on some inputs: give each repair resolution its own time limit."""
    for res in (None, 400, 300, 450, 200):
        try:
            rep = _run_blender('retopo', work, timeout=120, resolutions=[res], **job)
        except subprocess.TimeoutExpired:
            continue
        if 'quadriflow' in rep['method']:
            return rep
    return _run_blender('retopo', work, timeout=120, resolutions=[], **job)


def _retopo(work, target_quads, **job):
    """Make a few and keep the most faithful one.

    QuadriFlow now and then ruins a patch, depending on the exact count. Puffing up thin parts saves strands that
    overlap, but on simple shapes it only takes faces away from the rest."""
    tries = ((1.0, True), (0.93, True), (1.0, False))
    if job.get('keep_parts'):  # the body alone is what can go wrong, and it does so by chance
        tries += ((1.05, True), (0.88, True), (0.97, True), (1.1, True), (0.9, True), (1.02, True))
    dirs = [os.path.join(work, f'retopo{i}') for i in range(len(tries))]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

    def run(d, how):
        try:
            return _retopo_once(d, target_quads=int(how[0] * target_quads), thicken=how[1], **job)
        except Exception as e:  # one good result is enough
            return e
    with ThreadPoolExecutor(3) as pool:
        reps = list(pool.map(run, dirs, tries))
    good = [i for i, r in enumerate(reps) if not isinstance(r, Exception)]
    if not good:
        raise reps[0]
    best = min(good, key=lambda i: ('quadriflow' not in reps[i]['method'],
                                    reps[i]['lost_surface_pct'] + reps[i]['extra_surface_pct']))
    reps[best]['tries'] = [(reps[i]['lost_surface_pct'], reps[i]['extra_surface_pct']) for i in good]
    shutil.copytree(dirs[best], work, dirs_exist_ok=True)
    for d in dirs:
        shutil.rmtree(d)
    return reps[best]


def joint_part(name):
    """Map a joint name (Mixamo, Unity or L_/R_ style) to a body part."""
    n = name.split(':')[-1].lower()
    side = 'left' if n.startswith(('left', 'l_')) or n.endswith('_l') else \
        'right' if n.startswith(('right', 'r_')) or n.endswith('_r') else ''
    for part, keys in PART_KEYS:
        if any(k in n for k in keys):
            return part if part == 'head' or not side else f'{side}_{part}'
    return 'torso'


def _canonical_names(names, preset):
    from ..rigging.presets import PRESET_MAPS
    back = {v: k for k, v in PRESET_MAPS.get(preset, {}).items()}
    return [back.get(n, n) for n in names]


def _preset_names(names, preset):
    from ..rigging.presets import PRESET_MAPS
    return [PRESET_MAPS.get(preset, {}).get(n, n) for n in names]


def _hair_rig(res, preset):
    """Hair chains on top of a finished humanoid rig, or None when the hair is short."""
    from dataclasses import replace
    from ..rigging.hair import build, hair_mask
    V, F, sk = np.asarray(res.mesh.vertices), np.asarray(res.mesh.faces), res.skeleton
    names = _canonical_names(sk.names, preset)
    pos = np.asarray(sk.positions)
    toe, foot = pos[names.index('L_Toe_end')], pos[names.index('L_Foot')]
    return build(V, F, np.asarray(res.joint_indices), np.asarray(res.joint_weights), names, sk.parents, pos,
                 hair_mask(V, F, replace(sk, names=names)), forward=1.0 if toe[2] >= foot[2] else -1.0)


def _validate_final(res, preset, faces, hair):
    """Pose tests on what is delivered: cutting the hair free also removes the spots where it stuck to the body."""
    from dataclasses import replace
    import torch
    from ..rigging.validate import validate_rig
    J = len(res.skeleton.names)
    home = list(range(len(hair['parents'])))
    for j in range(J, len(home)):  # hair bones follow the body joint they hang from
        home[j] = home[hair['parents'][j]]
    idx, w = np.array(home)[hair['joint_indices']], np.asarray(hair['joint_weights'])
    sk = replace(res.skeleton, names=_canonical_names(res.skeleton.names, preset))
    return validate_rig(sk, res.mesh.vertices, faces, idx, w, torch.device('cpu'))['checks']['pose_tests']


def _rig_low(work, rig_type, preset, clips):
    from ..rigging import AutoRigger
    d = np.load(os.path.join(work, 'low.npz'))
    mesh = trimesh.Trimesh(d['vertices'], d['faces'], process=False)
    res, cut_file = AutoRigger()(mesh, rig_type=rig_type, skeleton_preset=preset), None
    if rig_type == 'humanoid' and not res.report['pass']:
        # usually an arm fused to the hip or hair: cut the contact open and bind again
        cut = AutoRigger(separate_contacts=True)(mesh, rig_type=rig_type, skeleton_preset=preset)
        if cut.report['pass']:
            res, cut_file = cut, True  # written below, together with the hair cut
    idx, w = np.asarray(res.joint_indices), np.asarray(res.joint_weights)
    data = dict(names=np.array(res.skeleton.names), parents=np.array(res.skeleton.parents),
                positions=np.asarray(res.skeleton.positions), joint_indices=idx, joint_weights=w)
    if rig_type == 'humanoid':
        joint_labels = [joint_part(n) for n in res.skeleton.names]
        labels = sorted(set(joint_labels))
        lut = np.array([labels.index(x) for x in joint_labels])
        score = np.zeros((len(w), len(labels)))
        for k in range(w.shape[1]):
            np.add.at(score, (np.arange(len(w)), lut[idx[:, k]]), w[:, k])
        data.update(vertex_labels=score.argmax(1), label_names=np.array(labels))
    report, hair = {}, None
    if rig_type == 'humanoid':
        hair = _hair_rig(res, preset)
        if hair:
            data.update(names=np.array(_preset_names(hair['names'], preset)), parents=np.array(hair['parents']),
                        positions=hair['positions'], joint_indices=hair['joint_indices'],
                        joint_weights=hair['joint_weights'])
        report['hair_chains'] = len(hair['chains']) if hair else 0
    faces = hair['faces'] if hair else np.asarray(res.mesh.faces)
    if cut_file or (hair and hair['cut_faces']):
        from ..rigging.hair import drop_crumbs
        faces = drop_crumbs(np.asarray(res.mesh.vertices), faces, (d['vertices'], d['faces']))
        cut_file = os.path.join(work, 'cut.npz')
        np.savez(cut_file, vertices=np.asarray(res.mesh.vertices), faces=faces,
                 hair=hair['hair'] if hair else np.zeros(len(res.mesh.vertices), bool))
    checks = {k: bool(v['pass']) for k, v in res.report['checks'].items()}
    if hair and not checks['pose_tests']:
        poses = _validate_final(res, preset, faces, hair)
        checks['pose_tests'] = bool(poses['pass'])
        report['failed_joints'] = [n for n, v in poses['joints'].items() if not v['pass']]
    if rig_type == 'humanoid' and clips:
        from ..rigging.motions import FPS, add_hair_motion, solve_clips
        solved, report['clips'] = solve_clips(res.mesh.vertices, faces, idx, w, res.skeleton.positions,
                                              res.skeleton.parents, _canonical_names(res.skeleton.names, preset), clips,
                                              contact=~hair['hanging'] if hair else None)
        if hair:
            solved, _ = add_hair_motion(hair, res.mesh.vertices, faces, solved, report['clips'])
        data.update(clip_names=np.array(list(solved)), fps=FPS)
        for name, (R, T) in solved.items():
            data[f'clip_{name}_R'], data[f'clip_{name}_T'] = R, T
    out = os.path.join(work, 'rig.npz')
    np.savez(out, **data)
    return out, cut_file, {**report, 'contacts_cut': cut_file is not None, 'pass': all(checks.values()), 'num_joints': len(data['names']),
                 'checks': checks,
                 'warnings': res.report['warnings']}


def write_3mf(path, vertices, faces):
    """Minimal 3MF (millimetres), readable by Bambu Studio, PrusaSlicer and Cura."""
    v = ''.join(f'<vertex x="{x:.5f}" y="{y:.5f}" z="{z:.5f}"/>' for x, y, z in vertices)
    t = ''.join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in faces)
    head = '<?xml version="1.0" encoding="UTF-8"?>'
    model = (f'{head}<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources><object id="1" type="model"><mesh><vertices>{v}</vertices><triangles>{t}</triangles>'
             '</mesh></object></resources><build><item objectid="1"/></build></model>')
    types = (f'{head}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    rels = (f'{head}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', types)
        z.writestr('_rels/.rels', rels)
        z.writestr('3D/3dmodel.model', model)


def _export_print(work, out_dir, formats, height_mm):
    d = np.load(os.path.join(work, 'print.npz'))
    v = d['vertices'].astype(np.float64)  # Blender space: Z-up, as slicers expect
    v -= [*(v[:, :2].min(0) + v[:, :2].max(0)) * 0.5, v[:, 2].min()]
    v *= height_mm / max(v[:, 2].max(), 1e-9)
    m = trimesh.Trimesh(v, d['faces'], process=False)
    files = {}
    if 'stl' in formats:
        files['model_print.stl'] = os.path.join(out_dir, 'model_print.stl')
        m.export(files['model_print.stl'])
    if '3mf' in formats:
        files['model_print.3mf'] = os.path.join(out_dir, 'model_print.3mf')
        write_3mf(files['model_print.3mf'], m.vertices, m.faces)
    return files, {'triangles': len(m.faces), 'watertight': bool(m.is_watertight), 'height_mm': height_mm,
                   'size_mm': [round(float(x), 1) for x in m.extents]}


def _repair_normals(rgb, min_z=0.3):
    """On strands thinner than the bake cage a ray can hit the far side, which bakes a normal that
    points into the surface and shades black. Such texels go back to the smooth low-poly normal."""
    import cv2
    bad = (rgb[..., 2] < (min_z + 1) * 127.5).astype(np.uint8)
    if not bad.any():
        return rgb
    r = max(1, max(rgb.shape[:2]) // 1024)
    bad = cv2.dilate(bad, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    w = np.maximum(cv2.GaussianBlur(bad.astype(np.float32), (0, 0), r), bad)[..., None]
    n = (rgb.astype(np.float32) / 127.5 - 1) * (1 - w) + np.float32([0, 0, 1]) * w
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    fixed = np.clip(np.round((n + 1) * 127.5), 0, 255).astype(np.uint8)
    return np.where(w > 1e-3, fixed, rgb)


def _smooth_jaw(rgb, d, face):
    """Fade the normal map out where jaw and neck meet. Bake rays pick either side of that fold at random, which
    lights the skin in jagged patches; the surface of the low mesh is all the shape the skin has there."""
    import cv2
    from ..surface_inpaint import _raster
    centre, rad = np.asarray(face[0], float), float(face[1])
    centre = centre + [0, -0.5 * rad, -0.45 * rad]
    pos = np.stack([d['vertices'][:, 0], d['vertices'][:, 2], -d['vertices'][:, 1]], 1)  # Blender is Z-up
    near = np.clip((0.95 - np.linalg.norm(pos - centre, axis=1) / rad) / 0.25, 0, 1)
    size, uv = rgb.shape[0], d['uv']
    fid, bary = _raster((np.c_[uv[:, 0], 1 - uv[:, 1]] * (size - 1))[d['uv_faces']].astype(np.float64), size, size)
    f = d['faces'][np.maximum(fid, 0)]
    w = near[f[..., 0]] * bary[..., 0] + near[f[..., 1]] * bary[..., 1] + near[f[..., 2]] * (1 - bary.sum(-1))
    lab = cv2.distanceTransformWithLabels((fid < 0).astype(np.uint8), cv2.DIST_L2, 5,
                                          labelType=cv2.DIST_LABEL_PIXEL)[1]
    share = np.zeros(lab.max() + 1, np.float32)
    share[lab[fid >= 0]] = w[fid >= 0]
    w = share[lab][..., None]  # the gutter goes with its chart, or the seams show as thin lines
    n = (rgb.astype(np.float32) / 127.5 - 1) * (1 - w) + np.float32([0, 0, 1]) * w
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    return np.where(w > 0, np.clip(np.round((n + 1) * 127.5), 0, 255), rgb).astype(np.uint8)


def _off_colour(rgb, hair, fid=None, faces=None):
    """Texels on hair that are painted in some other colour: the drawing had the suit or armour there.

    With ``fid`` (face of every texel) and ``faces`` the decision is also made over the surface, because the
    texture of a strand's tip is cut into pieces too small to tell a stain from an ink line."""
    import cv2
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2LAB)
    light, lab = lab[..., 0], lab[..., 1:]
    main = np.median(lab[hair], axis=0)
    # same hue from shadow to full colour counts as hair, so painted strands and shading stay
    t = np.clip((lab @ main) / max(float(main @ main), 1e-6), 0.5, 1.4)
    vivid = float(np.linalg.norm(main))
    limit = 0.25 * vivid if vivid > 20 else 16  # on coloured hair, black and grey are foreign too
    off = hair & (np.linalg.norm(lab - t[..., None] * main, axis=-1) > limit)
    if vivid > 20:  # the brown where hair and a dark suit were blended
        off |= hair & (light < 0.5 * np.median(light[hair]))
    r = max(1, rgb.shape[0] // 1024)
    disc = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    stain = cv2.morphologyEx(off.astype(np.uint8), cv2.MORPH_OPEN, disc(r))  # ink lines stay
    out = cv2.dilate(stain, disc(2 * r)) > 0
    if fid is not None:
        n = len(faces)
        bad, seen = (np.bincount(fid[m], minlength=n).astype(float) for m in (off, hair))
        corners, nv = faces.ravel(), int(faces.max()) + 1
        for _ in range(3):  # an ink line is thin, so its surroundings outvote it
            bad, seen = (np.bincount(corners, np.repeat(a, 3), nv)[faces].sum(1) for a in (bad, seen))
        stained = bad > 0.4 * np.maximum(seen, 1e-9)
        near = hair & stained[np.maximum(fid, 0)]
        out |= near & (cv2.dilate(off.astype(np.uint8), disc(2 * r)) > 0)
    return out & hair


def _repair_colours(tex, hit, d, hair):
    """Fill missed texels, hair from hair and body from body, and recolour hair that shows the suit."""
    from ..surface_inpaint import _raster, surface_inpaint
    v, f, uv, uv_f = d['vertices'], d['faces'], d['uv'], d['uv_faces']
    size = tex.shape[0]
    fid, _ = _raster((np.c_[uv[:, 0], 1 - uv[:, 1]] * (size - 1))[uv_f].astype(np.float64), size, size)
    on = hair[f].sum(1) >= 2 if hair is not None else np.zeros(len(f), bool)
    out, inside = tex.copy(), fid >= 0
    for part, mine in ((on, True), (~on, False)):
        sel = inside & part[fid]
        good = (hit > 0) & sel
        if mine and good.any():
            good &= ~_off_colour(tex, good, fid, f)
        if good.any() and (sel & ~good).any():
            fill = surface_inpaint(tex, good.astype(np.float32), v, f[part], uv, uv_f[part], keep_seen=True, colours=6)
            out[sel] = fill[sel]
    return surface_inpaint(out, inside.astype(np.float32), v, f, uv, uv_f, keep_seen=True, min_island=0, max_stain=0)


def _repair_maps(work, cut_file=None, face=None, ao_floor=0.35):
    import cv2
    from PIL import Image
    from ..surface_inpaint import surface_inpaint
    Image.MAX_IMAGE_PIXELS = None
    f = os.path.join(work, 'normal.png')
    # Caps closing a cut (collar under the hair, armpits) are out of reach of the bake rays and stay
    # zero in every map, which no real material is; their colours come from around them.
    missed = ~np.any([np.asarray(Image.open(os.path.join(work, f'{n}.png')).convert('L')) > 0
                      for n in ('basecolor', 'roughness', 'metallic')], axis=0)
    d = np.load(os.path.join(work, 'unwrapped.npz'))
    hit = cv2.erode((~missed).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    hair = None
    if cut_file:
        cut = np.load(cut_file)
        if 'hair' in cut and cut['hair'].any():
            from scipy.spatial import cKDTree
            u = d['vertices']  # Blender is Z-up
            near = cKDTree(cut['vertices']).query(np.stack([u[:, 0], u[:, 2], -u[:, 1]], 1), k=2)
            hair = cut['hair'][near[1][:, 0]]
            # where a cut left two vertices in one place, a face takes the side of its other corners
            twin = (near[0][:, 1] < 1e-6) & (cut['hair'][near[1][:, 1]] != hair)
            hair = hair & ~twin
    if hit.any():
        g = os.path.join(work, 'basecolor.png')
        tex = _repair_colours(np.asarray(Image.open(g).convert('RGB'), np.float32) / 255, hit, d, hair)
        Image.fromarray(np.round(tex * 255).astype(np.uint8)).save(g)
        for n, mode in (('roughness', 'L'), ('metallic', 'L')):
            g = os.path.join(work, f'{n}.png')
            tex = np.asarray(Image.open(g).convert('RGB'), np.float32) / 255
            tex = surface_inpaint(tex, hit, d['vertices'], d['faces'], d['uv'], d['uv_faces'], keep_seen=True)
            Image.fromarray(np.round(tex * 255).astype(np.uint8)).convert(mode).save(g)
    normals = _repair_normals(np.asarray(Image.open(f).convert('RGB')))
    if face is not None:
        normals = _smooth_jaw(normals, d, face)
    Image.fromarray(normals).save(f)
    # Faces buried where locks cross bake to pure black; real crevices never need to be that dark.
    f = os.path.join(work, 'ao.png')
    Image.fromarray(np.maximum(np.asarray(Image.open(f).convert('L')), int(ao_floor * 255)).astype(np.uint8)).save(f)


def _pack_orm(work):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    Image.merge('RGB', [Image.open(os.path.join(work, f'{n}.png')).convert('L')
                        for n in ('ao', 'roughness', 'metallic')]).save(os.path.join(work, 'orm.png'))


def _viewer_page(out_dir, glb):
    """A page with the model inside it, so that it also opens with a double click (needs internet once
    for the viewer script)."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, '..', '..', 'assets', 'asset-viewer-template.html'), encoding='utf-8') as f:
        html = f.read()
    with open(glb, 'rb') as f:
        data = base64.b64encode(f.read()).decode()
    page = os.path.join(out_dir, 'asset_view.html')
    with open(page, 'w', encoding='utf-8') as f:
        f.write(html.replace('#src#', 'data:model/gltf-binary;base64,' + data))
    return page


def build_production_asset(source, out_dir, target_quads=10000, texture_size=2048, rig_type='none',
                           skeleton_preset='mixamo', formats=FORMATS, lod_ratios=(0.5, 0.25, 0.1),
                           print_height_mm=150.0, clips=('run', 'jump', 'roll'), make_zip=True, progress=None,
                           clean_texture=False, keep_parts=False):
    """Build the asset pack and return its report. ``source`` is a path or a trimesh object.

    ``clean_texture`` first removes the colour specks of models textured by older versions.
    ``keep_parts`` leaves light closed pieces beside the body, such as modelled locks or ear pieces, as they are."""
    unknown = set(formats) - set(FORMATS)
    if unknown:
        raise ValueError(f'Unknown formats: {sorted(unknown)}')
    say = progress or (lambda frac, msg: None)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    t0, times = time.time(), {}
    with tempfile.TemporaryDirectory(prefix='hy3d_prod_') as work:
        src = source if isinstance(source, str) else None
        if src is None or not src.lower().endswith(('.glb', '.gltf')):
            mesh = trimesh.load(src, force='mesh') if src else source
            src = os.path.join(work, 'source.glb')
            mesh.export(src)
        if clean_texture:
            say(0.02, 'Cleaning the texture')
            from ..texgen.utils.clean_texture import clean_texture as clean
            mesh = clean(trimesh.load(src, force='mesh', process=False))
            src = os.path.join(work, 'cleaned.glb')
            mesh.export(src)
        common = dict(texture_size=int(texture_size))
        if rig_type == 'humanoid':
            from ..face_focus import face_region
            shape = trimesh.load(src, force='mesh', process=False)
            face = face_region(shape.vertices, shape.faces)
            if face is not None:
                common['face'] = [face[0].tolist(), float(face[1])]

        say(0.05, 'Quad retopology')
        t = time.time()
        report = _retopo(work, source=os.path.abspath(src), target_quads=int(target_quads),
                         keep_parts=bool(keep_parts), **common)
        times['retopology'] = time.time() - t

        t = time.time()
        rig_file, cut_file, files = None, None, {}
        if rig_type and rig_type != 'none':
            say(0.35, 'Rigging')
            rig_file, cut_file, report['rig'] = _rig_low(work, rig_type, skeleton_preset, clips)
        times['rig'] = time.time() - t

        say(0.5, 'Baking PBR maps')
        t = time.time()
        with ThreadPoolExecutor(1) as pool:  # print files do not need the maps
            bake = pool.submit(_run_blender, 'bake', work, cage=0.015, ao_samples=16, cut=cut_file, **common)
            print_files, report['print'] = _export_print(work, out_dir, formats, float(print_height_mm))
            report.update(bake.result())
        _repair_maps(work, cut_file, common.get('face'))
        _pack_orm(work)
        times['bake'] = time.time() - t

        say(0.8, 'Exporting')
        t = time.time()
        report.update(_run_blender('export', work, out_dir=out_dir, formats=list(formats), rig=rig_file,
                                   lod_ratios=list(lod_ratios), **common))
        files.update(report.pop('files'))
        files.update(print_files)
        tex_dir = os.path.join(out_dir, 'textures')
        os.makedirs(tex_dir, exist_ok=True)
        for n in ('basecolor', 'normal', 'orm'):
            files[f'textures/{n}.png'] = shutil.copy(os.path.join(work, f'{n}.png'), tex_dir)
        if 'model_rigged.glb' in files or 'model.glb' in files:
            files['asset_view.html'] = _viewer_page(out_dir, files.get('model_rigged.glb') or files['model.glb'])
        times['export'] = time.time() - t
    report['time_sec'] = {k: round(v, 1) for k, v in times.items()}
    report['time_sec']['total'] = round(time.time() - t0, 1)
    report['files'] = files
    with open(os.path.join(out_dir, 'report.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(report, files=sorted(files)), f, indent=2, ensure_ascii=False)
    if make_zip:
        zp = os.path.join(out_dir, 'asset_pack.zip')
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for name in files:
                if name == 'asset_view.html':
                    continue  # repeats model_rigged.glb
                z.write(files[name], name)
            if 'obj' in formats and os.path.exists(os.path.join(out_dir, 'model.mtl')):
                z.write(os.path.join(out_dir, 'model.mtl'), 'model.mtl')
            z.write(os.path.join(out_dir, 'report.json'), 'report.json')
        report['zip'] = zp
    say(1.0, 'Done')
    return report
