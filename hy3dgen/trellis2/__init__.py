"""Optional shape engine: Microsoft TRELLIS.2 (MIT), installed separately with ``hy3dgen/trellis2/setup.sh``.

It needs other package versions than this project and most of its memory only for a few minutes, so both the
generator and the clean-up run as programs of their own. When they end, all their memory is free again.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = ('TRELLIS.2-4B/pipeline.json',
           'TRELLIS.2-4B/ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors',
           'TRELLIS.2-4B/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors',
           'TRELLIS.2-4B/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors',
           'TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16.safetensors',
           'TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors',
           'dinov3/model.safetensors')
_ONE = threading.Lock()  # two generations at once would not fit in memory
HINT = 'Install it with: bash hy3dgen/trellis2/setup.sh'


def home():
    return os.path.abspath(os.path.expanduser(os.environ.get('TRELLIS2_HOME') or '~/.cache/hy3dgen/trellis2'))


def _python(root):
    return os.path.join(root, 'trellis-mac', '.venv', 'bin', 'python')


def missing(root=None):
    """What still has to be installed, as a list of paths; empty when the engine can run."""
    root = root or home()
    need = [_python(root), os.path.join(root, 'trellis-mac', 'TRELLIS.2', 'trellis2')]
    need += [os.path.join(root, 'weights', w) for w in WEIGHTS]
    return [p for p in need if not os.path.exists(p)]


def available(root=None):
    return not missing(root)


def pick_views(images):
    """The pictures worth their time, front first, and how much each one counts.

    A second side view shows the same character mirrored: it costs a minute and adds nothing.
    """
    names = [n for n in ('front', 'back') if images.get(n) is not None]
    names += [n for n in ('right', 'left') if images.get(n) is not None][:1]
    if not names:
        raise ValueError('no picture given')
    return names, [2.0 if n == 'front' else 1.0 for n in names]


def _run(cmd, progress=None, base=0.0, share=1.0, cwd=None):
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV')}
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env,
                         cwd=cwd)
    tail, steps = [], []
    try:
        for line in p.stdout:
            line = line.rstrip()
            if line.startswith('STEP '):
                _, done, text = line.split(' ', 2)
                steps.append(text)
                if progress:
                    progress(base + share * float(done), 'TRELLIS.2: ' + text)
            elif line and 'it/s' not in line and 's/it' not in line:
                tail = (tail + [line])[-15:]
        if p.wait():
            raise RuntimeError('TRELLIS.2 stopped: ' + '\n'.join(tail[-6:]))
    finally:
        if p.poll() is None:  # the app was interrupted: do not leave gigabytes of model running
            p.kill()
            p.wait()
    return steps, tail


def generate(images, seed=42, resolution=1024, faces=100000, progress=None, root=None):
    """``images``: {'front': RGBA picture, 'back': ..., 'left': ..., 'right': ...}, background already removed.

    Returns a closed trimesh, two units along its longest side, y up, front towards +z, and a report.
    """
    import trimesh
    root = root or home()
    lack = missing(root)
    if lack:
        raise RuntimeError(f'TRELLIS.2 is not installed ({len(lack)} parts missing, first: {lack[0]}). {HINT}')
    names, weights = pick_views(images)
    for n in names:
        im = images[n]
        if im.mode != 'RGBA' or im.getchannel('A').getextrema()[0] > 250:
            raise ValueError(f'the {n} picture still has its background')
    with _ONE, tempfile.TemporaryDirectory() as tmp:
        files = []
        for n in names:
            files.append(os.path.join(tmp, n + '.png'))
            images[n].save(files[-1])
        raw, out = os.path.join(tmp, 'raw.glb'), os.path.join(tmp, 'closed.glb')
        cmd = [_python(root), os.path.join(HERE, 'worker.py'), *files, '--home', root, '--out', raw,
               '--resolution', str(int(resolution)), '--seed', str(int(seed) % (1 << 31)),
               '--weights', *map(str, weights)]
        steps, _ = _run(cmd, progress, 0, 0.88)
        if progress:
            progress(0.9, 'TRELLIS.2: closing the surface')
        project = os.path.dirname(os.path.dirname(HERE))
        _run([sys.executable, '-m', 'hy3dgen.trellis2.remesh', raw, out, '--faces', str(int(faces)),
              '--resolution', str(min(int(resolution), 1024))], cwd=project)
        mesh = trimesh.load(out, force='mesh', process=False)
    return mesh, {'engine': 'TRELLIS.2', 'resolution': int(resolution), 'views': dict(zip(names, weights)),
                  'faces': int(len(mesh.faces)), 'closed': bool(mesh.is_watertight), 'steps': steps}


def main():
    import argparse
    from PIL import Image
    ap = argparse.ArgumentParser(description='Pictures (background removed) to a closed mesh with TRELLIS.2')
    for n in ('front', 'back', 'left', 'right'):
        ap.add_argument('--' + n, required=n == 'front')
    ap.add_argument('--out', required=True)
    ap.add_argument('--resolution', type=int, default=1024, choices=[512, 1024, 1536])
    ap.add_argument('--faces', type=int, default=100000)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    ims = {n: Image.open(getattr(a, n)) for n in ('front', 'back', 'left', 'right') if getattr(a, n)}
    mesh, report = generate(ims, a.seed, a.resolution, a.faces, lambda f, m: print(f'{100 * f:3.0f}% {m}', flush=True))
    mesh.export(a.out)
    print(json.dumps(report))
