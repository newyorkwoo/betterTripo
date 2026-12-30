"""TRELLIS.2, geometry only, from one to four views. Runs in the environment made by ``setup.sh``, not in the app's.

The networks are loaded one at a time, so about 6 GB of graphics memory is enough.
"""
import argparse
import gc
import json
import os
import sys
import threading
import time

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
os.environ.update(ATTN_BACKEND='sdpa', SPARSE_ATTN_BACKEND='sdpa', SPARSE_CONV_BACKEND='none', HF_HUB_OFFLINE='1')

ap = argparse.ArgumentParser()
ap.add_argument('images', nargs='+', help='cut out (RGBA) pictures, the front first')
ap.add_argument('--home', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--resolution', type=int, default=1024, choices=[512, 1024, 1536])
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--weights', type=float, nargs='*', help='influence of every picture')
ap.add_argument('--tokens', type=int, default=49152)
a = ap.parse_args()


def leave_with_parent(parent=os.getppid()):
    """If the app is closed or killed, do not go on using gigabytes of memory for a result nobody waits for."""
    while os.getppid() == parent:
        time.sleep(2)
    os._exit(1)


threading.Thread(target=leave_with_parent, daemon=True).start()

sys.path.insert(0, os.path.join(a.home, 'trellis-mac', 'TRELLIS.2'))
sys.path.append(os.path.join(a.home, 'trellis-mac', 'stubs'))
W = os.path.join(a.home, 'weights')

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from trellis2 import models
from trellis2.pipelines import samplers
from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

dev = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
t0 = time.time()


def step(share, text):
    """Lines the app turns into its progress bar."""
    used = torch.mps.driver_allocated_memory() / 1e9 if dev.type == 'mps' else 0
    print(f'STEP {share:.2f} {text} [{time.time() - t0:.0f}s, {used:.1f} GB]', flush=True)


def tidy():
    gc.collect()
    if dev.type == 'mps':
        torch.mps.empty_cache()


with open(os.path.join(W, 'TRELLIS.2-4B', 'pipeline.json')) as fh:
    cfg = json.load(fh)['args']


class OneAtATime(dict):
    def __getitem__(self, name):
        if self.get('_name') != name:
            self.clear()
            tidy()
            p = cfg['models'][name]
            p = p.replace('microsoft/', '') if p.startswith('microsoft') else 'TRELLIS.2-4B/' + p
            super().__setitem__('_model', models.from_pretrained(os.path.join(W, p)).eval())
            super().__setitem__('_name', name)
        return self.get('_model')


class Dino:
    """DINOv3 features, from the openly downloadable copy in timm."""
    image_size = 512

    def __init__(self):
        import timm
        from safetensors.torch import load_file
        self.m = timm.create_model('vit_large_patch16_dinov3.lvd1689m', pretrained=False, num_classes=0,
                                   dynamic_img_size=True)
        self.m.load_state_dict(load_file(os.path.join(W, 'dinov3', 'model.safetensors')), strict=False)
        self.m.norm = torch.nn.Identity()
        self.m.eval()

    def to(self, d):
        self.m.to(d)

    def cpu(self):
        self.m.cpu()

    @torch.no_grad()
    def __call__(self, ims):
        size = (self.image_size,) * 2
        x = torch.stack([torch.from_numpy(np.array(i.convert('RGB').resize(size, Image.LANCZOS)).astype(np.float32)
                                          / 255).permute(2, 0, 1) for i in ims])
        x = (x - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
        h = self.m.forward_features(x.to(dev))
        return F.layer_norm(h, h.shape[-1:])


def blend_views(weights):
    """Every sampling step follows the weighted mean of what the pictures ask for."""
    sampler = samplers.flow_euler.FlowEulerSampler
    single = sampler._inference_model
    weights = np.asarray(weights, float) / np.sum(weights)

    def blended(self, model, x, t, cond=None, **k):
        if not isinstance(cond, list):
            return single(self, model, x, t, cond, **k)
        out = None
        for c, w in zip(cond, weights):
            q = single(self, model, x, t, c, **k) * float(w)
            out = q if out is None else out + q
        return out

    sampler._inference_model = blended


def main():
    p = Trellis2ImageTo3DPipeline()
    p.models, p.low_vram, p._device = OneAtATime(), True, dev
    for n in ('sparse_structure', 'shape_slat'):
        c = cfg[n + '_sampler']
        setattr(p, n + '_sampler', getattr(samplers, c['name'])(**c['args']))
        setattr(p, n + '_sampler_params', c['params'])
    p.shape_slat_normalization = cfg['shape_slat_normalization']
    p.image_cond_model = Dino()
    ims = [p.preprocess_image(Image.open(i)) for i in a.images]
    with torch.no_grad():
        low = [p.get_cond([i], 512) for i in ims]
        high = [p.get_cond([i], 1024) for i in ims]
        del p.image_cond_model
        tidy()
        if len(ims) > 1:
            blend_views(a.weights or [1] * len(ims))
            low, high = ({'cond': [c['cond'] for c in q], 'neg_cond': q[0]['neg_cond']} for q in (low, high))
        else:
            low, high = low[0], high[0]
        step(.05, 'pictures read')
        torch.manual_seed(a.seed)
        coords = p.sample_sparse_structure(low, 32)
        step(.4, 'rough form')
        res = 512
        slat = p.sample_shape_slat(low, p.models['shape_slat_flow_model_512'], coords)
        if a.resolution > 512:
            step(.5, 'coarse shape')
            dec = p.models['shape_slat_decoder'].to(dev)
            dec.low_vram = True
            fine = dec.upsample(slat, upsample_times=4)
            del dec
            res = a.resolution
            while True:
                q = torch.cat([fine[:, :1], ((fine[:, 1:] + .5) / 512 * (res // 16)).int()], 1).cpu().unique(dim=0).to(dev)
                if len(q) < a.tokens or res <= 1024:
                    break
                res -= 128
            slat = p.sample_shape_slat(high, p.models['shape_slat_flow_model_1024'], q)
        step(.95, 'fine shape')
        m = p.decode_shape_slat(slat, res)[0][0]
    v, f = m.vertices.cpu().numpy(), m.faces.cpu().numpy()
    trimesh.Trimesh(np.c_[v[:, 0], v[:, 2], -v[:, 1]], f, process=False).export(a.out)  # y up
    step(1, f'surface with {len(f)} triangles at {res}')


main()
