"""4x upscaling of drawn artwork with Real-ESRGAN's anime model (BSD-3, github.com/xinntao/Real-ESRGAN).

The 18 MB weights are fetched once into ~/.cache/hy3dgen. Without them (offline) ``upscale`` returns None
and the caller falls back to plain resizing. HY3D_NO_UPSCALER=1 switches it off.
"""
import hashlib
import logging
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)
URL = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth'
SHA256 = 'f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da'
PATH = os.path.expanduser('~/.cache/hy3dgen/RealESRGAN_x4plus_anime_6B.pth')


class _Dense(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        for i in range(5):
            setattr(self, f'conv{i + 1}', nn.Conv2d(nf + i * gc, gc if i < 4 else nf, 3, 1, 1))

    def forward(self, x):
        feats = [x]
        for i in range(4):
            feats.append(F.leaky_relu(getattr(self, f'conv{i + 1}')(torch.cat(feats, 1)), 0.2))
        return x + 0.2 * self.conv5(torch.cat(feats, 1))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = _Dense(), _Dense(), _Dense()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class _Net(nn.Module):
    def __init__(self, blocks=6, nf=64):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[_Block() for _ in range(blocks)])
        for n in ('conv_body', 'conv_up1', 'conv_up2', 'conv_hr'):
            setattr(self, n, nn.Conv2d(nf, nf, 3, 1, 1))
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)

    def forward(self, x):
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        for up in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(up(F.interpolate(x, scale_factor=2, mode='nearest')), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), 0.2))


def _weights():
    def good(p):
        with open(p, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest() == SHA256
    if os.path.exists(PATH) and good(PATH):
        return PATH
    import urllib.request
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    tmp = f'{PATH}.{os.getpid()}'
    try:
        with urllib.request.urlopen(URL, timeout=30) as r, open(tmp, 'wb') as f:
            f.write(r.read())
        if not good(tmp):
            raise ValueError('checksum mismatch')
        os.replace(tmp, PATH)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return PATH


@torch.no_grad()
def upscale(rgb, tile=256, pad=16):
    """uint8 HxWx3 -> uint8 4Hx4Wx3, or None when the model is not available."""
    if os.environ.get('HY3D_NO_UPSCALER') == '1':
        return None
    try:
        net = _Net()
        net.load_state_dict(torch.load(_weights(), map_location='cpu', weights_only=True)['params_ema'])
        dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        net = net.eval().to(dev)
        h, w = rgb.shape[:2]
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float() / 255
        x = F.pad(x, (pad,) * 4, mode='replicate')
        out = np.empty((4 * h, 4 * w, 3), np.uint8)
        for y in range(0, h, tile):
            for c in range(0, w, tile):
                th, tw = min(tile, h - y), min(tile, w - c)
                p = net(x[..., y:y + th + 2 * pad, c:c + tw + 2 * pad].to(dev))[0]
                p = p[:, 4 * pad:4 * (pad + th), 4 * pad:4 * (pad + tw)].clamp(0, 1)
                out[4 * y:4 * (y + th), 4 * c:4 * (c + tw)] = (p * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        return out
    except Exception as e:
        logger.warning(f'line-art upscaler not available, using plain resizing: {e}')
        return None
