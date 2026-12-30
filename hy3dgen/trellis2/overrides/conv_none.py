"""
Pure-PyTorch sparse 3D convolution backend.

Implements submanifold sparse convolution by gathering neighbor features,
applying convolution weights via matrix multiply, and scatter-adding results.
No CUDA extensions needed — works on MPS and CPU.

Slower than flex_gemm/spconv but fully portable.
"""

import math
import torch
import torch.nn as nn
from .. import SparseTensor


def sparse_conv3d_init(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None):
    assert stride == 1 and (padding is None), \
        "Naive implementation only supports submanifold sparse convolution (stride=1, padding=None)"

    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = tuple(kernel_size) if isinstance(kernel_size, (list, tuple)) else (kernel_size,) * 3
    self.stride = tuple(stride) if isinstance(stride, (list, tuple)) else (stride,) * 3
    self.dilation = tuple(dilation) if isinstance(dilation, (list, tuple)) else (dilation,) * 3

    self.weight = nn.Parameter(torch.empty((out_channels, in_channels, *self.kernel_size)))
    if bias:
        self.bias = nn.Parameter(torch.empty(out_channels))
    else:
        self.register_parameter("bias", None)

    torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
    if self.bias is not None:
        fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
        if fan_in != 0:
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    # Match flex_gemm weight layout: (Co, Ci, Kd, Kh, Kw) -> (Co, Kd, Kh, Kw, Ci)
    self.weight = nn.Parameter(self.weight.permute(0, 2, 3, 4, 1).contiguous())


def _neighbours(coords, kernel, dilation):
    """[N, K] index of the voxel at every kernel position; N where there is none."""
    import numpy as np
    c = coords.cpu().numpy().astype(np.int64)
    c[:, 1:] += 64  # room for negative neighbours
    code = lambda q: ((q[:, 0] << 14 | q[:, 1]) << 14 | q[:, 2]) << 14 | q[:, 3]
    key = code(c)
    order = np.argsort(key)
    key = key[order]
    out = []
    for kz in range(kernel[0]):
        for ky in range(kernel[1]):
            for kx in range(kernel[2]):
                o = np.array([0, *((k - n // 2) * d for k, n, d in zip((kz, ky, kx), kernel, dilation))])
                want = code(c + o)
                at = np.minimum(np.searchsorted(key, want), len(key) - 1)
                out.append(np.where(key[at] == want, order[at], len(key)).astype(np.int32))
    return torch.from_numpy(np.stack(out, 1)).to(coords.device)


def sparse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    Co, Kd, Kh, Kw, Ci = self.weight.shape
    cache_key = f'SubMConv3d_neighbours_{Kd}x{Kh}x{Kw}_dilation{self.dilation}'
    nb = x.get_spatial_cache(cache_key)
    if nb is None:
        nb = _neighbours(x.coords, (Kd, Kh, Kw), self.dilation)
        x.register_spatial_cache(cache_key, nb)
    N = x.feats.shape[0]
    w = self.weight.reshape(Co, -1, Ci).permute(1, 2, 0)
    feats = torch.cat([x.feats, x.feats.new_zeros(1, Ci)])
    parts = []
    for i in range(0, N, 1 << 18):  # short kernels: macOS kills GPU work that blocks the screen
        part = 0
        for k in range(w.shape[0]):
            part = part + feats[nb[i:i + (1 << 18), k]] @ w[k]
        parts.append(part)
    out = torch.cat(parts)
    return x.replace(out if self.bias is None else out + self.bias)


def sparse_inverse_conv3d_init(self, *args, **kwargs):
    raise NotImplementedError("SparseInverseConv3d with naive backend is not implemented")


def sparse_inverse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    raise NotImplementedError("SparseInverseConv3d with naive backend is not implemented")
