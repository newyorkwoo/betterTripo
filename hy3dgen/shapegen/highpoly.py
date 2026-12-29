# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

"""
High-poly (multi-million face) decoding for Hunyuan3D shape latents.

The face count of a marching-cubes mesh grows with ``octree_resolution ** 2``.
To reach a face budget such as 2,000,000 faces *natively* (without subdividing a
low-res mesh or decimating), this module:

1. decodes a cheap low-resolution probe mesh to measure how many faces this
   particular shape produces,
2. predicts the octree resolution needed for the target and decodes again
   (repeating if the prediction undershoots),
3. for resolutions above 512 uses a sparse narrow-band decoder that only queries
   the SDF decoder near the surface, so a ~768^3 grid fits in GPU memory.

``face_mode='native'`` never decimates: the result has >= target faces
(as long as ``max_octree_resolution`` allows it).
``face_mode='exact'`` decodes slightly above the target and then trims the
excess with quadric edge collapse so the result has exactly ``target_faces``.
"""

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from einops import repeat

from .models.autoencoders.volume_decoders import VanillaVolumeDecoder, FlashVDMVolumeDecoding
from .utils import logger, synchronize_timer

FACE_MODES = ('native', 'exact')


def _bounds_list(bounds):
    if isinstance(bounds, (int, float)):
        bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]
    return [float(b) for b in bounds]


@torch.no_grad()
def sparse_band_decode(
    latents: torch.Tensor,
    geo_decoder,
    octree_resolution: int,
    bounds=1.01,
    mc_level: float = 0.0,
    num_chunks: int = 200000,
    coarse_resolution: Optional[int] = None,
    enable_pbar: bool = True,
) -> torch.Tensor:
    """Decode a dense (R+1)^3 logit grid, querying the network only near the surface.

    A dense coarse grid (R/2) is decoded first and trilinearly upsampled; every
    coarse cell whose 3x3x3 neighbourhood straddles ``mc_level`` (dilated by one
    cell) is then re-queried at full resolution. Far-away cells keep the
    upsampled coarse value, which has the correct inside/outside sign, so marching
    cubes does not create spurious surfaces (unlike filling them with NaN/-inf).
    """
    from tqdm import tqdm

    assert latents.shape[0] == 1, 'sparse_band_decode supports batch size 1'
    device, dtype = latents.device, latents.dtype
    res = int(octree_resolution)
    coarse = int(coarse_resolution or max(64, res // 2))
    b = _bounds_list(bounds)
    bbox_min = torch.tensor(b[0:3], device=device, dtype=torch.float32)
    bbox_size = torch.tensor(b[3:6], device=device, dtype=torch.float32) - bbox_min

    coarse_grid = VanillaVolumeDecoder()(
        latents, geo_decoder, bounds=b, num_chunks=num_chunks,
        octree_resolution=coarse, enable_pbar=enable_pbar,
    )[0].float()  # (c+1, c+1, c+1)

    occ = (coarse_grid > mc_level).float()[None, None]
    occ_max = F.max_pool3d(occ, 3, 1, 1)
    occ_min = -F.max_pool3d(-occ, 3, 1, 1)
    band_c = (occ_max != occ_min).float()
    band_c = F.max_pool3d(band_c, 3, 1, 1)  # dilate one coarse cell

    size = (res + 1,) * 3
    full = F.interpolate(coarse_grid[None, None], size=size, mode='trilinear', align_corners=True)[0, 0]
    del coarse_grid, occ, occ_max, occ_min
    band = F.interpolate(band_c, size=size, mode='nearest')[0, 0] > 0
    del band_c

    idx = torch.nonzero(band, as_tuple=False)  # (P, 3) int64
    del band
    logger.info(f'Sparse band decoding: {idx.shape[0]:,} of {(res + 1) ** 3:,} grid points '
                f'({100.0 * idx.shape[0] / (res + 1) ** 3:.1f}%) queried at r{res + 1}')

    step = bbox_size / res
    for start in tqdm(range(0, idx.shape[0], num_chunks), desc=f'Sparse Band Decoding [r{res + 1}]',
                      disable=not enable_pbar):
        ii = idx[start:start + num_chunks]
        pts = ii.float() * step + bbox_min
        queries = repeat(pts.to(dtype), 'p c -> b p c', b=1)
        logits = geo_decoder(queries=queries, latents=latents)[0, :, 0].float()
        full[ii[:, 0], ii[:, 1], ii[:, 2]] = logits
    return full[None]


class HighPolyDecoder:
    """Decode Hunyuan3D latents to a mesh with a target face count."""

    def __init__(self, pipeline, max_octree_resolution: int = 768, probe_resolution: int = 128,
                 dense_limit: int = 512, max_attempts: int = 3):
        self.pipeline = pipeline
        self.max_octree_resolution = int(max_octree_resolution)
        self.probe_resolution = int(probe_resolution)
        self.dense_limit = int(dense_limit)
        self.max_attempts = int(max_attempts)

    # ------------------------------------------------------------------ helpers
    @torch.no_grad()
    def _vae_decode(self, latents):
        vae = self.pipeline.vae
        return vae(1. / vae.scale_factor * latents)

    @torch.no_grad()
    def _mesh_at(self, decoded, res, bounds, mc_level, num_chunks, enable_pbar):
        vae = self.pipeline.vae
        res = int(res)
        use_flash = isinstance(vae.volume_decoder, FlashVDMVolumeDecoding)
        with synchronize_timer(f'High-poly decode r{res}'):
            if res > self.dense_limit and not use_flash:
                grid = sparse_band_decode(decoded, vae.geo_decoder, res, bounds=bounds,
                                          mc_level=mc_level, num_chunks=num_chunks, enable_pbar=enable_pbar)
                outputs = vae.surface_extractor(grid, mc_level=mc_level, bounds=bounds, octree_resolution=res)
                del grid
            else:
                outputs = vae.latents2mesh(decoded, bounds=bounds, mc_level=mc_level, num_chunks=num_chunks,
                                           octree_resolution=res, enable_pbar=enable_pbar)
        out = outputs[0]
        if out is None:
            raise RuntimeError(f'Surface extraction failed at octree resolution {res}')
        faces = np.ascontiguousarray(out.mesh_f[:, ::-1])  # same winding fix as export_to_trimesh
        return trimesh.Trimesh(out.mesh_v, faces, process=False)

    @staticmethod
    def _round16(x):
        return int(math.ceil(x / 16.0) * 16)

    # ------------------------------------------------------------------ main
    @torch.no_grad()
    def __call__(self, latents, target_faces: int = 2_000_000, face_mode: str = 'native',
                 bounds=1.01, mc_level: float = 0.0, num_chunks: int = 200000,
                 start_resolution: Optional[int] = None, enable_pbar: bool = True):
        if face_mode not in FACE_MODES:
            raise ValueError(f'face_mode must be one of {FACE_MODES}, got {face_mode}')
        target_faces = int(target_faces)
        info = {'target_faces': target_faces, 'face_mode': face_mode, 'attempts': []}
        decoded = self._vae_decode(latents)

        if start_resolution is None:
            probe = self._mesh_at(decoded, self.probe_resolution, bounds, mc_level, num_chunks, enable_pbar)
            pf = max(len(probe.faces), 1)
            info['attempts'].append({'octree_resolution': self.probe_resolution, 'faces': int(pf), 'probe': True})
            # faces ~ res^2; the 1.03 margin compensates for detail that only shows up at high res
            res = self._round16(self.probe_resolution * math.sqrt(target_faces / pf) * 1.03)
        else:
            res = int(start_resolution)
        res = int(np.clip(res, 64, self.max_octree_resolution))

        mesh = None
        for _ in range(self.max_attempts):
            mesh = self._mesh_at(decoded, res, bounds, mc_level, num_chunks, enable_pbar)
            nf = len(mesh.faces)
            info['attempts'].append({'octree_resolution': res, 'faces': int(nf)})
            logger.info(f'High-poly: octree_resolution={res} -> {nf:,} faces (target {target_faces:,})')
            if nf >= target_faces or res >= self.max_octree_resolution:
                break
            res = int(min(self.max_octree_resolution,
                          max(res + 16, self._round16(res * math.sqrt(target_faces / max(nf, 1)) * 1.02))))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        info['octree_resolution'] = res
        info['native_faces'] = int(len(mesh.faces))

        if face_mode == 'exact' and len(mesh.faces) != target_faces:
            mesh = match_face_count(mesh, target_faces)
        elif len(mesh.faces) < target_faces:
            logger.warning(f'High-poly: reached max_octree_resolution={self.max_octree_resolution} with '
                           f'{len(mesh.faces):,} faces (< {target_faces:,}). Raise --max_octree_resolution '
                           f'or use face_mode="exact".')
        info['final_faces'] = int(len(mesh.faces))
        info['decimated'] = info['final_faces'] < info['native_faces']
        return mesh, info


def match_face_count(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Bring ``mesh`` to exactly ``target_faces`` (subdivide if short, then quadric-trim)."""
    import pymeshlab

    v, f = mesh.vertices, mesh.faces
    while len(f) < target_faces:
        v, f = trimesh.remesh.subdivide(v, f)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(v, dtype=np.float64),
                               face_matrix=np.asarray(f, dtype=np.int32)), 'highpoly')
    if ms.current_mesh().face_number() > target_faces:
        ms.apply_filter(
            "meshing_decimation_quadric_edge_collapse",
            targetfacenum=int(target_faces),
            qualitythr=1.0,
            preserveboundary=True,
            boundaryweight=3,
            preservenormal=True,
            preservetopology=True,
            autoclean=True,
        )
    m = ms.current_mesh()
    v, f = m.vertex_matrix(), m.face_matrix()
    # quadric collapse usually lands a little below the target: split the longest edges to make up the rest
    if len(f) < target_faces:
        v, f = split_longest_edges(v, f, target_faces - len(f))
    if len(f) != target_faces:
        logger.warning(f'match_face_count: got {len(f):,} faces for target {target_faces:,}')
    return trimesh.Trimesh(v, f, process=False)


def split_longest_edges(vertices: np.ndarray, faces: np.ndarray, add_faces: int):
    """Add exactly ``add_faces`` faces by midpoint-splitting the longest edges.

    An interior edge split adds 2 faces, a boundary edge split adds 1. Selected edges never
    share a face, so every split is independent and the surface shape does not change.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if add_faces <= 0:
        return v, f
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 0)
    face_of = np.tile(np.arange(len(f)), 3)
    key = np.sort(directed, axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    order_d = np.argsort(inv, kind='stable')
    counts = np.bincount(inv, minlength=len(uniq))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    lengths = np.linalg.norm(v[uniq[:, 0]] - v[uniq[:, 1]], axis=1)

    used = np.zeros(len(f), dtype=bool)
    chosen, remaining = [], int(add_faces)
    for e in np.argsort(-lengths):
        if remaining <= 0:
            break
        c = counts[e]
        if c > 2 or c > remaining:  # skip non-manifold edges and edges that would overshoot
            continue
        fs = face_of[order_d[starts[e]:starts[e] + c]]
        if used[fs].any():
            continue
        used[fs] = True
        chosen.append(e)
        remaining -= c

    new_v = [v]
    keep = np.ones(len(f), dtype=bool)
    new_f = []
    base = len(v)
    for k, e in enumerate(chosen):
        a, b = uniq[e]
        m = base + k
        new_v.append(((v[a] + v[b]) * 0.5)[None])
        for di in order_d[starts[e]:starts[e] + counts[e]]:
            fi = face_of[di]
            keep[fi] = False
            tri = f[fi]
            r = int(np.where(tri == directed[di, 0])[0][0])  # rotate so the split edge is tri[0] -> tri[1]
            p, q, o = tri[r], tri[(r + 1) % 3], tri[(r + 2) % 3]
            new_f.append([p, m, o])
            new_f.append([m, q, o])
    f_out = np.concatenate([f[keep], np.asarray(new_f, dtype=np.int64).reshape(-1, 3)], 0)
    return np.concatenate(new_v, 0), f_out
