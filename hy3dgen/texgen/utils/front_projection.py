# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.

"""Exact orthographic front-image projection onto an already UV-textured mesh.

Blends the high-resolution original input artwork onto visible front-facing UV
texels (using a depth occlusion buffer from ``custom_rasterizer``) while keeping
the AI-painted texture on the sides and back. Ideal for anime/character sheets
where preserving exact eyes, facial linework, and color palette is critical.
"""

import logging
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


def _extract_texture(mesh):
    vis = getattr(mesh, 'visual', None)
    mat = getattr(vis, 'material', None) if vis is not None else None
    if mat is None:
        return None
    img = getattr(mat, 'image', None)
    if img is None:
        img = getattr(mat, 'baseColorTexture', None)
    if img is None:
        return None
    return img.convert('RGB')


def _set_texture(mesh, pil_img):
    mat = mesh.visual.material
    if hasattr(mat, 'baseColorTexture') and getattr(mat, 'baseColorTexture', None) is not None:
        mat.baseColorTexture = pil_img
    if hasattr(mat, 'image'):
        mat.image = pil_img


def _crop_to_alpha(pil_image: Image.Image) -> np.ndarray:
    rgba = np.asarray(pil_image.convert('RGBA'))
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > 20)
    if ys.size == 0 or xs.size == 0:
        return rgba
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _render_front_zbuffer(verts: np.ndarray, faces: np.ndarray, res: int = 1024):
    import custom_rasterizer as cr

    xmin, xmax = float(verts[:, 0].min()), float(verts[:, 0].max())
    ymin, ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())

    nx = (verts[:, 0] - 0.5 * (xmin + xmax)) / max(0.5 * (xmax - xmin), 1e-6) * 0.98
    ny = (verts[:, 1] - 0.5 * (ymin + ymax)) / max(0.5 * (ymax - ymin), 1e-6) * 0.98
    nz = -(verts[:, 2] - 0.5 * (zmin + zmax)) / max(0.5 * (zmax - zmin), 1e-6) * 0.9

    pos = np.stack([nx, ny, nz, np.ones_like(nx)], axis=-1).astype(np.float32)
    pos_t = torch.from_numpy(pos).unsqueeze(0)
    tri_t = torch.from_numpy(faces.astype(np.int32))
    findices, bary = cr.rasterize(pos_t, tri_t, (res, res))
    z_col = torch.from_numpy(verts[:, 2:3].astype(np.float32)).unsqueeze(0)
    z_img = cr.interpolate(z_col, findices, bary, tri_t)[0, :, :, 0].numpy()
    f_img = findices.numpy()
    return z_img[::-1], f_img[::-1], (xmin, xmax, ymin, ymax)


def _upscale_and_sharpen_rgba(rgba: np.ndarray, max_dim: int = 2048, sharpen_amount: float = 0.55) -> np.ndarray:
    """Upscale cropped source artwork with Lanczos and apply gentle unsharp masking for crisp facial details."""
    import cv2

    oh, ow = rgba.shape[:2]
    scale = min(2.0, float(max_dim) / max(oh, ow, 1))
    if scale > 1.05:
        nw, nh = max(4, int(round(ow * scale))), max(4, int(round(oh * scale)))
        rgba = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_LANCZOS4)

    if sharpen_amount > 0:
        rgb = rgba[:, :, :3].astype(np.float32)
        blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=1.0)
        sharp = np.clip(rgb + sharpen_amount * (rgb - blurred), 0.0, 255.0).astype(np.uint8)
        out = rgba.copy()
        out[:, :, :3] = sharp
        return out
    return rgba


def _bilinear_sample(img: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """Vectorized bilinear sample of (H, W) or (H, W, C) float32 array at float coordinates (fx, fy)."""
    h, w = img.shape[:2]
    fx = np.clip(fx, 0.0, w - 1.001)
    fy = np.clip(fy, 0.0, h - 1.001)
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    dx = (fx - x0)
    dy = (fy - y0)
    if img.ndim == 3:
        dx = dx[:, None]
        dy = dy[:, None]
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    return (c00 * (1.0 - dx) + c10 * dx) * (1.0 - dy) + (c01 * (1.0 - dx) + c11 * dx) * dy


def project_front_image_onto_mesh(
    mesh,
    image,
    z_res: int = 1024,
    normal_min: float = 0.25,
    normal_full: float = 0.75,
    z_tol_ratio: float = 0.06,
    strength: float = 1.0,
    sharpen: float = 0.55,
):
    """Project ``image`` orthogonally onto front-facing UV texels of ``mesh``.

    Uses Lanczos upscaling, gentle unsharp masking, and true bilinear sampling so
    anime eyes, highlights, nose, mouth, and bangs stay crisp and free of seam shadows.
    Modifies the mesh's base color texture in place and returns ``mesh``.
    """
    if isinstance(image, str):
        image = Image.open(image)
    if not isinstance(image, Image.Image):
        logger.warning('front_projection: unsupported image type, skipping.')
        return mesh

    uv = getattr(getattr(mesh, 'visual', None), 'uv', None)
    tex_pil = _extract_texture(mesh)
    if uv is None or tex_pil is None:
        logger.warning('front_projection: mesh has no UV or texture, skipping.')
        return mesh

    try:
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        uv = np.asarray(uv, dtype=np.float32)
        tex = np.asarray(tex_pil, dtype=np.float32)
        th, tw = tex.shape[:2]

        orig_rgba = _crop_to_alpha(image)
        if orig_rgba.shape[1] < 4 or orig_rgba.shape[0] < 4:
            return mesh
        orig_rgba = _upscale_and_sharpen_rgba(orig_rgba, max_dim=2048, sharpen_amount=sharpen)
        oh, ow = orig_rgba.shape[:2]

        z_front, f_front, (xmin, xmax, ymin, ymax) = _render_front_zbuffer(verts, faces, res=z_res)
        vnorms = np.asarray(mesh.vertex_normals, dtype=np.float32)

        proj_rgb = np.zeros((th, tw, 3), dtype=np.float32)
        proj_w = np.zeros((th, tw), dtype=np.float32)

        f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
        front_idx = np.where(np.maximum(np.maximum(vnorms[f0, 2], vnorms[f1, 2]), vnorms[f2, 2]) > normal_min)[0]

        u_img_v = (verts[:, 0] - xmin) / max(xmax - xmin, 1e-6)
        v_img_v = (ymax - verts[:, 1]) / max(ymax - ymin, 1e-6)

        nx_v = (verts[:, 0] - 0.5 * (xmin + xmax)) / max(0.5 * (xmax - xmin), 1e-6) * 0.98
        ny_v = (verts[:, 1] - 0.5 * (ymin + ymax)) / max(0.5 * (ymax - ymin), 1e-6) * 0.98
        zx_v = np.clip(((nx_v * 0.5 + 0.5) * (z_res - 1)).astype(np.int32), 0, z_res - 1)
        zy_v = np.clip(((0.5 - ny_v * 0.5) * (z_res - 1)).astype(np.int32), 0, z_res - 1)

        z_span = max(float(verts[:, 2].max() - verts[:, 2].min()), 1e-6)
        z_tol = z_tol_ratio * z_span
        vis_v = (f_front[zy_v, zx_v] > 0) & (verts[:, 2] >= z_front[zy_v, zx_v] - z_tol)

        front_idx = front_idx[vis_v[faces[front_idx]].any(1)]
        vis_f = vis_v.astype(np.float32)

        orig_rgb = orig_rgba[:, :, :3].astype(np.float32)
        orig_a = orig_rgba[:, :, 3].astype(np.float32) / 255.0

        px_v = uv[:, 0] * (tw - 1)
        py_v = (1.0 - uv[:, 1]) * (th - 1)
        normal_span = max(normal_full - normal_min, 1e-6)

        for fi in front_idx:
            i0, i1, i2 = f0[fi], f1[fi], f2[fi]
            x0, y0 = px_v[i0], py_v[i0]
            x1, y1 = px_v[i1], py_v[i1]
            x2, y2 = px_v[i2], py_v[i2]

            minx = max(0, int(np.floor(min(x0, x1, x2))))
            maxx = min(tw - 1, int(np.ceil(max(x0, x1, x2))))
            miny = max(0, int(np.floor(min(y0, y1, y2))))
            maxy = min(th - 1, int(np.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-6:
                continue
            inv_d = 1.0 / denom
            xs = np.arange(minx, maxx + 1, dtype=np.float32)[None, :]
            ys = np.arange(miny, maxy + 1, dtype=np.float32)[:, None]
            w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) * inv_d
            w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) * inv_d
            w2 = 1.0 - w0 - w1
            mask = (w0 >= -0.025) & (w1 >= -0.025) & (w2 >= -0.025)
            if not mask.any():
                continue

            nz_p = w0 * vnorms[i0, 2] + w1 * vnorms[i1, 2] + w2 * vnorms[i2, 2]
            w_front = np.clip((nz_p - normal_min) / normal_span, 0.0, 1.0)
            fx = (w0 * u_img_v[i0] + w1 * u_img_v[i1] + w2 * u_img_v[i2]) * (ow - 1)
            fy = (w0 * v_img_v[i0] + w1 * v_img_v[i1] + w2 * v_img_v[i2]) * (oh - 1)
            w_vis = np.clip(w0 * vis_f[i0] + w1 * vis_f[i1] + w2 * vis_f[i2], 0.0, 1.0)
            wt = w_front * w_vis * _bilinear_sample(orig_a, fx, fy)
            upd = mask & (wt > 0.01)
            if not upd.any():
                continue
            sub_w = proj_w[miny:maxy + 1, minx:maxx + 1]
            sub_rgb = proj_rgb[miny:maxy + 1, minx:maxx + 1]
            better = upd & (wt > sub_w)
            if better.any():
                sub_w[better] = wt[better]
                sub_rgb[better] = _bilinear_sample(orig_rgb, fx[better], fy[better])

        alpha_blend = np.clip((proj_w[:, :, None] - 0.03) / 0.42, 0.0, 1.0) * float(np.clip(strength, 0.0, 1.0))
        blended = tex * (1.0 - alpha_blend) + proj_rgb * alpha_blend
        _set_texture(mesh, Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode='RGB'))
        n_proj = int((proj_w > 0.01).sum())
        logger.info(f'front_projection: blended {n_proj:,} texels ({100.0 * n_proj / (th * tw):.1f}% of {tw}x{th} atlas) [Lanczos+bilinear+sharpen]')
    except Exception as e:
        logger.warning(f'front_projection: skipped due to error: {e}')
    return mesh
