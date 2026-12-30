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


def _render_front_zbuffer(verts: np.ndarray, faces: np.ndarray, res: int = 1024, weight: np.ndarray = None):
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
    if weight is None:
        return z_img[::-1], f_img[::-1], (xmin, xmax, ymin, ymax)
    w_img = cr.interpolate(torch.from_numpy(weight.astype(np.float32)[:, None]).unsqueeze(0), findices, bary,
                           tri_t)[0, :, :, 0].numpy()
    return w_img[::-1]


def _upscale_and_sharpen_rgba(rgba: np.ndarray, max_dim: int = 2048, sharpen_amount: float = 0.55) -> np.ndarray:
    """Upscale cropped source artwork with Lanczos and apply gentle unsharp masking for crisp facial details."""
    import cv2

    oh, ow = rgba.shape[:2]
    if max(oh, ow) <= 1600:  # small drawings: redraw the lines sharply instead of blowing up the pixels
        from .line_art_upscale import upscale
        hole = (rgba[:, :, 3] < 128).astype(np.uint8)
        flat = rgba[:, :, :3]
        if hole.any() and not hole.all():  # no dark halo from the colour behind the cut-out
            lab = cv2.distanceTransformWithLabels(hole, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
            colour = np.zeros((lab.max() + 1, 3), np.uint8)
            colour[lab[hole == 0]] = flat[hole == 0]
            flat = colour[lab]
        big = upscale(flat)
        if big is not None:
            alpha = cv2.resize(rgba[:, :, 3], (4 * ow, 4 * oh), interpolation=cv2.INTER_CUBIC)
            return np.dstack([big, alpha])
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


def _turn(v, view):
    """Rotate about the vertical axis so that ``view`` looks at the model like the front does."""
    x, y, z = v.T
    try:
        a, b = {'front': (x, z), 'back': (-x, -z), 'left': (-z, x), 'right': (z, -x)}[view]
    except KeyError:
        raise ValueError(f"Unknown view '{view}'") from None
    return np.stack([a, y, b], axis=1)


def project_views_onto_mesh(mesh, views, strength: float = 1.0):
    """Project every supplied picture ({'front': image, 'back': ...}); the front has the last word.

    With both front and back artwork the seams between them are filled from the artwork's own
    colours, because the AI texture underneath only ever saw the front and is mostly grey there.
    """
    tex = _extract_texture(mesh)
    covered = np.zeros(tex.size[::-1], np.float32) if tex is not None else None
    for view in ('left', 'right', 'back', 'front'):
        if views.get(view) is not None:
            mesh = project_front_image_onto_mesh(mesh, views[view], strength=strength, view=view,
                                                 covered=covered, spare_face=view in ('left', 'right')
                                                 and views.get('front') is not None,
                                                 sides=views.get('left') is not None and views.get('right') is not None)
    if covered is not None:
        # Around the headphones hair turns away steeply from the side pictures; they still know it best.
        for view in ('left', 'right'):
            if views.get('front') is not None and views.get(view) is not None:
                mesh = project_front_image_onto_mesh(mesh, views[view], strength=strength, view=view, covered=covered,
                                                     spare_face=True, normal_min=0.12, normal_full=0.3, rest_only=True)
        # Slopes too steep for a clean print (the top of the chest) still show the right part of the drawing, only
        # stretched. That beats guessing a colour.
        if views.get('front') is not None:
            mesh = project_front_image_onto_mesh(mesh, views['front'], strength=strength, covered=covered,
                                                 normal_min=0.18, normal_full=0.35, rest_only=True,
                                                 sides=views.get('left') is not None and views.get('right') is not None)
    if covered is not None and strength >= 1 and views.get('front') is not None and views.get('back') is not None:
        from ...surface_inpaint import surface_inpaint
        faces = np.asarray(mesh.faces)
        out = surface_inpaint(np.asarray(_extract_texture(mesh), np.float32) / 255, (covered > 0.95).astype(np.float32),
                              np.asarray(mesh.vertices, np.float32), faces, np.asarray(mesh.visual.uv), faces, keep_seen=True,
                              skip_rim=3, colours=8, pockets=0.015)
        _set_texture(mesh, Image.fromarray(np.round(out * 255).astype(np.uint8)))
    return mesh


def _beside_head(verts, centre, rad):
    """1 on what stands out sideways from the head (ear, headphones), 0 on face, cheek and hair cap."""
    out = np.clip((np.abs(verts[:, 0] - centre[0]) / rad - 0.70) / 0.08, 0, 1)
    return out * np.clip((centre[2] - 0.45 * rad - verts[:, 2]) / (0.1 * rad), 0, 1)


def _side_of_head(verts, normals, centre, rad):
    """1 where the head has turned to the side behind the temples: hair and headphones as the side picture shows
    them. The front picture only has their edge there and smears it over the hair."""
    above = np.clip(((verts[:, 1] - centre[1]) / rad - 0.15) / 0.2, 0, 1)  # the eye ends, only hair is left
    below = np.clip((centre[1] - verts[:, 1]) / rad / 0.15, 0, 1)  # the locks beside the cheek belong to the front
    back = np.clip(((centre[2] - verts[:, 2]) / rad - 0.32 + 0.12 * above - 0.2 * below) / 0.1, 0, 1)
    turned = np.clip((np.abs(normals[:, 0]) - 0.5) / 0.2, 0, 1)
    x, y, z = ((verts - centre) / rad).T
    low = np.where(z < -1.15, -0.65, -0.3)  # hair at the back reaches further down before the shoulders begin
    return back * turned * np.clip((1.35 - y) / 0.1, 0, 1) * np.clip((y - low) / 0.08, 0, 1) * (np.abs(x) > 0.35)


def _vertex_weights(verts, faces, nz, vis, normal_min, normal_full, close_rings=2, min_area=2e-4):
    """How strongly each vertex takes the artwork, tidied over the welded surface.

    Creases that are too steep to qualify but lie inside the artwork (under the fringe, across an
    eye) are closed, and slivers with no artwork around them (inside a hand) are left out.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    scale = max(float(np.ptp(verts, axis=0).max()), 1e-9)
    inv = np.unique(np.round(verts / scale * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)
    n = int(inv.max()) + 1
    w = np.zeros(n, np.float32)
    own = np.clip((nz - normal_min) / max(normal_full - normal_min, 1e-6), 0, 1) * vis
    np.maximum.at(w, inv, own)
    turned = (own == 0) & (w[inv] > 0)  # the other side of a hard edge
    seen = np.zeros(n, bool)
    np.logical_or.at(seen, inv, vis)
    f = inv[faces]
    e = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    i, j = e.T

    def spread(a, op):
        out = a.copy()
        op.at(out, i, a[j])
        op.at(out, j, a[i])
        return out

    closed = w
    for op in (np.maximum, np.minimum):
        for _ in range(close_rings):
            closed = spread(closed, op)
    w = np.where(seen, np.maximum(w, closed), w)

    on = w > 0.25
    inner = spread(on, np.logical_and)
    k = inner[i] & inner[j]
    lab = connected_components(sp.coo_matrix((np.ones(int(k.sum())), (i[k], j[k])), (n, n)), directed=False)[1]
    tri = verts[faces]
    area = np.bincount(f.ravel(), np.repeat(np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1), 3), n)
    core = np.bincount(lab, area * inner, lab.max() + 1) >= min_area * area.sum()
    near = inner & core[lab]
    for _ in range(close_rings + 1):
        near = spread(near, np.logical_or)
    return np.where(turned, 0.0, np.where(near, w, 0.0)[inv])


def _under_jaw(verts, faces, normals, region):
    """The underside of the chin and jaw, up to where it meets the neck. No picture ever shows it.
    Returns its vertices, and the same with the rim around them."""
    (cx, cy, cz), rad = region
    x, y, z = (verts - np.array([cx, cy, cz], np.float32)).T / rad
    scale = max(float(np.ptp(verts, axis=0).max()), 1e-9)
    inv = np.unique(np.round(verts / scale * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)
    n = int(inv.max()) + 1
    # The chin is where the middle of the face stops and the profile falls back to the neck.
    chin, last = None, None
    for level in np.arange(-0.2, -1.0, -0.05):
        band = (np.abs(x) < 0.1) & (np.abs(y - level) < 0.05) & (z > -1.5)
        if not band.any():
            continue
        ahead = z[band].max()
        if last is not None and ahead < last - 0.15:
            chin = level + 0.025
            break
        last = ahead
    if chin is None:
        return (np.zeros(len(verts), bool),) * 2
    box = (np.abs(x) < 0.45) & (y < chin + 0.12 + 0.35 * np.abs(x)) & (y > chin - 0.35) & (z > -1.0)
    down = np.zeros(n, bool)
    np.logical_or.at(down, inv, box & (normals[:, 1] < -0.35) & (normals[:, 2] < 0.45))
    skin = np.zeros(n, bool)  # the front of the chin, where the walk starts
    np.logical_or.at(skin, inv, (np.abs(x) < 0.25) & (np.abs(y - chin - 0.05) < 0.1) & (z > last - 0.1) & (normals[:, 2] > 0.2))
    f = inv[faces]
    e = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    on = skin.copy()
    while True:
        new = on.copy()
        new[e[on[e[:, 0]], 1]] = True
        new[e[on[e[:, 1]], 0]] = True
        new &= down | on
        if (new == on).all():
            break
        on = new
    under = on & down
    ring = under.copy()  # and its edges, at the chin and in the fold at the neck
    ring[e[under[e[:, 0]], 1]] = True
    ring[e[under[e[:, 1]], 0]] = True
    return under[inv], under[inv] | ((ring | on)[inv] & (y < chin + 0.12) & (y > chin - 0.1) & (z > -1.0))


def _neck_sides(verts, normals, region):
    """The nooks beside the neck, between collar and jaw, which hair and collar hide in every picture."""
    (cx, cy, cz), rad = region
    x, y, z = (verts - np.array([cx, cy, cz], np.float32)).T / rad
    front = (np.abs(x) < 0.1) & (y < -0.75) & (y > -1.0) & (normals[:, 2] > 0.5)
    if not front.any():
        return np.zeros(len(verts), bool)
    z = z - np.median(z[front])
    return (np.abs(x) > 0.12) & (np.abs(x) < 0.33) & (y < -0.56) & (y > -0.71) & (np.abs(z + 0.06) < 0.16)


def _behind_edge(depth, solid, height_px, margin, gap):
    """Pixels that lie just behind the edge of something nearer (the thigh around a hanging hand).

    The drawing and the model never agree to the pixel: next to such an edge the picture may already show the
    nearer piece, and its colours would be printed on the surface behind. ``depth`` grows towards the viewer.
    """
    import cv2
    r = max(1, int(round(margin * height_px)))
    near = np.where(solid, depth, np.float32(-1e9)).astype(np.float32)
    near = cv2.dilate(near, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return solid & (near - depth > gap)


def project_front_image_onto_mesh(
    mesh,
    image,
    z_res: int = 1024,
    normal_min: float = 0.25,
    normal_full: float = 0.75,
    z_tol_ratio: float = 0.02,
    strength: float = 1.0,
    sharpen: float = 0.55,
    view: str = 'front',
    covered: np.ndarray = None,
    spare_face: bool = False,
    rest_only: bool = False,
    sides: bool = False,
):
    """Project ``image`` orthogonally onto the UV texels of ``mesh`` that face the given view.

    ``view`` is front, back, left or right as in the multi-view input: 'left' shows the
    character's own left side, so the face points to the left edge of the picture.
    ``spare_face`` keeps a side picture off the face, where its eye would land next to the one drawn in front.
    ``covered`` (height x width) collects how much of every texel is artwork.
    ``sides`` tells the front picture that side pictures came before it and keep the sides of the head.
    ``rest_only`` leaves every texel alone that ``covered`` already counts as artwork.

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
        verts = _turn(verts, view)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        uv = np.asarray(uv, dtype=np.float32)
        tex = np.asarray(tex_pil, dtype=np.float32)
        th, tw = tex.shape[:2]

        orig_rgba = _crop_to_alpha(image)
        if orig_rgba.shape[1] < 4 or orig_rgba.shape[0] < 4:
            return mesh
        region = None
        orig_rgba = _upscale_and_sharpen_rgba(orig_rgba, max_dim=2048, sharpen_amount=sharpen)
        oh, ow = orig_rgba.shape[:2]

        z_front, f_front, (xmin, xmax, ymin, ymax) = _render_front_zbuffer(verts, faces, res=z_res)
        vnorms = _turn(np.asarray(mesh.vertex_normals, dtype=np.float32), view)

        if view in ('left', 'right'):
            from ...face_focus import face_region
            from .view_align import fit_side_view
            own = np.asarray(mesh.vertices, dtype=np.float32)
            region = face_region(own, faces)
            if region is not None:
                region = (_turn(np.asarray(region[0], np.float32)[None], view)[0], region[1])
            orig_rgba = fit_side_view(orig_rgba, verts, faces, vnorms, region)

        proj_rgb = np.zeros((th, tw, 3), dtype=np.float32)
        proj_w = np.zeros((th, tw), dtype=np.float32)

        f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]

        u_img_v = (verts[:, 0] - xmin) / max(xmax - xmin, 1e-6)
        v_img_v = (ymax - verts[:, 1]) / max(ymax - ymin, 1e-6)

        nx_v = (verts[:, 0] - 0.5 * (xmin + xmax)) / max(0.5 * (xmax - xmin), 1e-6) * 0.98
        ny_v = (verts[:, 1] - 0.5 * (ymin + ymax)) / max(0.5 * (ymax - ymin), 1e-6) * 0.98
        zx_v = np.clip(((nx_v * 0.5 + 0.5) * (z_res - 1)).astype(np.int32), 0, z_res - 1)
        zy_v = np.clip(((0.5 - ny_v * 0.5) * (z_res - 1)).astype(np.int32), 0, z_res - 1)

        z_span = max(float(verts[:, 2].max() - verts[:, 2].min()), 1e-6)
        z_tol = z_tol_ratio * z_span
        # A vertex on the silhouette can fall on an empty pixel: look at the ones around it.
        import cv2
        far = np.where(f_front > 0, z_front, np.float32(1e9)).astype(np.float32)
        far = np.where(f_front > 0, far, cv2.erode(far, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE))
        vis_v = verts[:, 2] >= far[zy_v, zx_v] - z_tol

        w_v = _vertex_weights(verts, faces, vnorms[:, 2], vis_v, normal_min, normal_full)
        if view == 'front':
            # The modelled fringe rarely ends exactly where it is drawn. Let the drawing of the face run on
            # across that small step, or the eyes get a scratch of hair colour.
            from ...face_focus import face_region
            region = face_region(verts, faces)
            if region is not None:
                (cx, cy, _), rad = region
                off = np.abs(np.stack([verts[:, 0] - cx, verts[:, 1] - cy - 0.1 * rad], 1)) / (rad * np.array([0.62, 0.55]))
                inside = np.clip((1 - off.max(1)) / 0.12, 0, 1)
                shallow = verts[:, 2] >= far[zy_v, zx_v] - 0.35 * rad
                w_v = np.maximum(w_v, inside * (shallow & (vnorms[:, 2] > -0.7)))
                # Side pictures never line up exactly with the front around the ears: let the front reach
                # further round the head before they take over.
                around = np.clip((1.5 - np.linalg.norm(verts - region[0], axis=1) / rad) / 0.3, 0, 1)
                # ... but not over the piece on the ear: the side picture has been fitted to that.
                around = around * (1 - _beside_head(verts, *region))
                w_v = np.maximum(w_v, around * vis_v * np.clip((vnorms[:, 2] - 0.3) / 0.2, 0, 1))
                if sides:
                    w_v = w_v * (1 - _side_of_head(verts, vnorms, *region))
                    # The lower edge of the headphones falls on the hair behind them.
                    p = (verts - region[0]) / rad
                    w_v = w_v * ~((np.abs(p[:, 0]) > 0.45) & (p[:, 2] < -0.8) & (p[:, 1] < 0.05) & (p[:, 1] > -0.3))
                    # Headphones and antennas are a few pixels wide in front: what misses them prints hair on them.
                    w_v = w_v * (1 - _beside_head(verts, *region) * np.clip((verts[:, 1] - cy) / rad / 0.1 + 2.5, 0, 1))
        if spare_face:
            from ...face_focus import face_region
            own = np.asarray(mesh.vertices, dtype=np.float32)
            region = face_region(own, faces)
            if region is not None:
                c, rad = region
                head = np.clip((1.5 - np.linalg.norm(own - c, axis=1) / rad) / 0.2, 0, 1)
                ahead = np.maximum(np.clip((own[:, 2] - c[2] + 0.75 * rad) / (0.15 * rad), 0, 1),
                                   np.clip((np.asarray(mesh.vertex_normals)[:, 2] - 0.15) / 0.2, 0, 1))
                ahead = ahead * (1 - _side_of_head(own, np.asarray(mesh.vertex_normals, np.float32), c, rad))
                w_v = w_v * (1 - head * ahead * (1 - _beside_head(own, c, rad)))
                if rest_only:
                    p = (own - c) / rad
                    w_v = w_v * (np.linalg.norm(p + [0, 0, 0.5], axis=1) < 1.45) * (p[:, 1] > -0.2) * (p[:, 2] < -0.45)
            elif rest_only:
                w_v = w_v * 0
        height = max(ymax - ymin, 1e-6)
        # side pictures are fitted loosely (an arm can hang a few percent off), front and back lie much closer
        shadow = _behind_edge(z_front.astype(np.float32), f_front > 0, z_res,
                              0.03 if view in ('left', 'right') else 0.007, 0.02 * height)
        hidden = shadow[zy_v, zx_v]
        if view in ('front', 'back'):
            # These two line up well. Only the temples need it, where headphones stand off the hair;
            # the middle of the face (chin over neck, fringe over eyes) needs every texel.
            hidden = hidden & (region is not None and view == 'front')
            if region is not None:
                off = np.abs(verts - region[0]) / region[1]
                hidden = hidden & (off[:, 0] > 0.55) & (off[:, 1] < 1.2)
        if rest_only:  # a steep slope behind an edge (hair behind an arm) mostly shows what is in front of it
            hidden = _behind_edge(z_front.astype(np.float32), f_front > 0, z_res, 0.02, 0.05 * height)[zy_v, zx_v]
        w_v = np.where(hidden, 0.0, w_v)
        jaw = None
        if view == 'front' and region is not None:
            jaw, jaw_rim = _under_jaw(verts, faces, vnorms, region)
        # The ink around the figure belongs to its outline, not to the surface turning away there.
        depth_in = cv2.distanceTransform(np.pad((orig_rgba[:, :, 3] > 128).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        k = 2 * int(0.012 * oh) + 1  # a thin strand is all rim: there the picture is all there is
        ink = ((depth_in < 0.006 * oh) & (cv2.dilate(depth_in, np.ones((k, k), np.uint8)) > 0.011 * oh)).astype(np.float32)
        rim = _bilinear_sample(ink, u_img_v * (ow - 1), v_img_v * (oh - 1)) > 0.5
        w_v = np.where(rim & (vnorms[:, 2] < 0.6), 0.0, w_v)
        if rest_only and view == 'front' and region is not None:
            # Take the collar from the middle of the neck, below the shade of the chin.
            neck = _neck_sides(verts, vnorms, region) & ~jaw_rim
            w_v = np.where(neck, 1.0, w_v)
            mid, reach = (region[0][0] - xmin) / max(xmax - xmin, 1e-6), 0.16 * region[1] / max(xmax - xmin, 1e-6)
            low = (ymax - region[0][1] + 0.88 * region[1]) / height
            v_img_v = np.where(neck, np.maximum(v_img_v, low), v_img_v).astype(np.float32)
            u_img_v = np.where(neck, mid + np.clip(u_img_v - mid, -reach, reach), u_img_v).astype(np.float32)
        if jaw is not None and jaw.any():  # painted with the skin just above the edge of the chin
            w_v = np.where(jaw_rim, 1.0, w_v)
            v_img_v = np.where(jaw, v_img_v - 0.08 * region[1] / height, v_img_v).astype(np.float32)
            u_mid = (region[0][0] - xmin) / max(xmax - xmin, 1e-6)
            u_img_v = np.where(jaw, u_mid + 0.85 * (u_img_v - u_mid), u_img_v).astype(np.float32)
        # Hairline gaps in the picture (the fold behind the fringe, across an eye) show the old texture as
        # dark scratches. Whatever surface is visible there takes the artwork, however steep it is.
        g_res = max(z_res, 3072)
        g_far, g_face, _ = _render_front_zbuffer(verts, faces, g_res)
        art = _render_front_zbuffer(verts, faces, g_res, w_v) * (g_face > 0)
        solid = (art > 0.45).astype(np.uint8)
        k = 2 * int(round(0.004 * g_res)) + 1
        gap = (cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
               ) & (solid == 0) & (g_face > 0)
        gap &= cv2.resize(shadow.astype(np.uint8), (g_res, g_res), interpolation=cv2.INTER_NEAREST) == 0
        gap &= not rest_only
        gap_faces = np.unique(g_face[gap]) - 1
        gap = cv2.dilate(gap.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        g_far = np.where(g_face > 0, g_far, np.float32(1e9))
        gx_v, gy_v = (nx_v * 0.5 + 0.5) * (g_res - 1), (0.5 - ny_v * 0.5) * (g_res - 1)
        in_gap = np.zeros(len(faces), bool)
        in_gap[gap_faces] = True
        tri = verts[faces]  # a side seen exactly edge-on, or the far side, is not a gap
        out_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        in_gap &= out_n[:, 2] > 0.03 * np.linalg.norm(out_n, axis=1)
        front_idx = np.where((w_v[faces].max(1) > 0) | in_gap)[0]

        orig_rgb = orig_rgba[:, :, :3].astype(np.float32)
        orig_a = orig_rgba[:, :, 3].astype(np.float32) / 255.0

        px_v = uv[:, 0] * (tw - 1)
        py_v = (1.0 - uv[:, 1]) * (th - 1)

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

            w_front = np.clip(w0 * w_v[i0] + w1 * w_v[i1] + w2 * w_v[i2], 0.0, 1.0)
            if in_gap[fi]:
                gx = np.clip(w0 * gx_v[i0] + w1 * gx_v[i1] + w2 * gx_v[i2], 0, g_res - 1).astype(np.int32)
                gy = np.clip(w0 * gy_v[i0] + w1 * gy_v[i1] + w2 * gy_v[i2], 0, g_res - 1).astype(np.int32)
                gz = w0 * verts[i0, 2] + w1 * verts[i1, 2] + w2 * verts[i2, 2]
                w_front = np.where(gap[gy, gx] & (gz >= g_far[gy, gx] - z_tol), 1.0, w_front)
            fx = (w0 * u_img_v[i0] + w1 * u_img_v[i1] + w2 * u_img_v[i2]) * (ow - 1)
            fy = (w0 * v_img_v[i0] + w1 * v_img_v[i1] + w2 * v_img_v[i2]) * (oh - 1)
            wt = w_front * _bilinear_sample(orig_a, fx, fy)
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
        if rest_only and covered is not None:
            alpha_blend = alpha_blend * (covered <= 0.95)[:, :, None]
        if covered is not None:
            np.maximum(covered, alpha_blend[..., 0], out=covered)
        blended = tex * (1.0 - alpha_blend) + proj_rgb * alpha_blend
        _set_texture(mesh, Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode='RGB'))
        n_proj = int((proj_w > 0.01).sum())
        logger.info(f'front_projection: blended {n_proj:,} texels ({100.0 * n_proj / (th * tw):.1f}% of {tw}x{th} atlas) [Lanczos+bilinear+sharpen]')
    except Exception as e:
        logger.warning(f'front_projection: skipped due to error: {e}')
    return mesh
