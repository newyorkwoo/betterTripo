# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.

"""Tripo-style studio geometry utilities: Retopology, Smart UV preview, and 3D Printability Check."""

import numpy as np
import pymeshlab
import trimesh
from PIL import Image, ImageDraw

from hy3dgen.texgen.utils.uv_warp_utils import mesh_uv_wrap


def load_trimesh(src) -> trimesh.Trimesh:
    if isinstance(src, trimesh.Trimesh):
        return src.copy()
    if isinstance(src, trimesh.Scene):
        return src.dump(concatenate=True)
    path = src if isinstance(src, str) else getattr(src, 'name', None)
    mesh = trimesh.load(path, force='mesh')
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    return mesh


def weld(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Merge vertices that glTF split along UV seams (drops the texture); otherwise every seam looks like a hole."""
    v, inv = np.unique(np.round(np.asarray(mesh.vertices, np.float64), 6), axis=0, return_inverse=True)
    f = inv.reshape(-1)[np.asarray(mesh.faces)]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def check_printability(mesh: trimesh.Trimesh, scale_mm: float = 100.0) -> dict:
    """Inspect a mesh for 3D printing readiness (watertightness, components, non-manifold edges, size)."""
    m = weld(load_trimesh(mesh))
    faces = np.asarray(m.faces, dtype=np.int64)
    verts = np.asarray(m.vertices, dtype=np.float64)

    # Count edge valence to detect boundary (count==1) and non-manifold (count>2) edges
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    edges_sorted = np.sort(edges, axis=1)
    _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    boundary_edges = int((counts == 1).sum())
    non_manifold_edges = int((counts > 2).sum())

    ext = m.extents.astype(float)
    max_dim = max(float(ext.max()), 1e-6)
    mm_ext = (ext / max_dim) * float(scale_mm)
    components = len(m.split(only_watertight=False)) if len(faces) < 150000 else -1

    watertight = bool(m.is_watertight)
    print_ready = watertight and (non_manifold_edges == 0)

    issues = []
    if not watertight:
        issues.append(f'Not watertight ({boundary_edges:,} boundary edges)')
    if non_manifold_edges > 0:
        issues.append(f'{non_manifold_edges:,} non-manifold edges')
    if components > 1:
        issues.append(f'{components} disconnected shells/parts')

    return {
        'print_ready': print_ready,
        'watertight': watertight,
        'is_volume': bool(m.is_volume),
        'faces': int(len(faces)),
        'vertices': int(len(verts)),
        'boundary_edges': boundary_edges,
        'non_manifold_edges': non_manifold_edges,
        'connected_components': components,
        'dimensions_mm_est': [round(float(x), 1) for x in mm_ext],
        'issues': issues if issues else ['No blocking printability issues detected'],
    }


def run_retopology(
    mesh: trimesh.Trimesh,
    target_faces: int = 20000,
    remove_floaters: bool = True,
    preserve_boundary: bool = True,
) -> tuple:
    """Smart quadric-edge-collapse retopology with optional floater removal."""
    m = load_trimesh(mesh)
    before_faces = int(len(m.faces))
    before_verts = int(len(m.vertices))
    m = weld(m)

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(
        vertex_matrix=np.asarray(m.vertices, dtype=np.float64),
        face_matrix=np.asarray(m.faces, dtype=np.int32),
    ))
    if remove_floaters:
        ms.apply_filter('compute_selection_by_small_disconnected_components_per_face', nbfaceratio=0.005)
        ms.apply_filter('compute_selection_transfer_face_to_vertex', inclusive=False)
        ms.apply_filter('meshing_remove_selected_vertices_and_faces')

    cur_faces = ms.current_mesh().face_number()
    target = max(100, int(target_faces))
    if cur_faces > target:
        ms.apply_filter(
            'meshing_decimation_quadric_edge_collapse',
            targetfacenum=target,
            qualitythr=0.8,
            preserveboundary=bool(preserve_boundary),
            boundaryweight=3,
            preservenormal=True,
            preservetopology=True,
            autoclean=True,
        )
    out_m = ms.current_mesh()
    res = trimesh.Trimesh(vertices=out_m.vertex_matrix(), faces=out_m.face_matrix(), process=False)
    stats = {
        'before_faces': before_faces,
        'before_vertices': before_verts,
        'after_faces': int(len(res.faces)),
        'after_vertices': int(len(res.vertices)),
        'reduction_pct': round(100.0 * (1.0 - len(res.faces) / max(before_faces, 1)), 1),
    }
    return res, stats


def run_smart_uv(
    mesh: trimesh.Trimesh,
    texture_size: int = 2048,
    padding: int = 4,
    preview_size: int = 1024,
) -> tuple:
    """Unwrap & pack UVs with xatlas and render a clean wireframe UV layout preview image."""
    m = load_trimesh(mesh)
    wrapped = mesh_uv_wrap(m, texture_size=int(texture_size), padding=int(padding))
    uv = np.asarray(wrapped.visual.uv, dtype=np.float32)
    faces = np.asarray(wrapped.faces, dtype=np.int64)

    img = Image.new('RGB', (preview_size, preview_size), (22, 25, 32))
    draw = ImageDraw.Draw(img)
    # Draw subtle background grid
    step = preview_size // 8
    for g in range(0, preview_size, step):
        draw.line([(g, 0), (g, preview_size)], fill=(38, 42, 54), width=1)
        draw.line([(0, g), (preview_size, g)], fill=(38, 42, 54), width=1)

    px = np.clip(uv[:, 0] * (preview_size - 1), 0, preview_size - 1)
    py = np.clip((1.0 - uv[:, 1]) * (preview_size - 1), 0, preview_size - 1)

    # Cap drawn edges so ultra-high-poly meshes render instantaneously
    stride = max(1, len(faces) // 35000)
    for f in faces[::stride]:
        i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
        draw.polygon(
            [(px[i0], py[i0]), (px[i1], py[i1]), (px[i2], py[i2])],
            outline=(90, 200, 255),
        )

    info = {
        'texture_size': int(texture_size),
        'padding': int(padding),
        'faces': int(len(faces)),
        'uv_vertices': int(len(uv)),
        'uv_bounds': [
            round(float(uv[:, 0].min()), 4),
            round(float(uv[:, 1].min()), 4),
            round(float(uv[:, 0].max()), 4),
            round(float(uv[:, 1].max()), 4),
        ],
    }
    return wrapped, img, info


def adaptive_face_dome_fix(
    mesh: trimesh.Trimesh,
    center_x: float = None,
    face_y_min_frac: float = 0.80,
    face_y_max_frac: float = 0.94,
    lift_ratio: float = 0.014,
) -> trimesh.Trimesh:
    """Fix the common anime-to-3D concave face artifact with a smooth Gaussian convex dome lift.

    Gently pushes forward only the front-facing central facial oval (nose, cheeks, mouth, chin)
    so it tapers smoothly to zero at the bangs, jaw, and ears with zero seams.
    """
    m = mesh.copy()
    V = np.asarray(m.vertices, dtype=np.float32)
    y0, y1 = float(V[:, 1].min()), float(V[:, 1].max())
    H = max(y1 - y0, 1e-6)
    cx = float(np.median(V[:, 0])) if center_x is None else float(center_x)

    fy0 = y0 + face_y_min_frac * H
    fy1 = y0 + face_y_max_frac * H
    cy = 0.5 * (fy0 + fy1)
    ry = max(0.5 * (fy1 - fy0), 1e-4)
    rx = 0.048 * H

    # Only affect the front half of the head facing +Z
    z_front_ref = float(np.percentile(V[(V[:, 1] >= fy0) & (V[:, 1] <= fy1) & (np.abs(V[:, 0] - cx) < rx), 2], 70))
    dx = (V[:, 0] - cx) / rx
    dy = (V[:, 1] - cy) / ry
    r2 = dx * dx + dy * dy
    front_mask = (r2 < 1.0) & (V[:, 2] > z_front_ref - 0.06 * H)
    if front_mask.any():
        w = np.exp(-2.2 * r2[front_mask]) * (1.0 - r2[front_mask])
        V[front_mask, 2] += (lift_ratio * H) * w
        m.vertices = V
    return m


def generate_pbr_maps(
    base_color_img: Image.Image,
    normal_strength: float = 2.0,
    base_roughness: float = 0.55,
    base_metallic: float = 0.10,
) -> tuple:
    """Synthesize glTF-ready tangent-space Normal map and packed MetallicRoughness map from an albedo image.

    Returns ``(normal_pil, metallic_roughness_pil)``:
    - ``normal_pil``: RGB tangent-space normal map (OpenGL +Y up, glTF standard)
    - ``metallic_roughness_pil``: RGB packed per glTF 2.0 spec (G=Roughness, B=Metallic, R=255)
    """
    import cv2

    rgb = np.asarray(base_color_img.convert('RGB'), dtype=np.float32) / 255.0
    # Perceptual luminance height proxy for armor seams, hair strands, and linework
    lum = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).astype(np.float32)

    # 1. Tangent-space Normal map via Sobel gradients
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    nx = -gx * float(normal_strength)
    ny = gy * float(normal_strength)
    nz = np.ones_like(lum)
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    norm_rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    normal_pil = Image.fromarray(np.clip(norm_rgb * 255.0, 0, 255).astype(np.uint8), mode='RGB')

    # 2. Packed MetallicRoughness map (glTF: G = roughness, B = metallic)
    sat = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
    # High-contrast bright/cool surfaces (white armor plates) -> smoother & slightly metallic;
    # warm low-contrast skin/hair -> softer matte roughness
    rough = np.clip(base_roughness + 0.18 * sat - 0.15 * np.maximum(lum - 0.65, 0.0), 0.18, 0.95)
    metal = np.clip(base_metallic + 0.25 * np.maximum(lum - 0.72, 0.0) * (1.0 - sat), 0.0, 0.85)
    mr = np.empty_like(rgb, dtype=np.uint8)
    mr[:, :, 0] = 255  # R channel unused in glTF metallicRoughness (kept 255 for clean AO compat)
    mr[:, :, 1] = np.clip(rough * 255.0, 0, 255).astype(np.uint8)
    mr[:, :, 2] = np.clip(metal * 255.0, 0, 255).astype(np.uint8)
    mr_pil = Image.fromarray(mr, mode='RGB')

    return normal_pil, mr_pil


def attach_pbr_maps_to_glb(glb_path: str, normal_pil: Image.Image, mr_pil: Image.Image, jpeg_quality: int = 92) -> str:
    """Embed JPEG-compressed normalTexture and metallicRoughnessTexture into an existing GLB in-place."""
    import io
    import json
    import struct

    def _to_jpg(pil_img):
        buf = io.BytesIO()
        pil_img.convert('RGB').save(buf, format='JPEG', quality=int(jpeg_quality), optimize=True)
        return buf.getvalue()

    data = bytearray(open(glb_path, 'rb').read())
    magic, version, _ = struct.unpack_from('<III', data, 0)
    jlen, _ = struct.unpack_from('<II', data, 12)
    gltf = json.loads(data[20:20 + jlen].decode('utf-8'))
    blen, _ = struct.unpack_from('<II', data, 20 + jlen)
    bin_buf = bytearray(data[28 + jlen:28 + jlen + blen])

    def _append_image(raw_bytes):
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(raw_bytes)
        length = len(raw_bytes)
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        bv_idx = len(gltf['bufferViews'])
        gltf['bufferViews'].append({'buffer': 0, 'byteOffset': off, 'byteLength': length})
        img_idx = len(gltf['images'])
        gltf['images'].append({'bufferView': bv_idx, 'mimeType': 'image/jpeg'})
        tex_idx = len(gltf['textures'])
        gltf['textures'].append({'source': img_idx})
        return tex_idx

    mr_tex_idx = _append_image(_to_jpg(mr_pil))
    norm_tex_idx = _append_image(_to_jpg(normal_pil))

    mat = gltf.setdefault('materials', [{}])[0]
    pbr = mat.setdefault('pbrMetallicRoughness', {})
    pbr['metallicRoughnessTexture'] = {'index': mr_tex_idx, 'texCoord': 0}
    pbr['metallicFactor'] = 1.0
    pbr['roughnessFactor'] = 1.0
    mat['normalTexture'] = {'index': norm_tex_idx, 'scale': 1.0}
    gltf['buffers'][0]['byteLength'] = len(bin_buf)

    new_j = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    while len(new_j) % 4 != 0:
        new_j += b' '
    out = bytearray()
    out.extend(struct.pack('<III', magic, version, 12 + 8 + len(new_j) + 8 + len(bin_buf)))
    out.extend(struct.pack('<II', len(new_j), 0x4E4F534A))
    out.extend(new_j)
    out.extend(struct.pack('<II', len(bin_buf), 0x004E4942))
    out.extend(bin_buf)
    open(glb_path, 'wb').write(out)
    return glb_path


def adaptive_head_retopology(
    mesh: trimesh.Trimesh,
    body_target_faces: int = 25000,
    head_y_frac: float = 0.76,
    head_max_faces: int = 25000,
) -> tuple:
    """Head-weighted adaptive retopology: keeps high polygon density on the head/face
    while decimating the larger, smoother body separately.

    Solves the common anime face-dent/low-detail issue without wasting triangles on flat limbs.
    """
    m = weld(load_trimesh(mesh))
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    before_faces = int(len(F))

    y0, y1 = float(V[:, 1].min()), float(V[:, 1].max())
    cut_y = y0 + float(head_y_frac) * max(y1 - y0, 1e-6)
    # Decimate each region in place inside one mesh, so head and body never come apart at the cut.
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=F.astype(np.int32)))

    def _decimate_region(above, target):
        ms.apply_filter('compute_selection_by_condition_per_face',
                        condselect=f'(y0+y1+y2)/3 {">=" if above else "<"} {cut_y:.9f}')
        cur = ms.current_mesh()
        region = int(cur.selected_face_number())
        if region > target:
            ms.apply_filter('meshing_decimation_quadric_edge_collapse',
                            targetfacenum=cur.face_number() - region + int(target), qualitythr=0.85,
                            preservenormal=True, preservetopology=True, autoclean=True, selected=True)

    _decimate_region(False, max(200, int(body_target_faces)))
    _decimate_region(True, max(200, int(head_max_faces)))
    out = ms.current_mesh()
    combined = trimesh.Trimesh(vertices=out.vertex_matrix(), faces=out.face_matrix(), process=False)
    head_n = int((combined.vertices[combined.faces].mean(axis=1)[:, 1] >= cut_y).sum())
    head_pct = 100.0 * head_n / max(len(combined.faces), 1)
    stats = {
        'mode': 'adaptive_head_weighted',
        'before_faces': before_faces,
        'head_faces': head_n,
        'body_faces': int(len(combined.faces)) - head_n,
        'after_faces': int(len(combined.faces)),
        'head_share_pct': round(head_pct, 1),
        'reduction_pct': round(100.0 * (1.0 - len(combined.faces) / max(before_faces, 1)), 1),
    }
    return combined, stats


PART_COLORS = {
    'head':   [255, 118, 168, 255],  # pink
    'torso':  [100, 178, 255, 255],  # sky blue
    'l_arm':  [95,  218, 148, 255],  # mint
    'r_arm':  [255, 198, 92,  255],  # amber
    'l_hand': [56,  224, 210, 255],  # teal
    'r_hand': [255, 140, 82,  255],  # coral
    'l_leg':  [162, 132, 255, 255],  # lavender
    'r_leg':  [218, 118, 255, 255],  # violet
    'l_foot': [240, 240, 120, 255],  # pale yellow
    'r_foot': [180, 240, 120, 255],  # lime
}


def segment_mesh_parts(mesh: trimesh.Trimesh) -> tuple:
    """Automatic anatomical part segmentation for standing humanoid characters.

    Assigns color-coded vertex colors by body region (Head, Torso, L/R Arm, L/R Hand,
    L/R Leg, L/R Foot) and returns ``(colored_mesh, part_stats)``.
    """
    m = load_trimesh(mesh)
    V = np.asarray(m.vertices, dtype=np.float32)
    F = np.asarray(m.faces, dtype=np.int64)
    y0, y1 = float(V[:, 1].min()), float(V[:, 1].max())
    H = max(y1 - y0, 1e-6)
    cx = float(np.median(V[V[:, 1] < y0 + 0.40 * H, 0])) if (V[:, 1] < y0 + 0.40 * H).any() else float(np.median(V[:, 0]))

    yn = (V[:, 1] - y0) / H
    dx = V[:, 0] - cx
    adx = np.abs(dx)

    v_labels = np.full(len(V), 'torso', dtype=object)
    # Head
    v_labels[yn >= 0.78] = 'head'
    # Arms & Hands (lateral outside torso silhouette)
    arm_band = (yn >= 0.36) & (yn < 0.78) & (adx > 0.105 * H)
    hand_band = arm_band & (yn < 0.50)
    v_labels[arm_band & (dx >= 0)] = 'l_arm'
    v_labels[arm_band & (dx < 0)] = 'r_arm'
    v_labels[hand_band & (dx >= 0)] = 'l_hand'
    v_labels[hand_band & (dx < 0)] = 'r_hand'
    # Legs & Feet
    leg_band = (yn < 0.47) & (~arm_band)
    foot_band = leg_band & (yn < 0.08)
    v_labels[leg_band & (dx >= 0)] = 'l_leg'
    v_labels[leg_band & (dx < 0)] = 'r_leg'
    v_labels[foot_band & (dx >= 0)] = 'l_foot'
    v_labels[foot_band & (dx < 0)] = 'r_foot'

    colors = np.array([PART_COLORS[lbl] for lbl in v_labels], dtype=np.uint8)
    out = trimesh.Trimesh(vertices=V, faces=F, vertex_colors=colors, process=False)

    f_labels = v_labels[F[:, 0]]
    counts = {}
    for k in PART_COLORS:
        c = int((f_labels == k).sum())
        if c > 0:
            counts[k] = c
    stats = {
        'total_faces': int(len(F)),
        'num_parts': int(len(counts)),
        'part_faces': counts,
    }
    return out, stats



