# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

"""Write a skinned glTF 2.0 binary (.glb): mesh + PBR material + skeleton + JOINTS_0/WEIGHTS_0."""

import io
import json
import struct

import numpy as np
import trimesh

from .skeleton import Skeleton

_FLOAT, _USHORT, _UINT = 5126, 5123, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


def _material_info(mesh: trimesh.Trimesh):
    """Return (PIL image or None, uv or None, metallic, roughness, baseColorFactor)."""
    vis = getattr(mesh, 'visual', None)
    image, uv = None, None
    metallic, roughness, color = 0.0, 0.5, [0.8, 0.8, 0.8, 1.0]
    if isinstance(vis, trimesh.visual.TextureVisuals):
        uv = vis.uv
        mat = vis.material
        if isinstance(mat, trimesh.visual.material.SimpleMaterial):
            mat = mat.to_pbr()
        if mat is not None:
            image = getattr(mat, 'baseColorTexture', None)
            if mat.metallicFactor is not None:
                metallic = float(mat.metallicFactor)
            if mat.roughnessFactor is not None:
                roughness = float(mat.roughnessFactor)
            if image is not None:
                color = [1.0, 1.0, 1.0, 1.0]
    return image, uv, metallic, roughness, color


def _surface_normals(mesh: trimesh.Trimesh) -> np.ndarray:
    """Vertex normals; faces flagged in ``metadata['cap_face_mask']`` (caps closing a cut) are left out
    for vertices that also touch the surface, so a lip keeps the skin's normal and the cap is shaded as a
    smooth continuation of it instead of in stripes."""
    cap = mesh.metadata.get('cap_face_mask') if isinstance(mesh.metadata, dict) else None
    if cap is None or len(cap) != len(mesh.faces) or not np.any(cap):
        return np.asarray(mesh.vertex_normals, dtype=np.float32)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # area-weighted

    def acc(sel):
        n = np.zeros_like(V)
        for k in range(3):
            np.add.at(n, F[sel, k], fn[sel])
        return n

    surf, capn = acc(~cap), acc(cap)
    has_surf = np.linalg.norm(surf, axis=1) > 0
    n = np.where(has_surf[:, None], surf, capn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    return n.astype(np.float32)


def export_skinned_glb(path: str, mesh: trimesh.Trimesh, skeleton: Skeleton,
                       joint_idx: np.ndarray, weights: np.ndarray, extras: dict = None,
                       image_format: str = 'PNG'):
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    normals = _surface_normals(mesh)
    image, uv, metallic, roughness, color = _material_info(mesh)

    K = joint_idx.shape[1]
    j4 = np.zeros((len(verts), 4), dtype=np.uint16)
    w4 = np.zeros((len(verts), 4), dtype=np.float32)
    j4[:, :min(K, 4)] = joint_idx[:, :4]
    w4[:, :min(K, 4)] = weights[:, :4]
    w4 /= np.maximum(w4.sum(1, keepdims=True), 1e-12)

    blob = bytearray()
    views, accessors = [], []

    def add_view(data: bytes, target=None):
        while len(blob) % 4:
            blob.append(0)
        view = {'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(data)}
        if target:
            view['target'] = target
        blob.extend(data)
        views.append(view)
        return len(views) - 1

    def add_accessor(arr, ctype, atype, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        acc = {'bufferView': add_view(arr.tobytes(), target), 'componentType': ctype,
               'count': int(arr.shape[0]), 'type': atype}
        if minmax:
            acc['min'] = arr.min(0).astype(float).tolist()
            acc['max'] = arr.max(0).astype(float).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    attrs = {
        'POSITION': add_accessor(verts, _FLOAT, 'VEC3', _ARRAY_BUFFER, minmax=True),
        'NORMAL': add_accessor(normals, _FLOAT, 'VEC3', _ARRAY_BUFFER),
        'JOINTS_0': add_accessor(j4, _USHORT, 'VEC4', _ARRAY_BUFFER),
        'WEIGHTS_0': add_accessor(w4, _FLOAT, 'VEC4', _ARRAY_BUFFER),
    }
    if uv is not None:
        uv_gl = np.asarray(uv, dtype=np.float32).copy()
        uv_gl[:, 1] = 1.0 - uv_gl[:, 1]  # glTF UV origin is top-left
        attrs['TEXCOORD_0'] = add_accessor(uv_gl, _FLOAT, 'VEC2', _ARRAY_BUFFER)
    indices = add_accessor(faces.reshape(-1), _UINT, 'SCALAR', _ELEMENT_ARRAY_BUFFER)

    pbr = {'baseColorFactor': color, 'metallicFactor': metallic, 'roughnessFactor': roughness}
    gltf = {'asset': {'version': '2.0', 'generator': 'Hunyuan3D-2 auto-rig'}}
    if image is not None:
        buf = io.BytesIO()
        fmt = image_format.upper()
        image.convert('RGB').save(buf, format=fmt, **({'quality': 95} if fmt == 'JPEG' else {}))
        gltf['images'] = [{'bufferView': add_view(buf.getvalue()),
                           'mimeType': 'image/jpeg' if fmt == 'JPEG' else 'image/png'}]
        gltf['samplers'] = [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}]
        gltf['textures'] = [{'source': 0, 'sampler': 0}]
        pbr['baseColorTexture'] = {'index': 0, 'texCoord': 0}
    gltf['materials'] = [{'name': 'hunyuan3d_pbr', 'pbrMetallicRoughness': pbr, 'doubleSided': False}]
    gltf['meshes'] = [{'name': 'mesh', 'primitives': [{'attributes': attrs, 'indices': indices,
                                                        'material': 0, 'mode': 4}]}]

    J = skeleton.num_joints
    inv_bind = np.tile(np.eye(4, dtype=np.float32), (J, 1, 1))
    inv_bind[:, :3, 3] = -skeleton.positions.astype(np.float32)
    ibm = add_accessor(np.transpose(inv_bind, (0, 2, 1)).reshape(J, 16), _FLOAT, 'MAT4')  # column-major

    offs = skeleton.local_offsets()
    nodes = [{'name': 'mesh', 'mesh': 0, 'skin': 0}]
    for j in range(J):
        node = {'name': skeleton.names[j], 'translation': [float(x) for x in offs[j]]}
        kids = skeleton.children(j)
        if kids:
            node['children'] = [1 + k for k in kids]
        nodes.append(node)
    root = 1 + skeleton.parents.index(-1)
    gltf['nodes'] = nodes
    gltf['skins'] = [{'name': f'{skeleton.rig_type}_rig', 'inverseBindMatrices': ibm,
                      'joints': [1 + j for j in range(J)], 'skeleton': root}]
    gltf['scenes'] = [{'nodes': [0, root]}]
    gltf['scene'] = 0
    gltf['accessors'] = accessors
    gltf['bufferViews'] = views
    while len(blob) % 4:
        blob.append(0)
    gltf['buffers'] = [{'byteLength': len(blob)}]
    if extras:
        gltf['asset']['extras'] = extras

    js = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    js += b' ' * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<I4s', len(js), b'JSON'))
        f.write(js)
        f.write(struct.pack('<I4s', len(blob), b'BIN\x00'))
        f.write(blob)
    return path
