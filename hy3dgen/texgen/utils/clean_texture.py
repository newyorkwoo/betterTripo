"""Remove colour specks from a model that was textured before unseen areas were filled along the surface."""
import numpy as np
import torch
from PIL import Image

from ...surface_inpaint import surface_inpaint

# The camera set of the paint pipeline: front, sides, back, top, bottom.
CAMERAS = ((0, 0), (0, 90), (0, 180), (0, 270), (90, 0), (-90, 180))


def view_trust(mesh, texture_size, feather=0.012, min_cos=0.03, resolution=2048):
    """How well the paint cameras saw every texel, worked out again from the geometry alone."""
    from ..differentiable_renderer.mesh_render import MeshRender

    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    render = MeshRender(default_resolution=resolution, texture_size=texture_size, device=device)
    render.load_mesh(mesh)
    blank = np.zeros((resolution, resolution, 1), np.float32)
    trust = None
    for elev, azim in CAMERAS:
        front = (elev, azim) == (0, 0)  # keep every bit of it: the artwork may be projected there
        render.bake_feather = 1e-6 if front else feather
        render.bake_unreliable_kernel_size = 0 if front else int(2 / 512 * resolution)
        cos = render.back_project(blank, elev, azim)[1][..., 0]
        cos = torch.where(cos > min_cos, cos, 0.0)
        if front:
            cos = (cos > 0).float()
        trust = cos if trust is None else torch.maximum(trust, cos)
    return trust.cpu().numpy()


def clean_texture(mesh):
    """Refill what no camera saw, in place. Expects glTF axes: Y up, facing +Z."""
    mat = getattr(mesh.visual, 'material', None)
    image = getattr(mat, 'baseColorTexture', None) or getattr(mat, 'image', None)
    uv = getattr(mesh.visual, 'uv', None)
    if image is None or uv is None:
        raise ValueError('The model has no colour texture to clean')
    size = max(image.size)
    tex = np.asarray(image.convert('RGB').resize((size, size)), np.float32) / 255
    verts, faces = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces)
    out = surface_inpaint(tex, view_trust(mesh, size), verts, faces, np.asarray(uv), faces)
    out = Image.fromarray(np.round(out * 255).astype(np.uint8))
    if getattr(mat, 'baseColorTexture', None) is not None:
        mat.baseColorTexture = out
    else:
        mat.image = out
    return mesh
